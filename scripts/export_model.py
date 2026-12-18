#!/usr/bin/env python3
"""Convert a Fast-FoundationStereo ONNX file into the file a node backend loads.

  --to torchscript  .pt      LIBTORCH backend (AMD or NVIDIA)
  --to engine       .engine  TENSORRT backend (NVIDIA), runs trtexec
  --to mxr          .mxr     MIGRAPHX backend (AMD), runs ffs_mx_build

Example: export_model.py model.onnx --to torchscript -o model.pt
"""
import argparse
import os
import shutil
import subprocess
import sys
import warnings

EXTENSIONS = {"torchscript": ".pt", "engine": ".engine", "mxr": ".mxr"}


def die(msg):
    sys.exit("error: " + msg)


# ---- engine / mxr: thin wrappers around the vendor compilers ------------------------------
def find_tool(explicit, name, candidates, hint):
    if explicit:
        found = shutil.which(explicit)
        return found or die("not an executable: " + explicit)
    for c in [name] + candidates:
        found = shutil.which(c)
        if found:
            return found
    die("%s not found. %s" % (name, hint))


def run_tool(cmd, out):
    print("running:", " ".join(cmd), flush=True)
    code = subprocess.call(cmd)
    if code:
        die("%s failed with exit code %d" % (os.path.basename(cmd[0]), code))
    if not os.path.isfile(out):
        die("the tool reported success but did not write " + out)


def export_engine(args):
    roots = [r for r in (os.environ.get("TENSORRT_ROOT"), "/usr/src/tensorrt") if r]
    tool = find_tool(args.tool, "trtexec", [os.path.join(r, "bin", "trtexec") for r in roots],
                     "Install TensorRT, set TENSORRT_ROOT, or pass --tool.")
    cmd = [tool, "--onnx=" + args.onnx, "--saveEngine=" + args.output]
    run_tool(cmd + (["--fp16"] if args.fp16 else []), args.output)


def export_mxr(args):
    prefixes = [p for p in os.environ.get("CMAKE_PREFIX_PATH", "").split(":") if p]
    tool = find_tool(args.tool, "ffs_mx_build",
                     [os.path.join(p, "lib", "ffs_xgpu_ros", "ffs_mx_build") for p in prefixes],
                     "It is only built with -DFFS_GPU_BACKEND=MIGRAPHX (needs MIGraphX).")
    run_tool([tool, args.onnx, args.output] + (["--fp16"] if args.fp16 else []), args.output)


# ---- torchscript --------------------------------------------------------------------------
def register_ops():
    """Add ONNX operators that onnx2torch lacks (GridSample above all) and replace its norms."""
    import torch
    import torch.nn.functional as F
    from onnx2torch.node_converters.registry import _CONVERTER_REGISTRY, add_converter
    from onnx2torch.utils.common import OperationConverterResult, onnx_mapping_from_node

    have = {(d.operation_type, d.version) for d in _CONVERTER_REGISTRY if d.domain == ""}

    class Op(torch.nn.Module):
        def __init__(self, fn):
            super().__init__()
            self.fn = fn

        def forward(self, *inputs):
            return self.fn(*inputs)

    def register(name, versions, make, replace=False):
        def converter(node, graph):
            return OperationConverterResult(Op(make(node.attributes)),
                                            onnx_mapping_from_node(node))
        for v in versions:
            if replace:
                for d in [d for d in _CONVERTER_REGISTRY
                          if (d.domain, d.operation_type, d.version) == ("", name, v)]:
                    del _CONVERTER_REGISTRY[d]
            if replace or (name, v) not in have:
                add_converter(operation_type=name, version=v)(converter)

    def grid_sample(a):
        mode = a.get("mode", "bilinear")
        mode = {"linear": "bilinear", "cubic": "bicubic"}.get(mode, mode)
        padding = a.get("padding_mode", "zeros")
        align = bool(a.get("align_corners", 0))
        return lambda x, grid: F.grid_sample(x, grid, mode=mode, padding_mode=padding,
                                             align_corners=align)

    def scatter_elements(a):
        axis, reduction = a.get("axis", 0), a.get("reduction", "none")
        torch_reduce = {"add": "sum", "mul": "prod", "max": "amax", "min": "amin"}

        def fn(data, index, updates):
            size = data.shape[axis]
            index = torch.where(index < 0, index + size, index)
            if reduction == "none":
                return data.scatter(axis, index, updates)
            return data.scatter_reduce(axis, index, updates, torch_reduce[reduction])
        return fn

    def trilu(a):
        op = torch.triu if a.get("upper", 1) else torch.tril
        return lambda x, k=None: op(x, 0 if k is None else int(k))

    # Norms as plain arithmetic: torch's versions call MIOpen on AMD, which compiles their kernels
    # at run time and fails ("miopenStatusUnknownError") where it finds no C++ headers.
    def scale_shift(x, mean, var, eps, scale, bias):
        shape = [1, -1] + [1] * (x.dim() - 2)
        if mean.dim() == 1:
            mean, var = mean.view(shape), var.view(shape)
        return (x - mean) * torch.rsqrt(var + eps) * scale.view(shape) + bias.view(shape)

    def instance_norm(a):
        eps = a.get("epsilon", 1e-5)

        def fn(x, scale, bias):
            x = x.float()  # statistics would lose precision in fp16
            dims = list(range(2, x.dim()))
            mean = x.mean(dims, keepdim=True)
            var = (x - mean).square().mean(dims, keepdim=True)
            return scale_shift(x, mean, var, eps, scale, bias)
        return fn

    def batch_norm(a):
        if a.get("training_mode", 0):
            die("the ONNX has BatchNormalization in training mode; export it in eval mode")
        eps = a.get("epsilon", 1e-5)
        return lambda x, scale, bias, mean, var: scale_shift(x.float(), mean, var, eps, scale, bias)

    register("InstanceNormalization", (1, 6, 22), instance_norm, replace=True)
    register("BatchNormalization", (9, 14, 15), batch_norm, replace=True)
    register("GridSample", (16, 20, 22), grid_sample)
    register("ScatterElements", (11, 13, 16, 18), scatter_elements)
    register("Trilu", (14,), trilu)
    register("Gelu", (20,), lambda a: lambda x: F.gelu(x, approximate=a.get("approximate", "none")))


def unsupported_ops(model):
    from onnx2torch.node_converters.registry import get_converter
    opsets = {o.domain: o.version for o in model.opset_import}
    missing = set()
    for n in model.graph.node:
        version = opsets.get(n.domain, opsets.get("", 0))
        try:
            get_converter(n.op_type, version, n.domain)
        except NotImplementedError:
            missing.add("%s (opset %d)" % (n.op_type, version))
    return sorted(missing)


def prepare_onnx(args):
    """Load the model, fix its input shapes and keep only the disparity output."""
    import onnx
    model = onnx.load(args.onnx)
    graph = model.graph
    weights = {i.name for i in graph.initializer}
    inputs = {i.name: i for i in graph.input if i.name not in weights}
    if len(inputs) != 2:
        die("expected one model with 2 inputs (left, right), got %s. A model split into several "
            "ONNX files must be merged first (onnx.compose.merge_models)." % list(inputs))

    names = list(inputs)
    left, right = args.left, args.right
    if not left and not right:
        lefts = [n for n in names if "left" in n.lower()]
        rights = [n for n in names if "right" in n.lower()]
        if len(lefts) == 1 and len(rights) == 1 and lefts != rights:
            left, right = lefts[0], rights[0]
        else:
            die("cannot tell left from right in %s; pass --left and --right" % names)
    if {left, right} != set(names):
        die("--left/--right must name the two inputs: %s" % names)

    for name in names:
        tensor = inputs[name].type.tensor_type
        if tensor.elem_type != onnx.TensorProto.FLOAT:
            die("input '%s' is not float32" % name)
        dims = tensor.shape.dim
        if len(dims) != 4:
            die("input '%s' is not 1x3xHxW" % name)
        if args.shape:
            for d, v in zip(dims, [1, 3] + args.shape):
                if d.dim_value and d.dim_value != v:
                    die("--shape does not match the fixed shape of '%s'" % name)
                d.dim_value = v
    shapes = [[d.dim_value for d in inputs[n].type.tensor_type.shape.dim] for n in (left, right)]
    if shapes[0] != shapes[1] or shapes[0][:2] != [1, 3]:
        die("inputs must both be 1x3xHxW, got %s" % shapes)
    height, width = shapes[0][2:]
    if not height or not width:
        die("the model has dynamic height/width; pass --shape H W")

    outputs = [o.name for o in graph.output]
    disparity = args.disparity or ("disparity" if "disparity" in outputs else None)
    if not disparity:
        if len(outputs) != 1:
            die("several outputs %s; pass --disparity" % outputs)
        disparity = outputs[0]
    if disparity not in outputs:
        die("no output '%s'; outputs are %s" % (disparity, outputs))
    print("inputs: left='%s' right='%s' %dx%d (HxW), output: '%s'"
          % (left, right, height, width, disparity))

    # A single Identity output keeps onnx2torch's return value a plain tensor.
    graph.node.append(onnx.helper.make_node("Identity", [disparity], ["ffs_disparity"]))
    del graph.output[:]
    graph.output.append(
        onnx.helper.make_tensor_value_info("ffs_disparity", onnx.TensorProto.FLOAT, None))
    return model, left, right, names, height, width


def export_torchscript(args):
    try:
        import numpy as np
        import onnx2torch
        import onnxruntime
        import torch
    except ImportError as e:
        die("%s. Install the tools: python -m pip install -r %s" % (
            e, os.path.join(os.path.dirname(os.path.realpath(__file__)),
                            "requirements-export.txt")))
    if not torch.cuda.is_available():
        die("torch sees no GPU; export on the machine that runs the node")

    model, left, right, names, height, width = prepare_onnx(args)
    register_ops()
    missing = unsupported_ops(model)
    if missing:
        die("ONNX operators without a torch conversion: %s. Re-exporting the ONNX with "
            "opset 17 may help." % ", ".join(missing))

    class Stereo(torch.nn.Module):
        def __init__(self, net, swap, half):
            super().__init__()
            self.net, self.swap, self.half = net, swap, half

        def forward(self, left_image, right_image):
            pair = (right_image, left_image) if self.swap else (left_image, right_image)
            # Autocast is recorded into the trace, so the node needs no autocast of its own.
            with torch.autocast("cuda", torch.float16, enabled=self.half, cache_enabled=False):
                out = self.net(*pair)
            return out.float().reshape(1, 1, height, width)

    # Textured pair with a known shift: closer to real data than independent noise.
    rng = np.random.default_rng(0)
    coarse = torch.from_numpy(rng.standard_normal((1, 3, height // 8 + 1, width // 8 + 5),
                                                  dtype=np.float32))
    scene = torch.nn.functional.interpolate(coarse, size=(height, width + 16), mode="bilinear")
    left_image, right_image = scene[..., :width], scene[..., 16:]

    net = Stereo(onnx2torch.convert(model).eval(), names[0] != left, args.fp16).cuda().eval()
    pair = (left_image.cuda(), right_image.cuda())
    print("tracing on", torch.cuda.get_device_name(0), flush=True)
    # Shapes are fixed on purpose, so the tracer's "might not generalize" warnings do not apply.
    with torch.no_grad(), warnings.catch_warnings():
        warnings.simplefilter("ignore", torch.jit.TracerWarning)
        traced = torch.jit.trace(net, pair, check_trace=False)
    tmp = args.output + ".tmp"
    try:
        torch.jit.save(traced, tmp, _extra_files={"ffs_shape": "%d %d" % (height, width)})
        if args.no_verify:
            print("WARNING: output not checked (--no-verify)")
        else:
            print("checking against ONNX Runtime (CPU)", flush=True)
            session = onnxruntime.InferenceSession(args.onnx, providers=["CPUExecutionProvider"])
            # The original file is used, so the reference is independent of the edits above.
            wanted = args.disparity or (
                "disparity" if "disparity" in [o.name for o in session.get_outputs()]
                else session.get_outputs()[0].name)
            ref = session.run([wanted], {left: left_image.numpy(),
                                         right: right_image.numpy()})[0].reshape(-1)
            loaded = torch.jit.load(tmp, "cuda")
            with torch.inference_mode():
                for _ in range(2):  # the second run uses the JIT-optimised graph
                    got = loaded(*pair)
            got = got.cpu().numpy().reshape(-1)
            error = np.abs(got - ref)
            print("disparity error vs ONNX: mean %.4g px, max %.4g px (ONNX range %.3g..%.3g)"
                  % (error.mean(), error.max(), ref.min(), ref.max()))
            if not error.mean() <= args.tolerance:  # also catches NaN
                die("mean error is above --tolerance %g px; nothing was saved" % args.tolerance)
        os.replace(tmp, args.output)
    finally:
        if os.path.exists(tmp):
            os.remove(tmp)


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("onnx", help="input .onnx file")
    p.add_argument("--to", required=True, choices=sorted(EXTENSIONS))
    p.add_argument("-o", "--output", help="default: next to the ONNX, with the new extension")
    p.add_argument("--fp16", action="store_true", help="half precision inside the model")
    p.add_argument("--tool", help="engine/mxr: path to trtexec or ffs_mx_build")
    t = p.add_argument_group("torchscript only")
    t.add_argument("--shape", nargs=2, type=int, metavar=("H", "W"),
                   help="input size, if the ONNX has dynamic shapes")
    t.add_argument("--left", help="left input name")
    t.add_argument("--right", help="right input name")
    t.add_argument("--disparity", help="disparity output name")
    t.add_argument("--tolerance", type=float, default=0.1,
                   help="largest accepted mean error vs ONNX in pixels (default 0.1)")
    t.add_argument("--no-verify", action="store_true", help="skip the ONNX Runtime check")
    args = p.parse_args()

    if not os.path.isfile(args.onnx):
        die("no such file: " + args.onnx)
    args.output = args.output or os.path.splitext(args.onnx)[0] + EXTENSIONS[args.to]
    if not args.output.endswith(EXTENSIONS[args.to]):
        die("output for --to %s must end in %s" % (args.to, EXTENSIONS[args.to]))
    {"torchscript": export_torchscript, "engine": export_engine, "mxr": export_mxr}[args.to](args)
    print("saved", args.output)


if __name__ == "__main__":
    main()
