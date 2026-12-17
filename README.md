# Fast-FoundationStereo → ONNX → TensorRT → ROS 1 (Noetic)

Goal: a ROS 1 node that subscribes to a rectified stereo pair and publishes a depth image, with the
Fast-FoundationStereo (FFS) network running in TensorRT (TRT).

> **Status:** the ROS package (`ffs_trt_ros/`) was written but **not compiled or run** by me (no GPU/ROS/TRT in my
> sandbox). Treat the first build as a debugging session. Steps 2–3 depend on the FFS repo's own scripts, which I
> could not inspect; follow its README where it differs from what I wrote here.

## 0. The pipeline in one picture

```
PyTorch weights (.pth)
   │  step 3: export (python, needs PyTorch)
   ▼
ONNX file(s) (.onnx)         ← portable, framework-neutral graph
   │  step 5: trtexec (needs TensorRT, ON THE TARGET GPU)
   ▼
TensorRT engine(s) (.engine) ← GPU/driver/TRT-version specific, fastest form
   │  step 7: C++ ROS node loads it and calls it per stereo pair
   ▼
disparity → depth image
```

Three facts that save hours:

1. **Static shapes.** Export with a fixed height × width (both divisible by 32), fixed number of GRU iterations
   (`valid_iters`) and fixed max disparity. The node resizes your camera images to that size.
2. **An engine only loads on the same TensorRT version + GPU type it was built with.** Build it on the machine
   (and in the environment) that will run the ROS node. ONNX files are portable; engines are not.
3. **The ONNX may be split in two** (`feature_runner` + `post_runner` in the Raiden wrapper around FFS; NVIDIA's
   TAO export gives a single ONNX). The node supports both: list one or two engines in `engine_paths`.

## 1. Check your machine

Your dev box is Ubuntu 20.04 with an RTX 3060, which matches ROS Noetic. Check:

```bash
nvidia-smi                      # driver + max CUDA version
nvcc --version                  # CUDA toolkit (if installed)
dpkg -l | grep -E "nvinfer|tensorrt"   # TensorRT version (if installed)
ls /usr/src/tensorrt/bin/trtexec        # trtexec location for deb installs
```

TensorRT: install a version that (a) supports your CUDA/driver and Ubuntu 20.04 (check NVIDIA's TensorRT support
matrix; I did not verify which 10.x releases still ship for 20.04) and (b) is **≥ 8.5**, because the node uses the
named-tensor API (`enqueueV3`). If no suitable TRT exists for 20.04, run the whole thing (export, engine build,
node) inside one Docker container with a newer Ubuntu and ROS 1 built or installed for it.

## 2. Get FFS and the weights (Python side)

```bash
git clone <official Fast-FoundationStereo repo from NVlabs>   # use the link from the paper/project page
cd Fast-FoundationStereo
conda create -n ffs python=3.10 -y && conda activate ffs     # or whatever the README asks for
pip install -r requirements.txt                              # follow the README
# download the pretrained checkpoint listed in the README into the folder it names
```

Run the repo's PyTorch demo on one stereo pair first. If PyTorch doesn't give a sane disparity map, nothing
downstream will, and you'll need this result as your reference later.

## 3. Export PyTorch → ONNX

Look in the repo's `scripts/` folder for the export script. For reference, the sibling FoundationStereo repo's
pattern is:

```bash
python scripts/make_onnx.py --save_path model.onnx --ckpt_dir <ckpt.pth> --height 448 --width 672 --valid_iters 20
```

and the Raiden wrapper around FFS documents these knobs: `--height 448 --width 640 --valid-iters 8 --max-disp 192`.
Pick, and write down:

| Setting | Why it matters |
|---|---|
| `height`, `width` | Fixed engine input size. Larger = more accurate and slower. Must be divisible by 32. Keep the aspect ratio close to your camera's. |
| `valid_iters` | GRU refinement iterations baked into the graph. Fewer = faster. |
| `max_disp` | Largest disparity the cost volume covers (192 and 416 appear in NVIDIA docs). Must cover the closest object you care about at the engine's resolution. |

Alternative path: NVIDIA TAO's `export` action (spec fields `input_height`, `input_width`, `opset_version: 17`,
`valid_iters`) followed by `gen_trt_engine`, which produces a single ONNX / engine.

Some exports fail on custom ops or need `XFORMERS_DISABLED=1`; the FoundationStereo README says ONNX/TRT export is
supported through its Docker setup. If you hit that, do the export inside that Docker image and copy the `.onnx`
files out (they're portable).

## 4. Inspect the ONNX (this is how you learn tensor names)

```python
import onnx
m = onnx.load("feature_runner.onnx")
onnx.checker.check_model(m)
weights = {i.name for i in m.graph.initializer}
for i in m.graph.input:
    if i.name not in weights:
        print("IN ", i.name, [d.dim_value for d in i.type.tensor_type.shape.dim])
for o in m.graph.output:
    print("OUT", o.name, [d.dim_value for d in o.type.tensor_type.shape.dim])
```

Run it on each `.onnx`. Expect the inputs to be `[1, 3, H, W]` (left/right) and the final output to hold H×W
disparity values. Any `0` or negative dim means dynamic shape, which the node rejects. You can also open the file
in Netron (`pip install netron`) to see the graph.

## 5. Build the TensorRT engine(s)

On the machine that will run the node:

```bash
/usr/src/tensorrt/bin/trtexec --onnx=feature_runner.onnx --saveEngine=feature_runner.engine --fp16 --memPoolSize=workspace:4096
/usr/src/tensorrt/bin/trtexec --onnx=post_runner.onnx    --saveEngine=post_runner.engine    --fp16 --memPoolSize=workspace:4096
```

- Takes minutes; that's normal (TRT is benchmarking kernels for your GPU).
- `--fp16` is supported on the 3060 and is what NVIDIA's docs use for FFS. Input/output tensors stay FP32, which
  is what the node expects.
- The end of the log prints latency stats. If it fails on an unsupported op, post the error: it usually names
  the layer.
- Quick re-check without rebuilding: `trtexec --loadEngine=feature_runner.engine`.

## 6. Check accuracy before touching ROS

FP16 can degrade the refinement stage. Run one pair through PyTorch (step 2) and compare against TRT output.
If you have a Python TRT demo for FFS/FoundationStereo in the repo, use it for this. Also confirm the **input
normalization**: this node feeds raw 0–255 floats, assuming the network normalizes internally. If the reference
demo normalizes before the network (e.g. divides by 255 or applies mean/std), change `preprocess()` in
`ffs_node.cpp` to match. A wrong choice gives plausible-looking but wrong disparity.

## 7. Build the ROS 1 package

```bash
mkdir -p ~/ffs_ws/src && cd ~/ffs_ws/src
unzip /path/to/ffs_trt_ros.zip        # gives ffs_trt_ros/
cd ~/ffs_ws
source /opt/ros/noetic/setup.bash
catkin_make -DTENSORRT_ROOT=/path/to/TensorRT      # omit if TRT is installed via apt/deb
source devel/setup.bash
```

Needs: `ros-noetic-cv-bridge`, `ros-noetic-message-filters`, CUDA toolkit headers, TensorRT headers/libs.
Common failures: `TensorRT not found` (set `-DTENSORRT_ROOT`), `cuda_runtime_api.h` missing (install the CUDA
toolkit / set `CUDA_TOOLKIT_ROOT_DIR`), `libnvinfer.so` not found at runtime (add its folder to `LD_LIBRARY_PATH`).

## 8. Configure

Edit `config/ffs.yaml`:

- `engine_paths`: your engine file(s), **in execution order** (`feature_runner` first).
- Topics: `left_image_topic`, `right_image_topic` (rectified images) and `right_camera_info_topic`.
  The node takes `fx` from `P[0]` and baseline from `-P[3]/P[0]` of the right camera's `CameraInfo`. No usable
  `camera_info`? Set `fx` (pixels) and `baseline` (metres) directly.
- Leave the `*_name` params empty on the first run. The node prints every engine tensor on startup:

```
engine 0 IN  'left'  [1x3x448x640] ...
engine 1 IN  'xyz'   ...
```

  If left/right are not the first two inputs of engine 0, or the output isn't the first output of the last engine,
  set `left_input_name`, `right_input_name`, `disparity_output_name`. If engine 1's input names don't match
  engine 0's output names, set `links: ["out_of_engine0:in_of_engine1"]`. The node refuses to start (with a message
  naming the tensor) rather than guess silently when an input has no source.

## 9. Run and verify

```bash
roscore &
roslaunch ffs_trt_ros ffs.launch
rosbag play your_stereo.bag            # or your live camera driver, publishing RECTIFIED images
rostopic hz /depth/image
rosrun rqt_image_view rqt_image_view   # view /disparity/image first; it is easier to judge than depth
```

Outputs: `depth/image` (`32FC1`, metres, NaN = invalid) and `disparity/image` (`32FC1`, pixels at the input
resolution). Both carry the left image's header.

## 10. Troubleshooting

| Symptom | Likely cause |
|---|---|
| `deserialize failed` | Engine built with another TRT version/GPU. Rebuild it on this machine. |
| `dynamic shape on '...'` | ONNX exported with dynamic axes. Re-export with static H/W. |
| `waiting for camera_info` | Wrong `right_camera_info_topic`, or set `fx` and `baseline`. |
| Node starts, no output | Image topics wrong or timestamps differ by more than `sync_slop` (raise to 0.03). |
| Disparity looks like noise | Images not rectified, left/right swapped, or normalization mismatch (step 6). |
| Depth scale wrong | Wrong baseline units (must be metres) or wrong `fx` for the resolution of the images you publish. |
| Large near-field holes | `max_disp` too small for the engine resolution. Re-export with larger `max_disp` or a larger input. |

## 11. Known limitations of this node

- Inference runs inside the subscriber callback; at high frame rates, frames queue/drop. Use a worker thread if that matters.
- Resize and layout conversion run on the CPU with OpenCV. Once the engine is fast, that becomes the bottleneck;
  next step is a CUDA kernel for resize + normalize + planar layout.
- Images are assumed already rectified. Run `stereo_image_proc` (or your own rectification) first.
