# ffs_xgpu_ros

A ROS 1 (Noetic) node that turns a rectified stereo pair into disparity and depth images, with the
Fast-FoundationStereo (FFS) network running on an **AMD or NVIDIA** GPU.

```
left + right image ──► resize + ImageNet normalization ──► FFS on the GPU ──► disparity ──► depth = fx · baseline / disparity
```

**Contents:** [Backends](#backends) · [Quick start](#quick-start-with-pixi) · [Get the model](#get-the-onnx-model) ·
[Convert the model](#convert-the-model) · [Configure](#configure) · [Run](#run) ·
[Build without pixi](#build-without-pixi) · [Troubleshooting](#troubleshooting) · [Limitations](#limitations)

## Backends

The backend is chosen when you build. Each one loads a different file, and all of them are made from the same ONNX.

| Backend | GPU | Model file | Build flag |
|---|---|---|---|
| **LibTorch** (default) | AMD or NVIDIA | `.pt` (TorchScript) | `-DFFS_GPU_BACKEND=LIBTORCH` |
| TensorRT | NVIDIA | `.engine` | `-DFFS_GPU_BACKEND=TENSORRT` |
| MIGraphX | AMD | `.mxr` | `-DFFS_GPU_BACKEND=MIGRAPHX` |

Start with LibTorch: pixi installs everything it needs. TensorRT and MIGraphX optimize the model for your exact GPU
and are usually faster, but you have to install them yourself.

**Tested so far**

| Backend | Status |
|---|---|
| LibTorch on AMD | Runs on a Radeon 8060S (`gfx1151`) with small test models. Not yet run with the real FFS model. |
| LibTorch on NVIDIA | Not yet built or run. The pixi environment resolves, but the build is untested. |
| TensorRT | Built and run with a real engine (load and warmup). |
| MIGraphX | Only compile-checked against the MIGraphX headers. |

## Quick start with pixi

[pixi](https://pixi.sh) installs ROS Noetic, the compilers, torch and the GPU libraries into `.pixi/` inside this
folder. You do not need Ubuntu 20.04, a system ROS or a catkin workspace. You do need a working GPU driver.

```bash
curl -fsSL https://pixi.sh/install.sh | sh        # once; then open a new terminal
git clone https://github.com/khshmt/ffs_xgpu_ros.git
cd ffs_xgpu_ros
```

**1. Build** with the environment for your GPU. The first run downloads several GB.

```bash
pixi run -e amd build         # AMD
pixi run -e nvidia build      # NVIDIA
```

The commands below use `amd`; replace it with `nvidia` on an NVIDIA machine.

**2. Check that torch sees the GPU:**

```bash
pixi run -e amd check-gpu
```

**3. Convert the model** ([where to get the ONNX](#get-the-onnx-model)):

```bash
pixi run -e amd export-model /path/to/model.onnx --to torchscript -o /path/to/model.pt
```

**4. Configure:** in `config/ffs.yaml`, set `engine_paths` to the `.pt` file and check the topic names
([details](#configure)).

**5. Run:**

```bash
pixi run -e amd launch
```

### pixi tasks

| Task | What it does |
|---|---|
| `build` | Configure and compile into `build/<env>` and `devel/<env>` |
| `clean` | Delete those two folders |
| `check-gpu` | Print the torch version and GPU name |
| `export-model` | Run `scripts/export_model.py` |
| `launch` | `roslaunch ffs_xgpu_ros ffs.launch`; extra arguments are passed on, e.g. `config:=/path/to/other.yaml` |

For `rosrun`, `rostopic`, `rviz` and so on, open a shell with everything set up: `pixi shell -e amd`. Open it after the
first build, so that it finds the package.

### Other AMD GPUs

The `amd` environment is for the `gfx1151` family (Strix Halo). For another GPU, replace `gfx1151` in the index URLs
and in `rocm-sdk-libraries-gfx1151` in `pixi.toml` with the name AMD publishes for it, then run `pixi lock`. Commit
`pixi.lock` together with `pixi.toml`: it pins the exact package versions.

## Get the ONNX model

Get the ONNX file, or the weights and export script, from the official Fast-FoundationStereo project, and check its
license for your use. The model must have:

- **Fixed input size**, with height and width divisible by 32 and an aspect ratio close to your camera's. Larger is
  more accurate and slower. The node resizes your images to this size.
- **Two float32 inputs**, left and right, each `1x3xHxW`.
- **One disparity output** with `H*W` values, in pixels at the model's resolution.
- **No built-in normalization.** The node already converts to RGB and applies ImageNet normalization
  (`(img/255 - mean) / std`). If your export also normalizes, the disparity looks plausible but is wrong.

Settings fixed at export time:

| Setting | Effect |
|---|---|
| `valid_iters` | Refinement iterations. Fewer is faster and less accurate. |
| `max_disp` | Largest disparity the model can find. Too small loses nearby objects. |

To list the inputs and outputs of an ONNX file (`onnx` is included in the pixi environments):

```python
import onnx
m = onnx.load("model.onnx")
weights = {i.name for i in m.graph.initializer}
for kind, values in (("IN ", m.graph.input), ("OUT", m.graph.output)):
    for v in values:
        if v.name not in weights:
            print(kind, v.name, [d.dim_value or d.dim_param for d in v.type.tensor_type.shape.dim])
```

## Convert the model

`scripts/export_model.py` makes the file for any backend. Run it on the machine that will run the node.

```bash
pixi run -e amd export-model model.onnx --to torchscript      # model.pt
pixi run -e amd export-model model.onnx --to mxr --fp16       # model.mxr,    needs ffs_mx_build
pixi run -e nvidia export-model model.onnx --to engine --fp16 # model.engine, needs trtexec
```

Without pixi: `rosrun ffs_xgpu_ros export_model.py model.onnx --to ...`. For `--to torchscript`, first run
`python -m pip install -r scripts/requirements-export.txt` in a Python that already has torch.

| Option | Use |
|---|---|
| `-o FILE` | Output path. Default: next to the ONNX |
| `--fp16` | Half precision inside the model. Inputs and outputs stay float32 |
| `--shape H W` | Set the input size of an ONNX with dynamic shapes (torchscript) |
| `--left`, `--right`, `--disparity` | Tensor names, if they cannot be guessed (torchscript) |
| `--tolerance PX` | Largest accepted mean error, default 0.1 (torchscript) |
| `--tool PATH` | Path to `trtexec` or `ffs_mx_build` |

**TorchScript.** The result is compared with ONNX Runtime, and nothing is saved if the mean error is above
`--tolerance`. It needs a single ONNX file; merge a split model first. The input size is stored inside the `.pt`,
because the node cannot read it from TorchScript. If you save a model yourself, add it:

```python
torch.jit.save(traced, "model.pt", _extra_files={"ffs_shape": "448 640"})   # "H W"
```

**TensorRT.** An `.engine` only loads with the TensorRT version and GPU type it was built on. Conversion takes minutes.

**MIGraphX.** An `.mxr` is tied to the GPU and MIGraphX version. `ffs_mx_build` also writes `model.mxr.outputs` with the
output names; keep it next to the `.mxr`. If the weights are in a separate `.onnx.data` file, keep that next to the
ONNX when converting.

TensorRT and MIGraphX files are not checked automatically, so compare one image pair with the original model,
especially with `--fp16`.

## Configure

All settings are in `config/ffs.yaml`.

| Parameter | Meaning |
|---|---|
| `engine_paths` | List of model files in run order. LibTorch uses one; TensorRT and MIGraphX also accept a split model |
| `left_image_topic`, `right_image_topic` | **Rectified** images |
| `pose_topic` | `geometry_msgs/PoseStamped`. **Required:** the node only processes images that have a matching pose |
| `right_camera_info_topic` | Source of `fx` and baseline, used if they are not set below |
| `fx`, `baseline` | Pixels and metres. Set **both** to ignore `camera_info`. `fx` is for the original image size |
| `depth_topic`, `disparity_topic` | Output topics |
| `sync_slop` | Largest time difference in seconds between left, right and pose |
| `min_disparity`, `max_depth` | Pixels outside these limits become NaN in the depth image |
| `left_input_name`, `right_input_name`, `disparity_output_name` | Tensor names. For LibTorch they are always `left_image`, `right_image` and `disparity` |
| `links` | For split models whose names differ: `["output_of_A:input_of_B"]` |

**The `fx` and `baseline` in the file belong to one specific camera.** Replace them with yours, or set both to `0` to
read them from `camera_info`; otherwise the depth is wrong.

## Run

```bash
pixi run -e amd launch                 # starts a ROS master if none is running
```

On startup the node prints the model's tensors, runs it twice to warm up, and logs `ready (...)`. Then, from
`pixi shell -e amd` in another terminal:

```bash
rosbag play your_stereo.bag            # or your camera driver
rostopic hz /depth/image
rviz                                   # look at /disparity/image first; it is easier to judge than depth
```

| Output | Type | Content |
|---|---|---|
| `depth/image` | `32FC1` | Metres. NaN = invalid |
| `disparity/image` | `32FC1` | Pixels, at the input image size |

Both carry the header of the left image.

## Build without pixi

Use this for TensorRT or MIGraphX, or to add the package to an existing catkin workspace. You need ROS Noetic with
`cv_bridge` and `message_filters`.

```bash
cd ~/catkin_ws/src && git clone https://github.com/khshmt/ffs_xgpu_ros.git && cd ..
catkin_make <flags from the table>
source devel/setup.bash
```

| Backend | Needs | Flags |
|---|---|---|
| LibTorch | CUDA or ROCm torch | `-DTorch_DIR=$(python -c "import torch; print(torch.utils.cmake_prefix_path)")/Torch` |
| TensorRT | CUDA toolkit, TensorRT 8.5 or newer | `-DFFS_GPU_BACKEND=TENSORRT -DTENSORRT_ROOT=/path/to/TensorRT` |
| MIGraphX | ROCm with the HIP and MIGraphX development packages | `-DFFS_GPU_BACKEND=MIGRAPHX -DROCM_PATH=/opt/rocm` |

- With `catkin build`, put the flags after `--cmake-args`.
- For LibTorch on AMD, also set the `ROCM_PATH` environment variable to the ROCm folder.
- The backend choice is cached. Delete `build/` and `devel/` before switching.

## Troubleshooting

**Build**

| Message | Fix |
|---|---|
| `No GPU backend selected` | `FFS_GPU_BACKEND` must be `LIBTORCH`, `TENSORRT` or `MIGRAPHX`. Clean and rebuild. |
| `TensorRT not found` | Set `-DTENSORRT_ROOT`. |
| `could not find hip` or `migraphx` | Install the ROCm development packages or set `ROCM_PATH`. |
| `ROCm library not found` warning | `ROCM_PATH` is wrong or ROCm is incomplete. With pixi: `pixi run -e amd rocm-init`. |

**Startup**

| Message | Fix |
|---|---|
| `package 'ffs_xgpu_ros' not found` | Build first, then open a new `pixi shell` (or source `devel/setup.bash`). |
| `LibTorch sees no GPU` | Run `check-gpu`. Check the driver; on AMD, your user may need the `render` and `video` groups. |
| `has no valid 'ffs_shape' extra file` | Convert the model with `export_model.py`. |
| `deserialize failed` (TensorRT) | Rebuild the `.engine` on this machine. |
| `MIGraphX load failed` | Rebuild the `.mxr` on this machine. |
| `disparity output not found` (MIGraphX) | Restore the `.mxr.outputs` file or set `disparity_output_name: output_0`. |

**Running**

| Symptom | Likely cause |
|---|---|
| Node is ready but publishes nothing | A topic name is wrong, **no pose is published**, or the timestamps differ by more than `sync_slop` |
| `waiting for camera_info` | Wrong `right_camera_info_topic`, or set `fx` and `baseline` |
| Disparity looks like noise | Images not rectified, left and right swapped, or normalization applied twice |
| Depth has the wrong scale | `fx` or `baseline` is for another camera or image size, or the baseline is not in metres |
| Large holes close to the camera | `max_disp` is too small for the model size |
| `miopenStatusUnknownError` (AMD) | MIOpen cannot find the C++ headers. Convert the model with `export_model.py`, which avoids the affected operations, or install `g++` |

## Limitations

- Images must already be rectified, for example with `stereo_image_proc`.
- Inference runs in the subscriber callback, so frames are dropped when the GPU cannot keep up.
- Resizing and normalization run on the CPU.
- The topic in `left_image_resized` is advertised, but nothing is published on it yet.

## Repository layout

| Path | Content |
|---|---|
| `src/ffs_node.cpp` | The ROS node |
| `src/ffs_mx_build.cpp` | ONNX to `.mxr` compiler, built with the MIGraphX backend |
| `include/ffs_xgpu_ros/*_engine.hpp` | One file per backend, plus their common interface `infer_engine.hpp` |
| `scripts/export_model.py` | Model converter |
| `config/ffs.yaml`, `launch/ffs.launch` | Settings and launch file |
| `pixi.toml`, `pixi.lock` | The `amd` and `nvidia` environments |

## License

Apache-2.0 for this package. The FFS code and weights have their own license.
