# Help test GPU ray tracing

PyMOL can ray trace images on the graphics card (the `ray_gpu` setting).
It is tested on NVIDIA, Intel and Apple GPUs. If you have another GPU,
especially an **AMD Radeon**, you can help by running one script and
sharing the report. It takes about 10 minutes, most of it building PyMOL.

## 1. Build PyMOL from this repository

You need Python 3.10 or newer, git, and a recent graphics driver.

Linux (Ubuntu or Debian):

```
sudo apt install git build-essential python3-dev python3-venv \
    libfreetype6-dev libglew-dev libglm-dev libpng-dev libxml2-dev \
    libnetcdf-dev libvulkan-dev glslang-tools mesa-vulkan-drivers vulkan-tools
git clone https://github.com/ALex5-3/pymol-open-source-RayGPU
cd pymol-open-source-RayGPU
python3 -m venv venv && . venv/bin/activate
pip install --config-settings ray-gpu=yes '.[dev]'
```

Windows (with [Miniforge](https://github.com/conda-forge/miniforge)):

```
conda create -n raygpu -c conda-forge python=3.12 pip freetype glew glm libpng libxml2-devel libnetcdf libvulkan-headers glslang
conda activate raygpu
git clone https://github.com/ALex5-3/pymol-open-source-RayGPU
cd pymol-open-source-RayGPU
pip install --config-settings ray-gpu=yes ".[dev]"
```

macOS: same as Windows, plus `brew install molten-vk vulkan-loader`.

## 2. Run the test

From the repository folder:

```
python testing/raygpu_volunteer/volunteer_test.py
```

If your computer has two GPUs (for example a Radeon card and graphics
built into the CPU), choose one with `--device amd` or `--device 1`.

## 3. Share the report

The script prints a report and saves it to
`testing/raygpu_volunteer/out/report.md`. Open a new issue with the
"GPU test report" form and paste it in. The report contains your OS,
CPU and GPU names and the test results, nothing else.
