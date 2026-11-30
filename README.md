# PyMOL with GPU ray tracing

![PyMOL ray tracing on the GPU: GroEL rendered in 0.6 s on an RTX 4070 Ti instead of 26 s on the CPU](docs/raygpu-collage.png)

> ## Quick start: nothing to install
>
> 1. Download the file for your computer:
>    **[Windows](https://github.com/ALex5-3/pymol-open-source-RayGPU/releases/latest/download/PyMOL-GPU-Windows.zip)** ·
>    **[Mac (Apple M1 or newer)](https://github.com/ALex5-3/pymol-open-source-RayGPU/releases/latest/download/PyMOL-GPU-macOS.zip)** ·
>    **[Linux](https://github.com/ALex5-3/pymol-open-source-RayGPU/releases/latest/download/PyMOL-GPU-Linux.tar.gz)**
> 2. Unzip it, for example onto your Desktop (Windows: right-click the file, then "Extract All").
> 3. Open the new folder and double-click **PyMOL-GPU** (on Linux, run `PyMOL-GPU.sh`).
>
> That's it. No admin rights are needed, and the first start takes up to a minute.
> Ray tracing (`ray`, or saving a picture with `png ... ray=1`) now uses your graphics card.
> Your normal PyMOL keeps working as before. To remove this one, delete the folder.
>
> Type `set ray_gpu, 0` to go back to the normal ray tracer, and `set ray_gpu, 1` to use the graphics card again.
>
> If Windows asks whether to run the file, click "Run" (or "More info", then "Run anyway").
> If the Mac says the file can't be opened, open System Settings, then Privacy & Security, and click "Open Anyway".

This is a fork of [Open-Source PyMOL](https://github.com/schrodinger/pymol-open-source)
that runs PyMOL's ray tracer (`ray`, `png ray=1`) on the graphics card.
It uses Vulkan, so it works with GPUs from any vendor, and the pictures are
the same as from PyMOL's own CPU ray tracer. Everything else in PyMOL is
unchanged. If a scene uses a feature the GPU path does not handle, or there
is no GPU, PyMOL quietly uses the CPU ray tracer as before.

## How much faster

GroEL (PDB 1AON), 3840x2160 image, `antialias 2`:

| | surface |
|---|---|
| CPU ray tracer (Intel i7-13700K) | 26 s |
| Intel UHD 770 (integrated graphics of the same CPU) | 1.6 s |
| NVIDIA RTX 4070 Ti | 0.6 s |

Even the integrated Intel graphics beat the CPU on every test scene. On each
GPU the images were compared with the CPU ray tracer on 9 reference scenes
(sticks, spheres, cartoon, surfaces, transparency, outlines, perspective,
several lights) and match it.

## Supported hardware

| GPU | status |
|---|---|
| NVIDIA (Windows) | tested |
| Intel integrated graphics (Windows) | tested |
| Apple silicon Macs (through MoltenVK) | works, tested in CI |
| AMD | should work with its Vulkan driver, test results pending |
| Linux (any vendor) | tested with Mesa software Vulkan, not yet on a real GPU |

A normal graphics driver already includes Vulkan on Windows and Linux.
On a Mac, install MoltenVK once with [Homebrew](https://brew.sh): `brew install molten-vk`.

## Other ways to install

### Into an Open-Source PyMOL you already have

Paste this line into the PyMOL command line and press Enter:

    /exec(__import__("urllib.request").request.urlopen("https://raw.githubusercontent.com/ALex5-3/pymol-open-source-RayGPU/master/raygpu_install.py").read())

It downloads the matching package and replaces the PyMOL core of that
installation, then you restart PyMOL. On Windows a small window opens and
finishes the job after you close PyMOL. This works for Open-Source PyMOL
installed with pip or conda on Python 3.11 to 3.14. It does not work for the
commercial PyMOL from Schrodinger, use the quick start download there. To go
back, reinstall PyMOL the way you installed it first.

### With pip

The quick start above needs nothing installed. If you already use PyMOL from
Python, there are also prebuilt packages (wheels) for Windows (x64), Linux
(x86_64) and macOS (Apple silicon), Python 3.11 to 3.14, on the
[Releases](https://github.com/ALex5-3/pymol-open-source-RayGPU/releases) page.
The command for each release is in its notes, for example:

    pip install PySide6 "pymol==3.2.0a0" --find-links https://github.com/ALex5-3/pymol-open-source-RayGPU/releases/expanded_assets/raygpu-v1

This replaces a PyMOL that was installed with pip into the same Python.
With the wheels on a Mac, also run `brew install molten-vk` once. To build from source, see
[INSTALL](INSTALL).

## Turn it on and off

GPU ray tracing is on by default. In PyMOL:

    set ray_gpu, 0    # back to the CPU ray tracer
    set ray_gpu, 1    # use the GPU for ray tracing again

The setting belongs to your PyMOL, not to the scene: loading a `.pse`
session, for example one saved in another PyMOL version, does not change it.

To see which path rendered an image, run `feedback enable, ray, blather`
before `ray`. It prints `Ray: GPU (<your GPU>)` or the reason it used the CPU.
With several GPUs, pick one with the environment variable
`PYMOL_RAY_GPU_DEVICE` (an index or part of the name, for example `intel`).
Technical details are in [layer1/raygpu/README.md](layer1/raygpu/README.md).

---

[![CI](https://github.com/schrodinger/pymol-open-source/workflows/CI/badge.svg)](https://github.com/schrodinger/pymol-open-source/actions)

<img src="./data/pymol/icons/icon2.svg" height="100" align="right" />

# Open-Source PyMOL

[Open-source foundation](https://pymol.org/#opensource) of the user-sponsored PyMOL molecular visualization system.

The commercial PyMOL product ("Incentive PyMOL") with maintenance and support is available from https://pymol.org

## Installation

See [INSTALL](INSTALL).

## Contributing

See [DEVELOPERS](DEVELOPERS).

## License

Copyright (c) [Schrodinger, LLC](https://www.schrodinger.com/)

Published under a BSD-like license, see [LICENSE](LICENSE).
