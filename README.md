# PyMOL with GPU ray tracing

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

## Install

Prebuilt packages for Windows (x64), Linux (x86_64) and macOS (Apple silicon),
Python 3.11 to 3.14, are on the [Releases](https://github.com/ALex5-3/pymol-open-source-RayGPU/releases)
page. The install command for each release is in its notes, for example:

    pip install PySide6 "pymol==3.2.0a0" --find-links https://github.com/ALex5-3/pymol-open-source-RayGPU/releases/expanded_assets/raygpu-v1

Then start PyMOL with `pymol`. Use a fresh virtual environment if another
PyMOL is already installed in your Python. To build from source instead,
see [INSTALL](INSTALL).

## Turn it on and off

GPU ray tracing is off by default. In PyMOL:

    set ray_gpu, 1    # use the GPU for ray tracing
    set ray_gpu, 0    # back to the CPU ray tracer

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
