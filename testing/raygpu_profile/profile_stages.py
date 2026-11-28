"""
Per-stage profile of GPU ray tracing (ray_gpu 1).

For each scene: build it, do one warm-up ray (geometry generation, GPU
warm-up), then REPEAT timed GPU rays with ray blather on, so PyMOL prints a
"Ray: GPU profile ms:" line per render. With CPU=1 also one CPU ray for
reference. Lines starting with "PROFILE" carry the Python wall time.

usage: python profile_stages.py REPO_DIR [scene ...]
env:   REPEAT (default 3), CPU (default 1), SIZE_SCALE (default 1.0)
"""

import os
import sys
import time

repo = sys.argv[1]
names = sys.argv[2:]
REPEAT = int(os.environ.get("REPEAT", "3"))
DO_CPU = os.environ.get("CPU", "1") == "1"
SCALE = float(os.environ.get("SIZE_SCALE", "1.0"))
sys.path.insert(0, os.path.join(repo, "testing", "raygpu_compare"))
import scenes  # noqa: E402

scenes.DATA_1HPV = os.path.join(repo, "data", "tut", "1hpv.pdb")
AON = os.path.join(repo, "testing", "data", "1aon.pdb.gz")

import pymol  # noqa: E402

pymol.finish_launching(["pymol", "-qc"])
from pymol import cmd  # noqa: E402


def hpv(rep):
    def build():
        scenes._load_1hpv(cmd)
        cmd.show(rep)
        cmd.orient()
    return build


def aon(rep):
    def build():
        cmd.load(AON, "groel")
        cmd.remove("solvent or hydro")
        cmd.hide("everything")
        cmd.show(rep)
        if rep == "surface":
            cmd.set("surface_quality", 0)
        cmd.orient()
    return build


SCENES = {
    # name: (builder, width, height, antialias)
    "small_cartoon": (hpv("cartoon"), 1920, 1080, 2),
    "small_surface": (hpv("surface"), 1920, 1080, 2),
    "groel_spheres": (aon("spheres"), 3840, 2160, 2),
    "groel_cartoon": (aon("cartoon"), 3840, 2160, 2),
    "groel_surface": (aon("surface"), 3840, 2160, 2),
}

for name in names or list(SCENES):
    build, w, h, aa = SCENES[name]
    w, h = int(w * SCALE), int(h * SCALE)
    cmd.reinitialize()
    scenes.apply_base(cmd)
    t = time.perf_counter()
    build()
    cmd.set("antialias", aa)
    cmd.set("ray_gpu", 1)
    cmd.viewport(min(w, 1600), min(h, 900))
    cmd.ray(w, h)  # warm-up: builds geometry, first GPU use
    print("PROFILE %s warmup %.3f s" % (name, time.perf_counter() - t), flush=True)
    cmd.feedback("enable", "ray", "blather")
    for i in range(REPEAT):
        t = time.perf_counter()
        cmd.ray(w, h)
        print("PROFILE %s gpu %d wall %.1f ms" % (name, i, 1e3 * (time.perf_counter() - t)),
              flush=True)
    cmd.feedback("disable", "ray", "blather")
    if DO_CPU:
        cmd.set("ray_gpu", 0)
        t = time.perf_counter()
        cmd.ray(w, h)
        print("PROFILE %s cpu wall %.1f ms" % (name, 1e3 * (time.perf_counter() - t)),
              flush=True)
print("PROFILE done", flush=True)
