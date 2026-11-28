"""
Parallel BVH build check: for each scene, renders on the GPU with the BVH
built on 1 thread and on all threads (PYMOL_RAY_GPU_BVH_THREADS), and
checks the images are byte identical. Also prints timings and the
"GPU profile" lines.

usage: python bvh_check.py REPO_DIR OUT_DIR [scene ...]
env:   SIZE_SCALE (default 1.0)
"""
import os
import sys
import time

repo, out = sys.argv[1:3]
names = sys.argv[3:]
SCALE = float(os.environ.get("SIZE_SCALE", "1.0"))
import numpy as np
from PIL import Image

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
    "small_cartoon": (hpv("cartoon"), 1920, 1080, 2),
    "groel_spheres": (aon("spheres"), 3840, 2160, 2),
    "groel_cartoon": (aon("cartoon"), 3840, 2160, 2),
    "groel_cartoon_persp4": (aon("cartoon"), 1920, 1080, 1),
}

os.makedirs(out, exist_ok=True)
ok_all = True
for name in names or list(SCENES):
    build, w, h, aa = SCENES[name]
    w, h = int(w * SCALE), int(h * SCALE)
    cmd.reinitialize()
    scenes.apply_base(cmd)
    build()
    if name.endswith("persp4"):
        cmd.set("orthoscopic", 0)
        cmd.set("light_count", 4)
    cmd.set("antialias", aa)
    cmd.set("ray_gpu", 1)
    cmd.viewport(min(w, 1600), min(h, 900))
    cmd.ray(w, h)
    imgs = {}
    for threads in ("1", "0"):
        if threads == "1":
            os.environ["PYMOL_RAY_GPU_BVH_THREADS"] = "1"
        else:
            os.environ.pop("PYMOL_RAY_GPU_BVH_THREADS", None)
        cmd.feedback("enable", "ray", "blather")
        t = time.perf_counter()
        cmd.ray(w, h)
        dt = time.perf_counter() - t
        cmd.feedback("disable", "ray", "blather")
        path = os.path.join(out, "%s_bvh%s.png" % (name, "1" if threads == "1" else "all"))
        cmd.png(path, ray=0)
        imgs[threads] = np.asarray(Image.open(path).convert("RGBA"))
        print("BVHCHECK %s threads=%s wall %.1f ms" % (name, threads if threads == "1" else "all", 1e3 * dt), flush=True)
    diff = int((imgs["1"] != imgs["0"]).any(axis=2).sum())
    ok_all &= diff == 0
    print("BVHCHECK %s %s: %d pixels differ" % (name, "PASS" if diff == 0 else "FAIL", diff), flush=True)
os.environ.pop("PYMOL_RAY_GPU_BVH_THREADS", None)
print("BVHCHECK ALL PASS" if ok_all else "BVHCHECK SOME FAILED", flush=True)
