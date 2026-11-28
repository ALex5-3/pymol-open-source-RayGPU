"""
Buffer reuse check: renders a sequence of scenes of different sizes and
features on the GPU. Each scene is rendered first in the buffers the
previous (often bigger) scene left behind, then again in fresh buffers
(PYMOL_RAY_GPU_KEEP_BUFFERS=0 releases them after a render), and the two
images of the same scene build must be byte identical. (Two builds of
transparent_surface can differ in library mode, unrelated to the GPU, so
images are only compared within one build.) Also prints wall times.

usage: python keep_check.py REPO_DIR OUT_DIR
env:   SIZE_SCALE (default 1.0)
"""
import os
import sys
import time

import numpy as np
from PIL import Image

repo, out = sys.argv[1:3]
SCALE = float(os.environ.get("SIZE_SCALE", "1.0"))
sys.path.insert(0, os.path.join(repo, "testing", "raygpu_compare"))
import scenes  # noqa: E402

scenes.DATA_1HPV = os.path.join(repo, "data", "tut", "1hpv.pdb")
scenes.DATA_PEPT = os.path.join(repo, "data", "demo", "pept.pdb")
AON = os.path.join(repo, "testing", "data", "1aon.pdb.gz")

import pymol  # noqa: E402

pymol.finish_launching(["pymol", "-qc"])
from pymol import cmd  # noqa: E402


def groel():
    cmd.load(AON, "groel")
    cmd.remove("solvent or hydro")
    cmd.hide("everything")
    cmd.show("cartoon")
    cmd.orient()


# (name, builder, width, height, antialias): big first, so later smaller
# renders run in larger kept buffers holding older data
SEQ = [
    ("groel_cartoon", groel, 3840, 2160, 2),
    ("outline", scenes.SCENES["outline"]["build"], 1920, 1080, 1),
    ("transparent_surface", scenes.SCENES["transparent_surface"]["build"], 640, 480, 3),
    ("cartoon", scenes.SCENES["cartoon"]["build"], 1920, 1080, 2),
    ("multi_light", scenes.SCENES["multi_light"]["build"], 800, 600, 1),
    ("perspective", scenes.SCENES["perspective"]["build"], 1280, 720, 2),
    ("spheres", scenes.SCENES["spheres"]["build"], 640, 480, 0),
]

os.makedirs(out, exist_ok=True)


def shot(path):
    cmd.png(path, ray=0)
    return np.asarray(Image.open(path).convert("RGBA"))


ok_all = True
for name, build, w, h, aa in SEQ:
    w, h = int(w * SCALE), int(h * SCALE)
    cmd.reinitialize()
    scenes.apply_base(cmd)
    if name == "groel_cartoon":
        build()
    else:
        build(cmd)
    cmd.set("antialias", aa)
    cmd.set("ray_gpu", 1)
    cmd.viewport(min(w, 1600), min(h, 900))
    # 1. in the previous scene's buffers, released afterwards
    os.environ["PYMOL_RAY_GPU_KEEP_BUFFERS"] = "0"
    t = time.perf_counter()
    cmd.ray(w, h)
    t_reuse = time.perf_counter() - t
    a = shot(os.path.join(out, "%s_reused.png" % name))
    # 2. in fresh buffers, kept for the next scene
    os.environ["PYMOL_RAY_GPU_KEEP_BUFFERS"] = "1"
    t = time.perf_counter()
    cmd.ray(w, h)
    t_fresh = time.perf_counter() - t
    b = shot(os.path.join(out, "%s_fresh.png" % name))
    # 3. again in the kept buffers (the normal case), for the time
    t = time.perf_counter()
    cmd.ray(w, h)
    t_kept = time.perf_counter() - t
    diff = int((a != b).any(axis=2).sum()) if a.shape == b.shape else -1
    ok_all &= diff == 0
    print("KEEPCHECK %s %s: %d pixels differ (wall: reused %.1f ms, fresh %.1f ms,"
          " kept %.1f ms)" % (name, "PASS" if diff == 0 else "FAIL", diff,
                               1e3 * t_reuse, 1e3 * t_fresh, 1e3 * t_kept), flush=True)
os.environ.pop("PYMOL_RAY_GPU_KEEP_BUFFERS", None)
print("KEEPCHECK ALL PASS" if ok_all else "KEEPCHECK SOME FAILED", flush=True)
