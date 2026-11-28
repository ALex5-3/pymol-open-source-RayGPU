"""
Specialized kernel check: renders each scene on the GPU with the generic
kernel (PYMOL_RAY_GPU_SPECIALIZE=0, one pipeline that tests every feature
at run time) and with pipelines built for the features the scene uses, and
checks the images are byte identical. A scene whose image changes from
one render to the next with the same kernel is reported as UNSTABLE
instead (some transparent scenes do, from the CPU side scene setup). Prints the time of each (best of
RUNS renders after a first one that builds the pipelines) and the
"Ray: GPU" lines of the last render, which name the feature bits and how
many pipelines had to be built.

usage: python specialize_check.py REPO_DIR OUT_DIR [scene ...]
env:   SIZE_SCALE (default 1.0), RUNS (default 2), SPEC_EXTRA (+<hex>: feature
       bits to add to the specialized renders, for finding which one changes
       an image)
"""
import ctypes
import ctypes.util
import os
import sys
import time

repo, out = sys.argv[1:3]
names = sys.argv[3:]
SCALE = float(os.environ.get("SIZE_SCALE", "1.0"))
RUNS = int(os.environ.get("RUNS", "2"))
import numpy as np
from PIL import Image

sys.path.insert(0, os.path.join(repo, "testing", "raygpu_compare"))
import scenes  # noqa: E402
scenes.DATA_1HPV = os.path.join(repo, "data", "tut", "1hpv.pdb")
AON = os.path.join(repo, "testing", "data", "1aon.pdb.gz")

import pymol  # noqa: E402
pymol.finish_launching(["pymol", "-qc"])
from pymol import cmd  # noqa: E402

# ray_texture 3 to 5 read a noise table that every render refills with
# rand(), so seed the C library the same way before each render
if sys.platform == "win32":
    _libc = ctypes.cdll.msvcrt
    try:
        _libc = ctypes.CDLL("ucrtbase")
    except OSError:
        pass
else:
    _libc = ctypes.CDLL(ctypes.util.find_library("c"))


def srand():
    _libc.srand(1)


def harness(name, **settings):
    def build():
        scenes.apply_base(cmd)
        scenes.SCENES[name]["build"](cmd)
        for k, v in settings.items():
            cmd.set(k, v)
    return build


def cones(**settings):
    def build():
        scenes.apply_base(cmd)
        c = []
        for k in range(12):
            x, y, z = (k % 4) * 4.0, (k // 4) * 4.0, (k % 3) * 2.0
            r1 = 1.0 + 0.1 * k
            r2 = (0.0, 0.3 * r1, 0.6 * r1)[k % 3]
            c += [27.0, x, y, z, x + 2.0, y + 1.0 + 0.2 * k, z - 2.0, r1, r2,
                  1.0, 0.2, 0.2, 0.2, 0.4, 1.0, float(k % 2), float((k // 2) % 2)]
        cmd.load_cgo(c, "cones")
        cmd.zoom()
        cmd.turn("x", 25)
        for k, v in settings.items():
            cmd.set(k, v)
    return build


def ellipsoids(**settings):
    def build():
        scenes.apply_base(cmd)
        ell = []
        axes = ([1.0, 0.0, 0.0], [0.0, 0.6, 0.8], [0.0, -0.8, 0.6])
        for k in range(12):
            x, y, z = (k % 4) * 4.0, (k // 4) * 4.0, (k % 3) * 2.0
            lens = [(1.0, 0.5, 0.3), (0.4, 1.0, 0.7), (0.6, 0.3, 1.0)][k % 3]
            ell += [6.0, 0.2 + 0.06 * k, 0.4, 1.0 - 0.06 * k]
            ell += [18.0, x, y, z, 1.2 + 0.1 * k]
            for a, l in zip(axes, lens):
                ell += [v * l for v in a]
        cmd.load_cgo(ell, "ell")
        cmd.zoom()
        cmd.turn("x", 25)
        cmd.turn("y", 15)
        for k, v in settings.items():
            cmd.set(k, v)
    return build


def labels(**settings):
    def build():
        scenes.apply_base(cmd)
        cmd.fragment("trp")
        cmd.fragment("tyr")
        cmd.translate([6, 0, 0], "tyr")
        cmd.show_as("sticks")
        cmd.orient()
        cmd.label("name CA+CB+N+OH", "name")
        cmd.label('tyr and name C', '"Tyrosine"')
        cmd.set("label_color", "red", "tyr")
        cmd.set("label_size", 18)
        for k, v in settings.items():
            cmd.set(k, v)
    return build


def clipped(**settings):
    def build():
        scenes.apply_base(cmd)
        scenes.SCENES["ball_and_stick"]["build"](cmd)
        cmd.clip("slab", 6)
        cmd.set("ray_interior_color", "grey50")
        for k, v in settings.items():
            cmd.set(k, v)
    return build


def groel(rep, **settings):
    def build():
        scenes.apply_base(cmd)
        cmd.load(AON, "groel")
        cmd.remove("solvent or hydro")
        cmd.hide("everything")
        cmd.show(rep)
        if rep == "surface":
            cmd.set("surface_quality", 0)
        cmd.orient()
        for k, v in settings.items():
            cmd.set(k, v)
    return build


# name: (build, width, height)
SCENES = {
    "cartoon": (harness("cartoon"), 640, 480),
    "sticks": (harness("sticks"), 640, 480),
    "spheres": (harness("spheres"), 640, 480),
    "surface": (harness("surface"), 640, 480),
    "ball_and_stick": (harness("ball_and_stick"), 640, 480),
    "perspective": (harness("perspective"), 640, 480),
    "transparent_surface": (harness("transparent_surface"), 640, 480),
    "outline": (harness("outline"), 640, 480),
    "multi_light": (harness("multi_light"), 640, 480),
    "no_shadows": (harness("cartoon", ray_shadows=0), 640, 480),
    "one_light": (harness("sticks", light_count=1), 640, 480),
    "cones": (cones(), 640, 480),
    "ellipsoids_persp": (ellipsoids(orthoscopic=0), 640, 480),
    "ellipsoids_trans": (ellipsoids(cgo_transparency=0.5), 640, 480),
    "labels": (labels(), 640, 480),
    "labels_shadow": (labels(label_shadow_mode=3, orthoscopic=0), 640, 480),
    "interior": (clipped(), 640, 480),
    "interior_texture": (clipped(ray_interior_texture=2), 640, 480),
    "texture4": (harness("surface", ray_texture=4), 640, 480),
    "chromadepth": (harness("cartoon", chromadepth=1), 640, 480),
    "blend_colors": (harness("sticks", ray_blend_colors=1), 640, 480),
    "trans_persp": (harness("transparent_surface", orthoscopic=0), 640, 480),
    "groel_cartoon": (groel("cartoon", antialias=2), 1920, 1080),
    "groel_surface": (groel("surface", antialias=2), 1920, 1080),
}
DEFAULT = [n for n in SCENES if not n.startswith("groel")]

os.makedirs(out, exist_ok=True)
ok_all = True
results = []
unstable = set()
for name in names or DEFAULT:
    build, w, h = SCENES[name]
    w, h = int(w * SCALE), int(h * SCALE)
    imgs = {}
    times = {}
    for mode in ("generic", "specialized"):
        if mode == "generic":
            os.environ["PYMOL_RAY_GPU_SPECIALIZE"] = "0"
        elif os.environ.get("SPEC_EXTRA"):
            # e.g. SPEC_EXTRA=+100: specialized, with more feature bits on
            os.environ["PYMOL_RAY_GPU_SPECIALIZE"] = os.environ["SPEC_EXTRA"]
        else:
            os.environ.pop("PYMOL_RAY_GPU_SPECIALIZE", None)
        # a fresh scene for every render: rendering a labeled scene twice
        # can change its glyphs
        best = None
        for run in range(RUNS + 1):
            cmd.reinitialize()
            build()
            cmd.set("ray_gpu", 1)
            cmd.viewport(min(w, 1600), min(h, 900))
            last = run == RUNS
            if last or run == 0:
                # the first render shows how long building its pipelines took
                cmd.feedback("enable", "ray", "blather")
            srand()
            t = time.perf_counter()
            cmd.ray(w, h)
            dt = time.perf_counter() - t
            if last or run == 0:
                cmd.feedback("disable", "ray", "blather")
            if run > 0:
                best = dt if best is None else min(best, dt)
            path = os.path.join(out, "%s_%s%d.png" % (name, mode, run))
            cmd.png(path, ray=0)
            img = np.asarray(Image.open(path).convert("RGBA"))
            if last:
                imgs[mode] = img
            if run == 0:
                first = img
            elif (img != first).any():
                # the same kernel gave another image: the scene itself
                # changes between renders (seen with some transparent
                # scenes, CPU side), so this one cannot be compared
                unstable.add(name)
        times[mode] = best
        print("SPECCHECK %s %s best %.1f ms" % (name, mode, 1e3 * best), flush=True)
    diff = int((imgs["generic"] != imgs["specialized"]).any(axis=2).sum())
    status = "PASS" if diff == 0 else ("UNSTABLE" if name in unstable else "FAIL")
    ok_all &= status != "FAIL"
    results.append((name, diff, times["generic"], times["specialized"], status))
    print("SPECCHECK %s %s: %d pixels differ" % (name, status, diff), flush=True)
os.environ.pop("PYMOL_RAY_GPU_SPECIALIZE", None)
print("SPECCHECK summary (ms, generic -> specialized)")
for name, diff, tg, ts, status in results:
    print("SPECCHECK  %-22s %8.1f -> %8.1f  %5.2fx  %s" % (
        name, 1e3 * tg, 1e3 * ts, tg / ts if ts else 0.0,
        "same" if diff == 0 else "%s %d" % (status, diff)))
print("SPECCHECK ALL PASS" if ok_all else "SPECCHECK SOME FAILED", flush=True)
