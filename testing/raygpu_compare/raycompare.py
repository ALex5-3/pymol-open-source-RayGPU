#!/usr/bin/env python3
"""
CPU versus GPU ray tracing comparison harness for PyMOL.

Renders a fixed set of scenes (see scenes.py) with PyMOL's ray tracer,
stores reference images and timings, and compares a candidate renderer
(for example the ``ray_gpu`` path) against them pixel by pixel.

Typical use:

    # 1. Render CPU reference images and timings
    python testing/raygpu_compare/raycompare.py reference

    # 2. Check that the CPU path reproduces its own references
    python testing/raygpu_compare/raycompare.py compare --candidate cpu

    # 3. Compare the GPU path against the CPU references
    python testing/raygpu_compare/raycompare.py compare --candidate gpu

    # Compare any two images directly
    python testing/raygpu_compare/raycompare.py diff a.png b.png

Exit status of ``compare`` and ``diff``: 0 if every scene passes, 1 if any
scene is outside tolerance, 2 for setup errors (missing references,
missing ray_gpu setting, and so on).
"""

import argparse
import datetime
import hashlib
import json
import os
import platform
import statistics
import subprocess
import sys
import time

import numpy as np
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import scenes as scene_defs  # noqa: E402

DEFAULT_OUT = os.path.join(HERE, "out")
DEFAULT_SIZE = (640, 480)

# Default tolerances. A pixel is "bad" when any RGB channel differs by more
# than pixel_tol (0..255). A scene passes when the fraction of bad pixels is
# at most max_bad_fraction and the mean absolute channel difference is at
# most max_mean_diff.
DEFAULT_PIXEL_TOL = 8
DEFAULT_MAX_BAD_FRACTION = 0.005
DEFAULT_MAX_MEAN_DIFF = 1.0


class SetupError(Exception):
    pass


# ----------------------------------------------------------------------
# Image comparison (no PyMOL needed)
# ----------------------------------------------------------------------


def load_rgb(path):
    """Load an image as an (H, W, 3) uint8 array, compositing alpha on white."""
    img = Image.open(path)
    if img.mode in ("RGBA", "LA") or "transparency" in img.info:
        img = img.convert("RGBA")
        bg = Image.new("RGBA", img.size, (255, 255, 255, 255))
        img = Image.alpha_composite(bg, img)
    return np.asarray(img.convert("RGB"), dtype=np.uint8)


def compare_arrays(ref, cand, pixel_tol=DEFAULT_PIXEL_TOL,
                   max_bad_fraction=DEFAULT_MAX_BAD_FRACTION,
                   max_mean_diff=DEFAULT_MAX_MEAN_DIFF):
    """Compare two (H, W, 3) uint8 images. Returns a metrics dict."""
    if ref.shape != cand.shape:
        return {
            "passed": False,
            "reason": "size mismatch: reference %s, candidate %s"
                      % (ref.shape[1::-1], cand.shape[1::-1]),
        }
    diff = np.abs(ref.astype(np.int16) - cand.astype(np.int16))
    per_pixel = diff.max(axis=2)
    bad = per_pixel > pixel_tol
    mse = float(np.mean(diff.astype(np.float64) ** 2))
    psnr = float("inf") if mse == 0 else 10.0 * np.log10(255.0 ** 2 / mse)
    bad_fraction = float(bad.mean())
    mean_diff = float(diff.mean())
    reasons = []
    if bad_fraction > max_bad_fraction:
        reasons.append("bad pixels %.3f%% > %.3f%%"
                       % (100 * bad_fraction, 100 * max_bad_fraction))
    if mean_diff > max_mean_diff:
        reasons.append("mean diff %.3f > %.3f" % (mean_diff, max_mean_diff))
    return {
        "passed": not reasons,
        "reason": "; ".join(reasons),
        "max_diff": int(diff.max()),
        "mean_diff": mean_diff,
        "bad_pixels": int(bad.sum()),
        "bad_fraction": bad_fraction,
        "psnr_db": psnr,
        "pixel_tol": pixel_tol,
        "_per_pixel": per_pixel,
    }


def write_diff_image(ref, per_pixel, pixel_tol, path):
    """Faded grayscale reference with differences painted on top.

    Differences within tolerance are drawn in yellow, pixels over the
    tolerance in red, both scaled by magnitude.
    """
    gray = ref.astype(np.float32).mean(axis=2, keepdims=True)
    base = np.repeat(255 - (255 - gray) * 0.3, 3, axis=2)
    mag = np.clip(per_pixel.astype(np.float32) * 8.0, 0, 255)[..., None]
    over = (per_pixel > pixel_tol)[..., None]
    some = (per_pixel > 0)[..., None]
    red = np.array([255, 0, 0], np.float32)
    yellow = np.array([255, 200, 0], np.float32)
    alpha = np.clip(mag / 255.0 + 0.35, 0, 1)
    out = np.where(over, base * (1 - alpha) + red * alpha, base)
    out = np.where(some & ~over, base * (1 - alpha * 0.6) + yellow * alpha * 0.6, out)
    Image.fromarray(out.astype(np.uint8)).save(path)


def public(metrics):
    return {k: v for k, v in metrics.items() if not k.startswith("_")}


# ----------------------------------------------------------------------
# PyMOL rendering
# ----------------------------------------------------------------------

_cmd = None


def get_cmd():
    """Start PyMOL in library mode (no GUI) once and return cmd."""
    global _cmd
    if _cmd is None:
        try:
            import pymol
            from pymol import cmd
        except ImportError as e:
            raise SetupError("cannot import pymol (%s). Build and install "
                             "this repository first, for example "
                             "'pip install --no-build-isolation .'" % e)
        _cmd = cmd
    return _cmd


def has_setting(cmd, name):
    try:
        return name in cmd.setting.get_name_list()
    except Exception:
        return False


def parse_set_args(pairs):
    out = []
    for pair in pairs or []:
        if "=" not in pair:
            raise SetupError("--set expects name=value, got %r" % pair)
        name, value = pair.split("=", 1)
        out.append((name.strip(), value.strip()))
    return out


def candidate_settings(cmd, candidate, extra):
    """Settings that turn on the candidate renderer."""
    settings = []
    if candidate == "gpu":
        if not has_setting(cmd, "ray_gpu"):
            raise SetupError("this PyMOL build has no 'ray_gpu' setting yet. "
                             "Use --candidate cpu for a self check, or "
                             "--candidate custom with --set.")
        settings.append(("ray_gpu", "1"))
    settings.extend(extra)
    for name, _ in settings:
        if not has_setting(cmd, name):
            raise SetupError("unknown PyMOL setting %r" % name)
    return settings


def render_scene(record, width, height, repeat, png_path, settings=(),
                 threads=None):
    """Build a scene, ray trace it `repeat` times, save the last image.

    Returns the list of ray trace wall clock times in seconds. Only the
    cmd.ray call is timed, so scene loading and geometry generation are
    excluded, but PyMOL's own scene capture and voxel map build are included
    (they are part of every ray trace).
    """
    cmd = get_cmd()
    cmd.reinitialize()
    # RayGPU defaults to on. Start from the CPU for every reference and
    # self-check, then apply any explicit candidate settings below.
    if has_setting(cmd, "ray_gpu"):
        cmd.set("ray_gpu", 0)
    if threads:
        cmd.set("max_threads", threads)
    scene_defs.apply_base(cmd)
    record["build"](cmd)
    for name, value in settings:
        cmd.set(name, value)
    cmd.viewport(width, height)
    times = []
    for _ in range(max(1, repeat)):
        t0 = time.perf_counter()
        cmd.ray(width, height)
        times.append(time.perf_counter() - t0)
    cmd.png(png_path, ray=0)
    if not os.path.exists(png_path):
        raise SetupError("PyMOL did not write %s" % png_path)
    return times


def environment_info():
    info = {
        "timestamp": datetime.datetime.now(datetime.timezone.utc)
                     .isoformat(timespec="seconds"),
        "platform": platform.platform(),
        "machine": platform.machine(),
        "processor": platform.processor(),
        "python": platform.python_version(),
        "cpu_count": os.cpu_count(),
    }
    try:
        cmd = get_cmd()
        info["pymol_version"] = cmd.get_version()[0]
        info["max_threads"] = int(cmd.get_setting_int("max_threads"))
    except SetupError:
        pass
    try:
        info["git_commit"] = subprocess.check_output(
            ["git", "-C", scene_defs.REPO, "rev-parse", "--short", "HEAD"],
            stderr=subprocess.DEVNULL, text=True).strip()
    except Exception:
        pass
    return info


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        h.update(f.read())
    return h.hexdigest()


def parse_size(text):
    try:
        w, h = text.lower().split("x")
        return int(w), int(h)
    except ValueError:
        raise argparse.ArgumentTypeError("size must look like 640x480")


def ms(seconds):
    return 1000.0 * seconds


# ----------------------------------------------------------------------
# Commands
# ----------------------------------------------------------------------


def cmd_list(args):
    for r in scene_defs.get():
        print("%-20s milestone %d  %s" % (r["name"], r["milestone"],
                                         ", ".join(r["features"])))
        print("%-20s %s" % ("", r["doc"]))
    return 0


def cmd_reference(args):
    records = scene_defs.get(args.scenes, args.milestone)
    ref_dir = os.path.join(args.out, "reference")
    os.makedirs(ref_dir, exist_ok=True)
    width, height = args.size
    manifest = {
        "environment": environment_info(),
        "size": [width, height],
        "repeat": args.repeat,
        "base_settings": scene_defs.BASE_SETTINGS,
        "scenes": {},
    }
    # Keep entries for scenes not rendered this time.
    manifest_path = os.path.join(ref_dir, "manifest.json")
    if os.path.exists(manifest_path) and args.scenes:
        with open(manifest_path) as f:
            old = json.load(f)
        if old.get("size") == [width, height]:
            manifest["scenes"].update(old.get("scenes", {}))

    print("Rendering CPU references at %dx%d, %d run(s) each, into %s"
          % (width, height, args.repeat, ref_dir))
    for r in records:
        png = os.path.join(ref_dir, r["name"] + ".png")
        times = render_scene(r, width, height, args.repeat, png,
                             threads=args.threads)
        med = statistics.median(times)
        manifest["scenes"][r["name"]] = {
            "file": r["name"] + ".png",
            "milestone": r["milestone"],
            "features": r["features"],
            "times_s": times,
            "median_s": med,
            "sha256": sha256(png),
        }
        print("  %-20s %8.1f ms (median of %d)" % (r["name"], ms(med), len(times)))
    with open(manifest_path, "w") as f:
        json.dump(manifest, f, indent=2)
    print("Wrote %s" % manifest_path)
    return 0


def cmd_compare(args):
    ref_dir = args.ref or os.path.join(args.out, "reference")
    manifest_path = os.path.join(ref_dir, "manifest.json")
    if not os.path.exists(manifest_path):
        raise SetupError("no references in %s. Run 'raycompare.py reference' "
                         "first." % ref_dir)
    with open(manifest_path) as f:
        manifest = json.load(f)
    width, height = manifest["size"]

    names = args.scenes or [n for n in manifest["scenes"]
                            if n in scene_defs.SCENES]
    records = scene_defs.get(names, args.milestone)
    missing = [r["name"] for r in records if r["name"] not in manifest["scenes"]]
    if missing:
        raise SetupError("no reference for scene(s): " + ", ".join(missing))

    cmd = get_cmd()
    settings = candidate_settings(cmd, args.candidate, parse_set_args(args.set))
    label = args.label or args.candidate
    run_dir = os.path.join(args.out, label)
    os.makedirs(run_dir, exist_ok=True)

    print("Comparing candidate '%s' (%s) against %s at %dx%d"
          % (label, ", ".join("%s=%s" % s for s in settings) or "no extra settings",
             ref_dir, width, height))
    results = []
    for r in records:
        ref_entry = manifest["scenes"][r["name"]]
        png = os.path.join(run_dir, r["name"] + ".png")
        times = render_scene(r, width, height, args.repeat, png, settings,
                             threads=args.threads)
        ref_img = load_rgb(os.path.join(ref_dir, ref_entry["file"]))
        cand_img = load_rgb(png)
        m = compare_arrays(ref_img, cand_img, args.pixel_tol,
                           args.max_bad_fraction, args.max_mean_diff)
        diff_png = None
        if "_per_pixel" in m and m["max_diff"] > 0:
            diff_png = os.path.join(run_dir, r["name"] + ".diff.png")
            write_diff_image(ref_img, m["_per_pixel"], args.pixel_tol, diff_png)
        med = statistics.median(times)
        res = dict(public(m))
        res.update({
            "scene": r["name"],
            "milestone": r["milestone"],
            "ref_median_s": ref_entry["median_s"],
            "cand_times_s": times,
            "cand_median_s": med,
            "speedup": ref_entry["median_s"] / med if med > 0 else None,
            "image": os.path.relpath(png, run_dir),
            "diff_image": diff_png and os.path.relpath(diff_png, run_dir),
        })
        results.append(res)
        print("  " + format_line(res))

    report = {
        "candidate": label,
        "settings": dict(settings),
        "reference_dir": os.path.abspath(ref_dir),
        "reference_environment": manifest.get("environment"),
        "environment": environment_info(),
        "tolerance": {
            "pixel_tol": args.pixel_tol,
            "max_bad_fraction": args.max_bad_fraction,
            "max_mean_diff": args.max_mean_diff,
        },
        "results": results,
    }
    with open(os.path.join(run_dir, "results.json"), "w") as f:
        json.dump(report, f, indent=2)
    with open(os.path.join(run_dir, "report.md"), "w") as f:
        f.write(markdown_report(report))
    failed = [r["scene"] for r in results if not r["passed"]]
    print("Report: %s" % os.path.join(run_dir, "report.md"))
    if failed:
        print("FAILED: " + ", ".join(failed))
        return 1
    print("All %d scene(s) within tolerance." % len(results))
    return 0


def format_line(res):
    if "max_diff" not in res:
        return "%-20s FAIL  %s" % (res["scene"], res["reason"])
    return ("%-20s %s  ref %8.1f ms  cand %8.1f ms  x%5.2f  max %3d  "
            "mean %.3f  bad %.3f%%  PSNR %s%s" % (
                res["scene"], "pass" if res["passed"] else "FAIL",
                ms(res["ref_median_s"]), ms(res["cand_median_s"]),
                res["speedup"] or 0, res["max_diff"], res["mean_diff"],
                100 * res["bad_fraction"], fmt_psnr(res["psnr_db"]),
                ("  (" + res["reason"] + ")") if res["reason"] else ""))


def fmt_psnr(v):
    return "inf" if v == float("inf") else "%.1f dB" % v


def markdown_report(report):
    tol = report["tolerance"]
    lines = [
        "# Ray trace comparison: %s" % report["candidate"],
        "",
        "Settings: %s" % (", ".join("%s=%s" % kv for kv in report["settings"].items())
                          or "none (plain CPU)"),
        "",
        "Tolerance: a pixel is bad when a channel differs by more than %d. "
        "A scene passes with at most %.3f%% bad pixels and mean difference "
        "at most %.2f." % (tol["pixel_tol"], 100 * tol["max_bad_fraction"],
                           tol["max_mean_diff"]),
        "",
        "| Scene | Milestone | CPU ref (ms) | Candidate (ms) | Speedup | Max diff "
        "| Mean diff | Bad pixels | PSNR | Result |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    for r in report["results"]:
        if "max_diff" not in r:
            lines.append("| %s | %d | | | | | | | | FAIL: %s |"
                         % (r["scene"], r["milestone"], r["reason"]))
            continue
        lines.append("| %s | %d | %.1f | %.1f | %.2fx | %d | %.3f | %.3f%% | %s | %s |" % (
            r["scene"], r["milestone"], ms(r["ref_median_s"]),
            ms(r["cand_median_s"]), r["speedup"] or 0, r["max_diff"],
            r["mean_diff"], 100 * r["bad_fraction"], fmt_psnr(r["psnr_db"]),
            "pass" if r["passed"] else "FAIL: " + r["reason"]))
    env = report.get("environment") or {}
    lines += ["", "Machine: %s, %s CPUs, PyMOL %s, commit %s" % (
        env.get("platform"), env.get("cpu_count"), env.get("pymol_version"),
        env.get("git_commit")), ""]
    return "\n".join(lines)


def cmd_diff(args):
    a = load_rgb(args.a)
    b = load_rgb(args.b)
    m = compare_arrays(a, b, args.pixel_tol, args.max_bad_fraction,
                       args.max_mean_diff)
    if args.diff_image and "_per_pixel" in m:
        write_diff_image(a, m["_per_pixel"], args.pixel_tol, args.diff_image)
    print(json.dumps(public(m), indent=2))
    return 0 if m["passed"] else 1


# ----------------------------------------------------------------------


def add_tolerance_args(p):
    p.add_argument("--pixel-tol", type=int, default=DEFAULT_PIXEL_TOL,
                   help="per channel difference (0-255) above which a pixel "
                        "counts as bad (default %(default)s)")
    p.add_argument("--max-bad-fraction", type=float,
                   default=DEFAULT_MAX_BAD_FRACTION,
                   help="allowed fraction of bad pixels (default %(default)s)")
    p.add_argument("--max-mean-diff", type=float, default=DEFAULT_MAX_MEAN_DIFF,
                   help="allowed mean absolute channel difference "
                        "(default %(default)s)")


def add_render_args(p):
    p.add_argument("--scenes", nargs="+", help="scene names (default: all)")
    p.add_argument("--milestone", type=int,
                   help="only scenes up to this GPU milestone")
    p.add_argument("--repeat", type=int, default=3,
                   help="ray traces per scene for timing (default %(default)s)")
    p.add_argument("--threads", type=int,
                   help="PyMOL max_threads (default: PyMOL's own default)")
    p.add_argument("--out", default=DEFAULT_OUT,
                   help="output directory (default %(default)s)")


def main(argv=None):
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("list", help="list scenes")
    p.set_defaults(func=cmd_list)

    p = sub.add_parser("reference", help="render CPU reference images and timings")
    add_render_args(p)
    p.add_argument("--size", type=parse_size, default=DEFAULT_SIZE,
                   help="image size WxH (default 640x480)")
    p.set_defaults(func=cmd_reference)

    p = sub.add_parser("compare", help="render a candidate and compare to references")
    add_render_args(p)
    p.add_argument("--candidate", choices=["gpu", "cpu", "custom"], default="gpu",
                   help="gpu sets ray_gpu=1, cpu sets ray_gpu=0 when available, "
                        "custom applies only --set (default %(default)s)")
    p.add_argument("--set", action="append", metavar="NAME=VALUE",
                   help="extra PyMOL setting for the candidate, repeatable")
    p.add_argument("--label", help="name for the output folder (default: candidate)")
    p.add_argument("--ref", help="reference directory (default: OUT/reference)")
    add_tolerance_args(p)
    p.set_defaults(func=cmd_compare)

    p = sub.add_parser("diff", help="compare two image files")
    p.add_argument("a")
    p.add_argument("b")
    p.add_argument("--diff-image", help="write a diff visualization here")
    add_tolerance_args(p)
    p.set_defaults(func=cmd_diff)

    args = parser.parse_args(argv)
    try:
        return args.func(args)
    except (SetupError, KeyError) as e:
        print("error: %s" % e, file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
