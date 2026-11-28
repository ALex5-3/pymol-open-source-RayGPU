#!/usr/bin/env python3
"""
GPU ray tracing test for volunteers.

Checks PyMOL's GPU ray tracer (the ray_gpu setting) on your graphics card
and writes a short report you can paste into a GitHub issue. Run it from
the repository root after installing PyMOL from this repository:

    python testing/raygpu_volunteer/volunteer_test.py

It takes a few minutes and changes nothing outside the folder
testing/raygpu_volunteer/out. See README.md next to this file.
"""

import argparse
import datetime
import json
import os
import platform
import shutil
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
OUT = os.path.join(HERE, "out")
HARNESS = os.path.join(ROOT, "testing", "raygpu_compare", "raycompare.py")
HARNESS_BRANCH = "claude/project-thread-3dogx4"

PROBE = """
from pymol import cmd
cmd.feedback("enable", "ray", "blather")
cmd.fragment("trp")
cmd.show_as("sticks")
cmd.orient()
cmd.set("ray_gpu", 1)
cmd.png(%r, width=400, height=300, ray=1)
"""


def run(cmd, env=None, timeout=1800):
    """Run a command, return (exit code, combined output)."""
    try:
        p = subprocess.run(cmd, cwd=ROOT, env=env, timeout=timeout,
                           stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                           universal_newlines=True, errors="replace")
        return p.returncode, p.stdout
    except FileNotFoundError:
        return None, "not found: %s" % cmd[0]
    except subprocess.TimeoutExpired as e:
        return None, "timed out after %d s\n%s" % (timeout, e.stdout or "")


def vulkan_devices():
    exe = shutil.which("vulkaninfo") or shutil.which("vulkaninfoSDK")
    if not exe:
        return "vulkaninfo not found (optional)"
    code, out = run([exe, "--summary"], timeout=60)
    keep = [l.strip() for l in out.splitlines()
            if l.strip().startswith(("GPU", "deviceName", "deviceType",
                                     "driverName", "driverInfo",
                                     "apiVersion", "Vulkan Instance"))]
    return "\n".join(keep) or out[-2000:]


def probe_gpu(env):
    """Render one small image with ray_gpu and return the device line."""
    png = os.path.join(OUT, "probe.png")
    with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False) as f:
        f.write(PROBE % png)
        script = f.name
    try:
        code, out = run([sys.executable, "-m", "pymol", "-ckq", script],
                        env=env, timeout=300)
    finally:
        os.unlink(script)
    device = None
    for line in out.splitlines():
        if "Ray: GPU (" in line:
            device = line.split("Ray: GPU (", 1)[1].split("): ", 1)[0]
            break
    warnings = [l.strip() for l in out.splitlines() if "Ray-Warning" in l
                or "mvk-error" in l]
    return code, device, warnings, out


def ensure_harness():
    if os.path.exists(HARNESS):
        return True
    code, _ = run(["git", "fetch", "--depth", "1", "origin", HARNESS_BRANCH])
    if code == 0:
        code, _ = run(["git", "checkout", "FETCH_HEAD", "--",
                       "testing/raygpu_compare"])
    return code == 0 and os.path.exists(HARNESS)


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--device", help="GPU to use if you have more than one: "
                   "its number (0, 1, ...) or part of its name (amd, intel)")
    p.add_argument("--size", default="1280x720",
                   help="image size for the comparison (default %(default)s)")
    args = p.parse_args()

    os.makedirs(OUT, exist_ok=True)
    env = dict(os.environ)
    if args.device:
        env["PYMOL_RAY_GPU_DEVICE"] = args.device

    report = {"date": datetime.datetime.now().isoformat(timespec="seconds"),
              "os": platform.platform(), "python": sys.version.split()[0],
              "cpu": platform.processor() or platform.machine()}
    print("1/4 Looking for Vulkan GPUs ...")
    report["vulkan"] = vulkan_devices()

    print("2/4 Rendering a test image on the GPU ...")
    code, device, warnings, probe_log = probe_gpu(env)
    report["gpu_device"] = device
    report["probe_warnings"] = warnings
    with open(os.path.join(OUT, "probe.log"), "w") as f:
        f.write(probe_log)

    tests = harness = "skipped (the GPU path did not run)"
    if device:
        print("3/4 Running the GPU tests on %s ..." % device)
        code, out = run([sys.executable, "-m", "pymol", "-ckqy",
                         "testing/testing.py", "--run",
                         "testing/tests/api/ray_gpu.py"], env=env)
        with open(os.path.join(OUT, "tests.log"), "w") as f:
            f.write(out)
        tail = [l for l in out.splitlines()
                if l.startswith(("Ran ", "OK", "FAILED")) or " ... FAIL" in l
                or " ... ERROR" in l]
        tests = "\n".join(tail) or out[-1500:]

        print("4/4 Comparing CPU and GPU images (a few minutes) ...")
        if ensure_harness():
            hout = os.path.join(OUT, "compare")
            run([sys.executable, HARNESS, "reference", "--size", args.size,
                 "--out", hout], env=env)
            code, out = run([sys.executable, HARNESS, "compare",
                             "--candidate", "gpu", "--out", hout], env=env)
            lines = [l for l in out.splitlines()
                     if " pass " in l or " FAIL " in l or "within tolerance" in l
                     or "outside tolerance" in l or "error" in l.lower()]
            harness = "\n".join(lines) or out[-2000:]
        else:
            harness = "could not get the comparison harness (needs git)"
    report["tests"] = tests
    report["compare"] = harness

    md = """### GPU ray tracing test report

- Date: {date}
- OS: {os}
- Python: {python}
- CPU: {cpu}
- GPU used by PyMOL: **{dev}**

<details><summary>Vulkan devices</summary>

```
{vulkan}
```
</details>

Warnings:
```
{warn}
```

GPU tests:
```
{tests}
```

CPU vs GPU comparison:
```
{compare}
```
""".format(dev=device or "none, GPU path did not run",
           warn="\n".join(warnings) or "none", **report)
    path = os.path.join(OUT, "report.md")
    with open(path, "w") as f:
        f.write(md)
    with open(os.path.join(OUT, "report.json"), "w") as f:
        json.dump(report, f, indent=2)
    print()
    print(md)
    print("Saved to %s" % path)
    print("Please paste it into a new issue using the 'GPU test report' form.")
    return 0 if device else 1


if __name__ == "__main__":
    sys.exit(main())
