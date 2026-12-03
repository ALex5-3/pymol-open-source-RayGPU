"""
Install GPU ray tracing into an existing Open-Source PyMOL.

Paste this line into the PyMOL command line:

/exec(__import__("urllib.request").request.urlopen("https://raw.githubusercontent.com/ALex5-3/pymol-open-source-RayGPU/master/raygpu_install.py").read())

It downloads the matching package from the latest release of
https://github.com/ALex5-3/pymol-open-source-RayGPU and installs it with pip
into the Python that runs this PyMOL, replacing its PyMOL. Restart PyMOL
afterwards. Works for Open-Source PyMOL installed with pip or conda, on
Python 3.11 to 3.14 (Windows x64, Linux x86_64, macOS Apple silicon). It
does not work for the commercial (Incentive) PyMOL.
"""

import json
import os
import platform
import subprocess
import sys
import urllib.request

REPO = "ALex5-3/pymol-open-source-RayGPU"


def _say(msg):
    print(" GPU install: " + msg)


def _python():
    # inside some PyMOL builds sys.executable is the PyMOL program itself
    exe = sys.executable
    if "python" not in os.path.basename(exe).lower():
        for cand in ("python.exe", os.path.join("bin", "python3")):
            p = os.path.join(sys.prefix, cand)
            if os.path.exists(p):
                return p
    return exe


def _check():
    try:
        from pymol import invocation
        if getattr(invocation.options, "incentive_product", False):
            return "this is the commercial PyMOL, which cannot be changed." \
                " Use the portable download from the README instead."
    except ImportError:
        pass
    if not (3, 11) <= sys.version_info[:2] <= (3, 14):
        return "this PyMOL runs Python %d.%d, packages exist for 3.11 to 3.14." \
            " Use the portable download from the README instead." % sys.version_info[:2]
    machine = platform.machine().lower()
    ok = {"win32": ("amd64", "x86_64"), "linux": ("x86_64", "amd64"),
          "darwin": ("arm64",)}.get(sys.platform, ())
    if machine not in ok:
        return "no package for %s %s." % (sys.platform, machine)
    return None


def _latest():
    url = "https://api.github.com/repos/%s/releases/latest" % REPO
    with urllib.request.urlopen(url) as r:
        rel = json.load(r)
    tag = {"win32": "win_amd64", "linux": "x86_64", "darwin": "macosx"}[sys.platform]
    wheels = [a["name"] for a in rel["assets"]
              if a["name"].endswith(".whl") and tag in a["name"]]
    if not wheels:
        return None, None
    version = wheels[0].split("-")[1]
    links = "https://github.com/%s/releases/expanded_assets/%s" % (REPO, rel["tag_name"])
    return version, links


def main():
    problem = _check()
    if problem:
        _say("not possible, " + problem)
        return
    version, links = _latest()
    if not version:
        _say("not possible yet, the latest release has no package for this"
             " system. Mac packages are coming soon, see the README.")
        return
    py = _python()
    pip = [py, "-m", "pip", "install", "--no-deps", "--force-reinstall",
           "pymol==" + version, "--find-links", links]
    _say("installing PyMOL %s with GPU ray tracing into %s" % (version, sys.prefix))

    if sys.platform == "win32":
        # Windows keeps the running PyMOL's files locked, so a separate
        # window waits until PyMOL is closed and then installs
        helper = (
            "import ctypes, subprocess, sys\n"
            "k = ctypes.windll.kernel32\n"
            "h = k.OpenProcess(0x100000, False, %d)\n"
            "print('Close PyMOL now. The GPU version is installed right after.')\n"
            "h and k.WaitForSingleObject(h, 0xFFFFFFFF)\n"
            "r = subprocess.call(%r)\n"
            "print('Done. Start PyMOL again.' if r == 0 else 'Install failed, see above.')\n"
            "input('Press Enter to close this window.')\n"
        ) % (os.getpid(), pip)
        subprocess.Popen([py, "-c", helper],
                         creationflags=subprocess.CREATE_NEW_CONSOLE)
        _say("a new window opened. Close PyMOL, wait for that window to say"
             " Done, then start PyMOL again.")
        return

    r = subprocess.call(pip)
    if r == 0:
        _say("done. Restart PyMOL. GPU ray tracing is on (set ray_gpu, 0 turns it off).")
        if sys.platform == "darwin":
            _say("on a Mac the GPU also needs MoltenVK, once: brew install molten-vk")
    else:
        _say("pip failed (exit code %d), see the messages above." % r)


main()
