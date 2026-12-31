"""
Pytest entry point for the ray trace comparison harness.

    pytest testing/raygpu_compare

The image metric tests always run. The rendering tests need an installed
PyMOL build. The GPU tests render each scene on the CPU and with
ray_gpu=1 in the same process and compare them, and are skipped until the
build has a ray_gpu setting.
"""

import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import raycompare as rc  # noqa: E402
import scenes as scene_defs  # noqa: E402

SIZE = (320, 240)


# ----------------------------------------------------------------------
# Metric tests (no PyMOL needed)
# ----------------------------------------------------------------------


def _img(seed=0, shape=(60, 80, 3)):
    return np.random.default_rng(seed).integers(0, 256, shape, dtype=np.uint8)


def test_identical_images_pass():
    a = _img()
    m = rc.compare_arrays(a, a.copy())
    assert m["passed"]
    assert m["max_diff"] == 0
    assert m["psnr_db"] == float("inf")


def test_small_noise_within_tolerance_passes():
    a = _img()
    noise = np.random.default_rng(1).integers(-1, 2, a.shape)
    b = np.clip(a.astype(int) + noise, 0, 255).astype(np.uint8)
    m = rc.compare_arrays(a, b)
    assert m["passed"], m["reason"]
    assert m["bad_pixels"] == 0


def test_few_outliers_pass_many_fail():
    a = np.full((100, 100, 3), 128, np.uint8)
    b = a.copy()
    b[0, :20] = 255  # 20 of 10000 pixels = 0.2%
    assert rc.compare_arrays(a, b)["passed"]
    b[1:10, :] = 0  # +900 pixels
    m = rc.compare_arrays(a, b)
    assert not m["passed"]
    assert "bad pixels" in m["reason"]


def test_size_mismatch_fails():
    m = rc.compare_arrays(_img(shape=(10, 10, 3)), _img(shape=(10, 12, 3)))
    assert not m["passed"]
    assert "size mismatch" in m["reason"]


def test_diff_image_written(tmp_path):
    a = np.full((20, 20, 3), 200, np.uint8)
    b = a.copy()
    b[5:10, 5:10] = 0
    m = rc.compare_arrays(a, b)
    out = tmp_path / "d.png"
    rc.write_diff_image(a, m["_per_pixel"], m["pixel_tol"], str(out))
    assert out.exists()


# ----------------------------------------------------------------------
# Rendering tests (need PyMOL)
# ----------------------------------------------------------------------


@pytest.fixture(scope="module")
def cmd():
    pytest.importorskip("pymol")
    return rc.get_cmd()


def _render(record, path, settings=()):
    rc.render_scene(record, SIZE[0], SIZE[1], 1, str(path), settings)
    return rc.load_rgb(str(path))


def test_reference_forces_cpu(cmd, tmp_path):
    if not rc.has_setting(cmd, "ray_gpu"):
        pytest.skip("no ray_gpu setting in this build")
    record = scene_defs.SCENES["ball_and_stick"]
    _render(record, tmp_path / "reference.png")
    assert cmd.get_setting_int("ray_gpu") == 0


def test_cpu_is_reproducible(cmd, tmp_path):
    record = scene_defs.SCENES["ball_and_stick"]
    a = _render(record, tmp_path / "a.png")
    b = _render(record, tmp_path / "b.png")
    m = rc.compare_arrays(a, b)
    assert m["passed"], m["reason"]


@pytest.mark.parametrize("name", sorted(scene_defs.SCENES))
def test_gpu_matches_cpu(cmd, tmp_path, name):
    if not rc.has_setting(cmd, "ray_gpu"):
        pytest.skip("no ray_gpu setting in this build")
    record = scene_defs.SCENES[name]
    ref = _render(record, tmp_path / "cpu.png")
    cand = _render(record, tmp_path / "gpu.png", [("ray_gpu", "1")])
    assert cmd.get_setting_int("ray_gpu") == 1
    m = rc.compare_arrays(ref, cand)
    if not m["passed"]:
        rc.write_diff_image(ref, m["_per_pixel"], m["pixel_tol"],
                            str(tmp_path / "diff.png"))
    assert m["passed"], "%s: %s (images in %s)" % (name, m["reason"], tmp_path)
