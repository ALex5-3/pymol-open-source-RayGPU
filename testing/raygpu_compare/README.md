# CPU versus GPU ray trace comparison

This harness compares `ray_gpu` against PyMOL's CPU ray tracer, image by
image, with timings. Regenerate old references before comparing: older
versions of the harness used the default renderer, which could be the GPU.
References and CPU self-checks now explicitly disable GPU rendering on
builds that support it. GPU candidates request it, but PyMOL can still
fall back to the CPU. Check the ray feedback to verify the device.

## Quick start

Build and install PyMOL from this repository first, then from the repository
root:

```
# list the scenes
python testing/raygpu_compare/raycompare.py list

# render CPU reference images and timings into testing/raygpu_compare/out/reference
python testing/raygpu_compare/raycompare.py reference

# self check: render on the CPU again and compare against the references
python testing/raygpu_compare/raycompare.py compare --candidate cpu

# compare the GPU path against the CPU references
python testing/raygpu_compare/raycompare.py compare --candidate gpu

# only the scenes the first GPU milestone has to support
python testing/raygpu_compare/raycompare.py compare --candidate gpu --milestone 1

# compare any two images
python testing/raygpu_compare/raycompare.py diff a.png b.png --diff-image d.png
```

Each `compare` run writes into `out/<candidate>/`: the rendered images, a
`.diff.png` per scene that differs at all, `results.json` and `report.md`
(a timing and accuracy table). `compare` exits with 0 when every scene is
within tolerance, 1 when any scene fails, and 2 on setup errors such as
missing references or a build without `ray_gpu`.

`out/` is ignored by git. Reference images depend on the machine and the
build, so render them on the machine you compare on.

## Scenes

Scenes live in `scenes.py`. Each one sets every rendering setting
explicitly (see `BASE_SETTINGS`) and is tagged with a milestone:

| Scene | Milestone | Exercises |
|---|---|---|
| cartoon | 1 | triangles, sausages, shadows, specular, depth cue |
| sticks | 1 | cylinders, spheres, shadows |
| spheres | 1 | many overlapping spheres |
| surface | 1 | large triangle mesh |
| ball_and_stick | 1 | cylinders, spheres, shadows off |
| perspective | 2 | perspective camera |
| transparent_surface | 2 | transparency (persist loop) |
| outline | 2 | ray_trace_mode 1 edge pass |
| multi_light | 2 | light_count 4 |

Milestone 2 scenes should fall back to the CPU until the GPU path supports
them, so they also check that the fallback is exact.

## Tolerance

A pixel is bad when any RGB channel differs by more than `--pixel-tol`
(default 8 of 255). A scene passes when at most `--max-bad-fraction` of the
pixels are bad (default 0.5%) and the mean absolute channel difference is at
most `--max-mean-diff` (default 1.0). PSNR and the maximum difference are
reported too.

The CPU tracer is itself not bit exact between runs or thread counts: a few
antialiased edge pixels change by up to about 15 levels. The defaults leave
room for that.

## Timings

Only the `cmd.ray()` call is timed, `--repeat` times per scene (default 3),
and the median is reported. That includes PyMOL's scene capture and
acceleration structure build, which the GPU path also has to do. Use
`--threads N` to pin `max_threads`.

## Pytest

```
pytest testing/raygpu_compare
```

Runs the metric unit tests and a CPU reproducibility check. The GPU tests
render each scene on the CPU and with `ray_gpu=1` in one process and compare
them. They are skipped until the build has a `ray_gpu` setting.
