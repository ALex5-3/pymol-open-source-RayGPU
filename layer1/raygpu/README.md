# GPU ray tracing (`ray_gpu`)

GPU rendering is on by default for `ray` and `png ray=1`. To use the CPU:

    set ray_gpu, 0

Use `set ray_gpu, 1` to enable GPU rendering again.

## How it fits into RayRender

`RayRender` (layer1/Ray.cpp) is unchanged up to the camera and light space
transforms (`RayExpandPrimitives`, `RayTransformFirst`, `RayTransformBasis`).
At that point, when `ray_gpu` is on, it calls `RayGPURender`
(layer1/RayGPU.cpp). If that returns true the voxel maps, `RayTraceThread`
and the edge oversampling pass are skipped, and with `ray_trace_mode` so is
the CPU outline pass. With `antialias` 2 to 4 the antialias downsample
(`RayAntiThread`) runs on the GPU as well, so only the final sized image is
read back.

`RayGPURender`:

1. checks that every primitive and setting is supported (list below) and
   otherwise returns false, so the CPU tracer runs as before;
2. packs camera space primitives (`Basis[1]`) and, with shadows, the light
   space primitives of every directional light (`Basis[2]` onwards) into GPU
   records;
3. builds one BVH per basis on the CPU (binned SAH, 4 primitives per leaf),
   so a scene with N lights has N + 1 trees. The bases are packed and their
   trees built at the same time, each on its share of the CPU cores (big
   trees split their ranges over a shared work queue), while the shading
   records are packed on the calling thread. The trees have the same shape
   as a one thread build, so the images do not change.
   `PYMOL_RAY_GPU_BVH_THREADS=<n>` sets the number of threads;
4. runs the kernel `raytrace.slang` through the Vulkan backend: pass 1 traces
   one sample per (supersampled) pixel and writes color and depth, pass 2
   re-traces pixels that `find_edge` flags (`ray_oversample_cutoff`) with the
   same four offsets as the CPU. The edge pass first lists the edge pixels
   of a band, then traces their samples one per GPU thread and averages
   them, so the GPU is not left mostly idle by the few pixels that are
   edges (`PYMOL_RAY_GPU_EDGE_LIST=0` uses the older pass that traces in
   place; both give the same image). With `ray_trace_mode` three more steps run
   the outline pass of `RayRender`: depth gradients, the depth fill used for
   fog (three times), and the edge test that draws outlines (mode 1), edges
   only (mode 2) or quantized colors with edges (mode 3).
   With `antialias` above 1 a last step (dims.z 5) folds the supersampled
   image down to the final size with the same weights and integer math as
   `RayAntiThread`, so its output is bit identical to the CPU fold of the
   same trace. `PYMOL_RAY_GPU_ANTI=0` leaves that fold to the CPU, for
   comparing the two.

Each kernel step runs as its own pipeline, built from the same SPIR-V with
specialization constants: the step number, and for the steps that trace
rays (pass 1 and the edge samples) the set of features the scene uses
(primitive types present, transparency, interior color, `ray_texture`,
lights and shadows, orthoscopic or perspective camera, chromadepth and
`ray_blend_colors`). The driver then compiles each pipeline without the code
it can never run, so a simple scene does not pay, in registers and spilling
to scratch memory, for labels, ellipsoids or transparency it does not have.
Pipelines are built on first use and kept for the session (and in the
pipeline cache file, see Startup). The background setup already builds the
image space steps and the tracing steps of a default scene (orthoscopic,
lights with shadows, spheres, sticks and cartoon). The images are the same
as with one generic kernel: `PYMOL_RAY_GPU_SPECIALIZE=0` uses that generic
kernel for every step, and `testing/raygpu_profile/specialize_check.py`
renders a set of feature scenes both ways and checks they are byte
identical. For that the backend marks every float add, multiply and dot
product of the SPIR-V `NoContraction` when it loads the kernel, so the
driver fuses none of them into FMAs (each smaller pipeline would otherwise
fuse, and round, in other places; the CPU tracer does not fuse either, and
the GPU images get closer to the CPU ones, for example outlines from 66 to
98 dB PSNR). On an RTX 4070 Ti and an Intel UHD 770 it made no measurable
difference in speed. `PYMOL_RAY_GPU_NO_FMA=0` lets the driver fuse again;
a few multiply-adds marked `precise` then still keep most, but not all,
pixels identical between pipelines.
`PYMOL_RAY_GPU_PIPELINE_STATS=1` prints the driver's statistics
(registers, scratch memory, instructions) of every pipeline it builds,
where the driver reports them. With `blather` the stats line
names the feature bits of the render and how many pipelines it had to build.

The tracing passes (pass 1 and the edge pass) run in bands of rows, one GPU
submission each, so no single call runs long enough for a driver watchdog to
reset the GPU (Windows TDR, about 2 s). The first band holds about 65k
pixels, and each next band is sized from the time the previous one took,
aiming at 0.1 s and growing at most 1.5x. Banded images are identical to a
single dispatch. `PYMOL_RAY_GPU_BAND_ROWS=<n>` forces a fixed band height,
and `feedback enable, ray, blather` prints the band count and the longest
submission.

GPU buffers are kept from one render to the next and reused while they fit
(and are not much bigger than needed), so a render does not allocate, and
the driver does not clear, hundreds of MB again. They are released when
they would hold more than 2 GB or a quarter of the GPU's memory, after a failed render, or always with
`PYMOL_RAY_GPU_KEEP_BUFFERS=0`.

The backend picks a discrete GPU first, then an integrated one. On a PC with
both (for example an NVIDIA card and the Intel graphics built into the CPU),
`PYMOL_RAY_GPU_DEVICE` chooses another one: either its number in the Vulkan
device list (`0`, `1`, ...) or part of its name, ignoring case (`intel`,
`nvidia`, `amd`). If nothing matches, the warning lists the devices and
the CPU tracer is used.

Shadow rays and orthoscopic primary rays run along -Z of their basis,
exactly like the CPU tracer, so the hit routines are direct ports of
`ZLineToSphere`, `ZLineToSphereCapped`, `ZLineClipPoint` and the triangle
test in `BasisHitOrthoscopic` / `BasisHitShadow`. Perspective primary rays
start on the front plane and point away from the eye at the origin, using
ports of `LineToSphere`, `LineToSphereCapped`, `LineClipPoint` and the
triangle test in `BasisHitPerspective`, with a general slab test for the BVH.
Shading is a port of the pass loop of `RayTraceThread`: each primary ray
continues through transparent surfaces (excluding the last two primitives
it hit, up to `ray_max_passes`), and the layers are blended byte by byte like
the CPU does. Shadows loop over all lights, and transparent primitives cast
partial shadows with `ray_transparency_shadows`.

## Startup

Setting up Vulkan (loading the driver, creating the instance and device, and
building the kernel pipeline) takes from a few hundred ms to seconds. When
`ray_gpu` is turned on, that setup starts on a background thread, so the
first `ray` usually finds the GPU ready, for example when `ray_gpu` is set in
`pymolrc` or before loading a structure. A `ray` that comes before the setup
has finished waits for it. `PYMOL_RAY_GPU_PREWARM=0` turns the background
setup off, and the first `ray` does it instead.

The kernel pipeline is also saved to a pipeline cache file, so drivers that
have no shader cache of their own do not compile the kernel again in the
next session. The file is per GPU and is replaced when the kernel changes:

* Windows: `%LOCALAPPDATA%\pymol\cache`
* macOS: `~/Library/Caches/pymol`
* Linux: `$XDG_CACHE_HOME/pymol` or `~/.cache/pymol`

`PYMOL_RAY_GPU_PIPELINE_CACHE=0` turns the cache off, and any other value is
used as the cache directory. `feedback enable, ray, blather` prints, once per
session, how long each setup step took, whether the cache was used, and how
long the first `ray` waited.

## Supported on the GPU

* orthoscopic and perspective camera (`field_of_view`)
* spheres, cylinders (flat, round and open caps), sausages, triangles, cones
  (flat or open caps; the quadratic is solved in coordinates relative to
  the ray, so no double precision is needed), ellipsoids (the ellipsoids
  representation and CGO ellipsoids with orthogonal axes no longer than 1)
* `light_count` 1 to 10 (PyMOL's default is 2), `ray_shadows` per light,
  `spec_count`, `ray_spec_local` (perspective)
* `ambient`, `direct`, `reflect`, `power`, `reflect_power`,
  `ray_legacy_lighting`, `ray_direct_shade`, `ray_scatter`, specular
  (`specular`, `shininess`, `spec_*`), `ray_improve_shadows`
* fog / depth cue (`ray_trace_fog`, `fog_start`, `ray_trace_fog_start`)
* `two_sided_lighting`, back face culling, `no_lighting` primitives
* transparent (alpha) and opaque solid backgrounds
* `antialias` 0 to 4 (supersampling plus edge oversampling)
* transparency of every supported primitive (`transparency`,
  `cartoon_transparency`, `stick_transparency`, `sphere_transparency`, per
  vertex transparency of triangles), `transparency_mode` 1 to 3,
  `ray_transparency_shadows`, `ray_transparency_specular`,
  `ray_transparency_spec_cut`, `ray_transparency_contrast`,
  `ray_transparency_oblique`, `ray_trace_trans_cutoff`,
  `ray_trace_persist_cutoff`, `ray_max_passes`
* `ray_trace_mode` 1 to 3 outlines (`ray_trace_color`, `ray_trace_gain`,
  `ray_trace_slope_factor`, `ray_trace_depth_factor`,
  `ray_trace_disco_factor`), with fog
* labels: each glyph is a camera facing quad (two triangles) textured with
  its pixmap. The glyph pixmaps of a render are uploaded once into one
  buffer and sampled like `CharacterInterpolate` (bilinear, same edge
  handling), on primary rays and, with `label_shadow_mode` 2, on shadow
  rays. Labels are not fogged, receive shadows only with
  `label_shadow_mode` 1, and use `ray_label_specular`, like the CPU
* interior color of clipped objects (`ray_interior_color`, global or per
  object, including `atomic`; `ray_interior_mode`, `ray_interior_reflect`,
  `ray_interior_shadows`, `ray_interior_texture`)
* `ray_texture` 1 to 5 and `ray_texture_settings`. Modes 3 to 5 read
  `CRay::Random`, a noise table every render refills with `rand()`, so even
  two CPU renders differ unless the C library is seeded the same way first
  (the tests call `srand(1)`). Mode 1 is random noise on both tracers.
* `chromadepth` 1 and 2, `ray_blend_colors`

Known differences: where clipped spheres or sticks overlap the front plane
point, the CPU colors the interior after whichever primitive its voxel walk
meets first, the GPU after the lowest primitive index. This only shows with
`ray_interior_color atomic` or different per object interior colors.

## Falls back to the CPU

ellipsoids with skewed, zero length or longer than 1 axes (only possible
through CGO), color ramps, gradient or image backgrounds, `ray_volume`,
`ray_shadow_decay_factor`, `ray_clip_shadows`, big endian hosts.

With `feedback enable, ray, details` PyMOL prints why a render went to the CPU,
and with `blather` it prints GPU timings, including three "GPU profile
ms" lines per render with the time of every stage (scene setup, packing,
tree building, buffer allocation, upload, trace, edge pass, read back).
`testing/raygpu_profile/` has scripts that collect them for a few small
and large (GroEL) scenes and check that the faster paths give identical
images.

## Building

Windows with conda-forge (tested with an RTX 4070 Ti): install Visual Studio
2022 Build Tools (C++ workload) and, in the conda environment, `vulkan-headers`,
`glslang` and/or `shader-slang`, `cmake`, `ninja`, `glew`, `freetype`,
`libpng`, `glm`, `numpy`. The NVIDIA, AMD or Intel driver provides the Vulkan
runtime; the Vulkan SDK is not needed. conda-forge has no Windows headers for
libxml2 or mmtf-cpp, so build from a Developer prompt with:

    pip install --no-build-isolation --config-settings ray-gpu=yes --config-settings libxml=False --config-settings use-msgpackc=no .

`setup.py --ray-gpu=auto` (the default) enables the GPU path when it finds the
Vulkan headers (`vulkan/vulkan.h`, from the Vulkan SDK or a `vulkan-headers` /
`libvulkan-dev` package) and a shader compiler:

* `slangc` (preferred): compiles `raytrace.slang` to SPIR-V and also emits
  Metal source (`raytrace.metal` in the generated directory) for a future
  native Metal host;
* `glslangValidator` (fallback): the kernel only uses the subset of Slang that
  is also valid HLSL, so glslang can compile it to SPIR-V.

The SPIR-V is embedded in the extension. The Vulkan loader is opened at run
time, so there is no link dependency and PyMOL still starts without Vulkan.
`--ray-gpu=yes` makes missing dependencies a build error, `--ray-gpu=no`
leaves the GPU path out.

macOS: the same Vulkan backend runs on MoltenVK (portability enumeration is
enabled when the loader offers it). A native Metal host is a later step.

## Known limits of this version

* Large renders run as one dispatch per pass. On Windows a very long dispatch
  can hit the driver timeout (TDR); tiling is a next step.
* The BVH is rebuilt on the CPU for every render (in parallel, see above).
* Images match the CPU within a few pixels per image on silhouettes and
  shadow terminators (float rounding at the exact boundary).
