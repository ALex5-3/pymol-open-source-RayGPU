# GPU ray tracing (`ray_gpu`)

GPU path for `ray`/`png ray=1` (milestones 1 and 2). Off by default:

    set ray_gpu, 1

## How it fits into RayRender

`RayRender` (layer1/Ray.cpp) is unchanged up to the camera and light space
transforms (`RayExpandPrimitives`, `RayTransformFirst`, `RayTransformBasis`).
At that point, when `ray_gpu` is on, it calls `RayGPURender`
(layer1/RayGPU.cpp). If that returns true the voxel maps, `RayTraceThread`
and the edge oversampling pass are skipped. The antialias downsample
(`RayAntiThread`) still runs on the CPU, on the supersampled GPU image.

`RayGPURender`:

1. checks that every primitive and setting is supported (list below) and
   otherwise returns false, so the CPU tracer runs as before;
2. packs camera space primitives (`Basis[1]`) and, with shadows, the light
   space primitives of every directional light (`Basis[2]` onwards) into GPU
   records;
3. builds one BVH per basis on the CPU (binned SAH, 4 primitives per leaf),
   so a scene with N lights has N + 1 trees;
4. runs the kernel `raytrace.slang` through the Vulkan backend: pass 1 traces
   one sample per (supersampled) pixel and writes color and depth, pass 2
   re-traces pixels that `find_edge` flags (`ray_oversample_cutoff`) with the
   same four offsets as the CPU.

Shadow rays and orthoscopic primary rays run along -Z of their basis,
exactly like the CPU tracer, so the hit routines are direct ports of
`ZLineToSphere`, `ZLineToSphereCapped`, `ZLineClipPoint` and the triangle
test in `BasisHitOrthoscopic` / `BasisHitShadow`. Perspective primary rays
start on the front plane and point away from the eye at the origin, using
ports of `LineToSphere`, `LineToSphereCapped`, `LineClipPoint` and the
triangle test in `BasisHitPerspective`, with a general slab test for the BVH.
Shading is a port of the opaque, single pass branch of `RayTraceThread`,
looping over all lights for shadows and specular.

## Supported on the GPU

* orthoscopic and perspective camera (`field_of_view`)
* spheres, cylinders (flat, round and open caps), sausages, triangles
* `light_count` 1 to 10 (PyMOL's default is 2), `ray_shadows` per light,
  `spec_count`, `ray_spec_local` (perspective)
* `ambient`, `direct`, `reflect`, `power`, `reflect_power`,
  `ray_legacy_lighting`, `ray_direct_shade`, `ray_scatter`, specular
  (`specular`, `shininess`, `spec_*`), `ray_improve_shadows`
* fog / depth cue (`ray_trace_fog`, `fog_start`, `ray_trace_fog_start`)
* `two_sided_lighting`, back face culling, `no_lighting` primitives
* transparent (alpha) and opaque solid backgrounds
* `antialias` 0 to 4 (supersampling plus edge oversampling)

## Falls back to the CPU

`ray_trace_mode` outlines, any transparency, labels, ellipsoids, cones, `ray_texture`, color ramps,
`ray_interior_color`, gradient or image backgrounds, chromadepth,
`ray_blend_colors`, `ray_volume`, `ray_shadow_decay_factor`,
`ray_clip_shadows`, big endian hosts.

With `feedback enable, ray, details` PyMOL prints why a render went to the CPU,
and with `blather` it prints GPU timings.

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
* The BVH is rebuilt on the CPU for every render.
* Images match the CPU within a few pixels per image on silhouettes and
  shadow terminators (float rounding at the exact boundary).
