// PyMOL GPU ray tracer, first milestone kernel.
//
// Written in Slang. The code deliberately stays inside the subset that Slang
// and HLSL share, so the same file can be compiled by:
//   slangc raytrace.slang -entry main -stage compute -target spirv  (Vulkan)
//   slangc raytrace.slang -entry main -stage compute -target metal  (Metal)
//   glslangValidator -V -D -e main -S comp raytrace.slang           (fallback)
//
// The kernel is a port of the orthoscopic path of RayTraceThread
// (layer1/Ray.cpp) and BasisHitOrthoscopic / BasisHitShadow
// (layer1/Basis.cpp). The voxel map is replaced by a BVH, and everything
// else tries to reproduce the CPU arithmetic so that images match.
//
// Primary rays live in camera space (CPU Basis[1]). Orthoscopic primary rays
// run along -Z, perspective primary rays start on the front clipping plane and
// point away from the eye at the origin (BasisHitPerspective). Shadow rays run
// along -Z of each light's own basis (CPU Basis[2..]), as on the CPU, and every
// light has its own BVH, so the hit routines keep the cheap "Z line" form.

// ---------------------------------------------------------------------------
// Data layout (must match layer1/RayGPU.h)

#define PRIM_SPHERE   1
#define PRIM_CYLINDER 2
#define PRIM_TRIANGLE 3
#define PRIM_SAUSAGE  4
#define PRIM_CHARACTER 5  // label glyph: a triangle textured by its pixmap
#define PRIM_ELLIPSOID 6
#define PRIM_CONE     7

#define CAP_NONE  0
#define CAP_FLAT  1
#define CAP_ROUND 2

#define FLT_BIG 3.402823466e+38
#define kR_SMALL4 0.0001

struct GPrim {
  // sphere:    a = center, radius
  // cylinder:  a = start point, radius
  // triangle:  a = vertex 0, unused
  float4 a;
  // cylinder:  b = unit axis, length
  // triangle:  b = edge 1 (v1 - v0), 1/det
  float4 b;
  // cylinder:  c = (perp0, perp1, cap1, cap2)
  // cone:      a = start point, radius there; b = unit axis, length;
  //            c = (radius at the end, unused, cap1, cap2)
  // ellipsoid: a = center, bounding radius; b = unit axis 1, its length;
  //            c = unit axis 2, its length; axis 3 = cross(axis 1, axis 2)
  //            with its length in asfloat(d.z)
  // triangle:  c = edge 2 (v2 - v0), valid (det not ~0)
  // character: same as a triangle
  float4 c;
  // x = type, y = shading id (CPU primitive index), z = cull flag
  // (triangles) or axis 3 length (ellipsoids),
  // w = asuint(primitive transparency)
  uint4 d;
};

struct GNode {
  // xyz = AABB min, w = asfloat(left child index, or first prim for a leaf)
  float4 bmin;
  // xyz = AABB max, w = asfloat(prim count, 0 for inner nodes)
  float4 bmax;
};

struct GShade {
  float4 c1;      // rgb, w = no_lighting
  float4 c2;      // rgb (cylinder end 2, triangle vertex 1)
  float4 c3;      // rgb (triangle vertex 2)
  float4 nf;      // triangle face normal
  float4 n0;      // triangle vertex normals, w = vertex transparency
  float4 n1;
  float4 n2;
  float4 v1;      // triangle vertices 1 and 2 (vertex 0 is in GPrim.a)
  float4 v2;
  // character: c1..c3 = glyph texel coordinates of the corners, n0..n2 =
  // vertex normals, nf.w = first word of the glyph in 'glyphs',
  // v1.w = glyph width, v2.w = glyph height (float values, exact below 2^24)
  float4 ic;      // interior color, w = ray_texture mode (CPrimitive wobble)
};

// One directional light (CPU Basis[2 + i]).
struct GLight {
  float4 light;     // LightNormal (direction of the light rays)
  float4 spec;      // SpecNormal
  float4 m0;        // camera to light space matrix rows
  float4 m1;
  float4 m2;
  uint4  off;       // first node, first prim of this light's BVH, has BVH, unused
};

struct Params {
  int4   dims;      // width, height, mode (0 trace, 1 edge pass), n_basis
  int4   box;       // x_start, x_stop, y_start, y_stop
  int4   flags;     // shadows, two_sided, orig_opaque_back, fog_flag
  int4   flags2;    // fog_range_flag, has ellipsoids, can_hit (max_pass > 0), edge cutoff
  int4   flags3;    // perspective, spec_local, n_lights, spec_count
  uint4  words;     // background, fore_mask, label_shadow_mode, unused
  float4 view;      // vol0, vol2, invWdthRange, invHgtRange
  float4 clip;      // front, back, border_offset, invFrontMinusBack
  float4 fudge;     // fudge0, fudge1, shadow_fudge, project_triangle
  float4 shade0;    // ambient, direct, lreflect, direct_shade
  float4 shade1;    // power, reflect_power, legacy, ray_scatter
  float4 shade2;    // spec_reflect, spec_power, spec_direct, spec_direct_power
  float4 fog;       // fog, fog_start, inv1minusFogStart, ray_label_specular
  float4 bkrd;      // background rgb in 0..1 (gamma adjusted), unused
  float4 edge;      // edge_width, edge_height, persist_cutoff,
                    // outline disco_f before the gain (the CPU scales the
                    // three lower disco thresholds from that one)
  int4   flags4;    // max_pass, trans_shadows, combine layers, trans_cont_flag
  float4 trans0;    // trans_cont, inv_trans_cont, trans_spec, trans_spec_cut
  float4 trans1;    // trans_spec_scale, trans_oblique, oblique_power, trans_cutoff
  float4 post0;     // outline pass: slope_f, depth_f, disco_f, fog (clamped to 1)
  int4   post1;     // outline pass: ray_trace_mode, trace_word, fog_flag, unused
  int4   inter0;    // check_interior, ray_interior_mode, ray_interior_shadows,
                    // ray_interior_texture (-1 = the primitive's own)
  int4   inter1;    // interior color source (0 fixed, 1 atomic, 2 primitive),
                    // chromadepth, ray_blend_colors, unused
  float4 inter_color;
  float4 inter_normal;
  float4 wobble;    // ray_texture_settings
  float4 blend;     // ray_blend_red, green, blue, unused
  float4 mv[3];     // ModelView rows (m0 m1 m2 m12), (m4 m5 m6 m13), (m8 m9 m10 m14)
  float4 rnd[64];   // CRay::Random (256 values), the ray_texture noise table
};

[[vk::binding(0, 0)]] cbuffer ParamsBlock { Params P; };
[[vk::binding(1, 0)]] StructuredBuffer<GPrim>  camPrims;
[[vk::binding(2, 0)]] StructuredBuffer<GNode>  camNodes;
[[vk::binding(3, 0)]] StructuredBuffer<GPrim>  lightPrims;
[[vk::binding(4, 0)]] StructuredBuffer<GNode>  lightNodes;
[[vk::binding(5, 0)]] StructuredBuffer<GShade> shades;
[[vk::binding(6, 0)]] RWStructuredBuffer<uint>  image;
[[vk::binding(7, 0)]] RWStructuredBuffer<float> depthBuf;
[[vk::binding(8, 0)]] StructuredBuffer<uint>    edging;
[[vk::binding(9, 0)]] StructuredBuffer<GLight>  lights;
[[vk::binding(10, 0)]] RWStructuredBuffer<float> deltaBuf;   // outline pass

// Pixel offset of the current dispatch. The host splits long passes into
// bands of rows, one submission each, so no single GPU call runs long enough
// to trip a driver watchdog (Windows TDR).
struct TileOffset {
  int4 origin;      // x0, y0, antialias step: mag, unused
};
[[vk::push_constant]] ConstantBuffer<TileOffset> tile;
[[vk::binding(11, 0)]] RWStructuredBuffer<float> depthTmp;   // outline pass
// Label glyph pixmaps, one RGBA texel per word (r in the low byte).
[[vk::binding(12, 0)]] StructuredBuffer<uint> glyphs;
[[vk::binding(13, 0)]] RWStructuredBuffer<uint>  antiImage;  // antialias output
// Edge pass work list (steps 6 to 8): [0] = number of edge pixels found,
// [1..3] and [4..6] = indirect dispatch sizes of the sample and merge steps,
// [8 + i] = pixel index of entry i.
[[vk::binding(14, 0)]] RWStructuredBuffer<uint>  edgeList;
// The four oversampling words of edge list entry i at [4 i .. 4 i + 3].
[[vk::binding(15, 0)]] RWStructuredBuffer<uint>  edgeSamples;

// ---------------------------------------------------------------------------
// Specialization constants. The host builds one pipeline per kernel step,
// and the tracing steps also per set of features the scene uses, so the
// driver compiles each pipeline without the code it can never run. That
// keeps register use (and spilling to scratch memory, slow on Intel GPUs)
// down for simple scenes. With the defaults (step -1, all features) the
// kernel is the generic one: the step comes from P.dims.z and every
// feature is tested at run time, which gives the same images.

// kernel step (P.dims.z values), -1 = read P.dims.z
[[vk::constant_id(0)]] const int SC_STEP = -1;
// FEAT_* bits of the features the tracing steps may meet
[[vk::constant_id(1)]] const uint SC_FEATURES = 0x0000FFFFu;

// bits 1 to 7: primitive types present (1 << PRIM_*)
#define FEAT_TRANS     0x100u   // transparent primitives or vertices
#define FEAT_INTERIOR  0x200u   // interior color (P.inter0.x)
#define FEAT_TEXTURE   0x400u   // ray_texture on a primitive or the interior
#define FEAT_LIGHTS    0x800u   // directional lights (n_basis > 2)
#define FEAT_SHADOWS   0x1000u  // shadow rays (P.flags.x)
#define FEAT_ORTHO     0x2000u  // orthoscopic camera
#define FEAT_PERSP     0x4000u  // perspective camera
#define FEAT_COLOR_FX  0x8000u  // chromadepth or ray_blend_colors
// not a scene feature: keep the BVH traversal stacks in workgroup (shared)
// memory instead of per thread arrays, which some GPUs (Intel) put in
// slow scratch memory. Chosen per GPU by the host.
#define FEAT_SHARED_STACK 0x10000u

bool feat(uint f) { return (SC_FEATURES & f) != 0u; }

// type == t, for a type this pipeline may meet (constant false otherwise)
bool is_type(uint type, uint t) { return feat(1u << t) && (type == t); }

int kernel_step() { return (SC_STEP >= 0) ? SC_STEP : P.dims.z; }

// BVH traversal stack. The tree builder limits depth to 48, so a stack
// never holds more than 49 entries. In shared memory every thread of the
// 8x8 group owns one column (entry k of lane l at k * 64 + l). The three
// traversals never run at the same time, so they share it.
#define STACK_DEPTH 50
groupshared uint g_stack[STACK_DEPTH * 64];
static uint g_lane;
#define PUSH(v) { if (feat(FEAT_SHARED_STACK)) g_stack[uint(sp) * 64u + g_lane] = (v); \
                  else stack[sp] = (v); sp++; }
#define POP_TO(var) { sp--; if (feat(FEAT_SHARED_STACK)) var = g_stack[uint(sp) * 64u + g_lane]; \
                       else var = stack[sp]; }

// ---------------------------------------------------------------------------
// Small helpers that copy PyMOL's semantics

float sqrt1(float x) { return (x > 0.0) ? sqrt(x) : 0.0; }

float3 normalize_safe(float3 v)
{
  float l = sqrt(dot(v, v));
  if (l > 1e-8)
    return v * (1.0 / l);
  return float3(0.0, 0.0, 0.0);
}

// ZLineClipPoint: does a ray from base along -Z pass within cutoff of point?
// Returns the squared radial distance, or FLT_BIG; alongSq is the squared
// axial distance.
float zline_clip_point(float3 base, float3 p, out float alongSq, float cutoff)
{
  alongSq = 0.0;
  float hyp0 = p.x - base.x;
  if (abs(hyp0) > cutoff)
    return FLT_BIG;
  float hyp1 = p.y - base.y;
  if (abs(hyp1) > cutoff)
    return FLT_BIG;
  float hyp2 = p.z - base.z;
  if (hyp2 < 0.0) {
    alongSq = hyp2 * hyp2;
    return hyp0 * hyp0 + hyp1 * hyp1;
  }
  return FLT_BIG;
}

// ZLineToSphere (sausage): find the sphere along the segment that the ray hits.
bool zline_to_sphere(float3 base, float3 p, float3 dir, float radius,
                     float maxial, float2 perp, out float3 sphere,
                     out float asum)
{
  sphere = p;
  asum = 0.0;
  float intra0 = p.x - base.x;
  float intra1 = p.y - base.y;
  float perpDist = intra0 * perp.x + intra1 * perp.y;
  if (abs(perpDist) > radius)
    return false;

  float dangle = -dir.z;
  float ab_dangle = abs(dangle);
  if (ab_dangle > (1.0 - kR_SMALL4)) {
    if (dangle > 0.0) {
      sphere = p;
      asum = 0.0;
    } else {
      sphere = dir * maxial + p;
      asum = maxial;
    }
    return true;
  }

  float tan_acos_dangle;
  if (ab_dangle > kR_SMALL4)
    tan_acos_dangle = sqrt1(1.0 - dangle * dangle) / dangle;
  else
    tan_acos_dangle = FLT_BIG;

  float intra_p2 = p.z - base.z;
  float d = intra0 * perp.x + intra1 * perp.y;
  float intra_p0 = intra0 - perp.x * d;
  float intra_p1 = intra1 - perp.y * d;

  d = intra_p0 * dir.x + intra_p1 * dir.y + intra_p2 * dir.z;
  float vr0 = intra_p0 - dir.x * d;
  float vr1 = intra_p1 - dir.y * d;
  float vr2 = intra_p2 - dir.z * d;
  float radialsq = vr0 * vr0 + vr1 * vr1 + vr2 * vr2;

  float axial_perp;
  if (ab_dangle < kR_SMALL4)
    axial_perp = 0.0;
  else
    axial_perp = sqrt1(radialsq) / tan_acos_dangle;

  float axial = sqrt1((intra_p0 * intra_p0 + intra_p1 * intra_p1 +
                       intra_p2 * intra_p2) - radialsq);

  if ((intra_p0 * dir.x + intra_p1 * dir.y + intra_p2 * dir.z) >= 0.0)
    axial = axial_perp - axial;
  else
    axial = axial_perp + axial;

  float radial = sqrt1(radius * radius - perpDist * perpDist);

  float axial_sum;
  if (ab_dangle > kR_SMALL4)
    axial_sum = axial - radial / tan_acos_dangle;
  else
    axial_sum = axial;

  if (axial_sum < 0.0)
    axial_sum = 0.0;
  else if (axial_sum > maxial)
    axial_sum = maxial;

  sphere = dir * axial_sum + p;
  asum = axial_sum;
  return true;
}

// ZLineToSphereCapped (cylinder with flat, round or no caps).
bool zline_to_sphere_capped(float3 base, float3 p, float3 dir, float radius,
                            float maxial, float2 perp, int cap1, int cap2,
                            out float3 sphere, out float asum)
{
  sphere = p;
  asum = 0.0;
  float3 intra = p - base;
  float perpDist = intra.x * perp.x + intra.y * perp.y;
  if (abs(perpDist) > radius)
    return false;

  float3 perpAxis = float3(perp.x, perp.y, 0.0);

  float dangle = -dir.z;
  float ab_dangle = abs(dangle);
  if (ab_dangle > (1.0 - kR_SMALL4)) {
    // axis parallel to the ray. The CPU code consults cap1 for both ends.
    float2 vr = float2(p.x - base.x, p.y - base.y);
    if (sqrt(dot(vr, vr)) > radius)
      return false;
    if (dangle > 0.0) {
      if (cap1 == CAP_FLAT)
        sphere = float3(base.x, base.y, p.z - radius);
      else
        sphere = p;
      asum = 0.0;
    } else {
      if (cap1 == CAP_FLAT)
        sphere = float3(base.x, base.y, dir.z * maxial + p.z - radius);
      else
        sphere = dir * maxial + p;
      asum = maxial;
    }
    return true;
  }

  float tan_acos_dangle = sqrt1(1.0 - dangle * dangle) / dangle;

  float3 intra_p = intra - perpAxis * dot(intra, perpAxis);
  float3 vradial = intra_p - dir * dot(intra_p, dir);
  float radialsq = dot(vradial, vradial);

  float axial_perp;
  if (ab_dangle < kR_SMALL4)
    axial_perp = 0.0;
  else
    axial_perp = sqrt1(radialsq) / tan_acos_dangle;

  float axial = sqrt1(dot(intra_p, intra_p) - radialsq);

  if (dot(intra_p, dir) >= 0.0)
    axial = axial_perp - axial;
  else
    axial = axial_perp + axial;

  float radial = sqrt1(radius * radius - perpDist * perpDist);

  float axial_sum;
  if (ab_dangle > kR_SMALL4)
    axial_sum = axial - radial / tan_acos_dangle;
  else
    axial_sum = axial;

  if (axial_sum < 0.0) {
    if (cap1 == CAP_FLAT) {
      float3 diff = p - base;
      float3 proj = dir * dot(diff, dir);
      float len_proj = sqrt(dot(proj, proj));
      float dg = -proj.z / len_proj;
      if (abs(dg) < kR_SMALL4)
        return false;
      sphere = float3(base.x, base.y, base.z - len_proj / dg);
      float3 dd = sphere - p;
      if (sqrt(dot(dd, dd)) > radius)
        return false;
      sphere += dir * radius;
      asum = 0.0;
    } else if (cap1 == CAP_ROUND) {
      sphere = p;
      asum = 0.0;
    } else {
      return false;
    }
  } else if (axial_sum > maxial) {
    if (cap2 == CAP_FLAT) {
      float3 fpoint = dir * maxial + p;
      float3 diff = fpoint - base;
      float3 proj = dir * dot(diff, dir);
      float len_proj = sqrt(dot(proj, proj));
      float dg = -proj.z / len_proj;
      if (abs(dg) < kR_SMALL4)
        return false;
      sphere = float3(base.x, base.y, base.z - len_proj / dg);
      float3 dd = sphere - fpoint;
      if (sqrt(dot(dd, dd)) > radius)
        return false;
      sphere -= dir * radius;
      asum = maxial;
    } else if (cap2 == CAP_ROUND) {
      sphere = dir * maxial + p;
      asum = maxial;
    } else {
      return false;
    }
  } else {
    sphere = dir * axial_sum + p;
    asum = axial_sum;
  }
  return true;
}

// ---------------------------------------------------------------------------
// Primitive intersection along -Z. Returns true with dist (and the extra
// shading inputs) when the ray hits. No range checks here.

// Flat cap of a cone (in ConeLineToSphereCapped): where the ray meets the
// cap disc at 'p' (radius 'r'), and the stand-in sphere center one radius
// into the cone ('inward' is +dir for the start cap, -dir for the end cap).
bool cone_flat_cap(float3 base, float3 ray, float3 p, float3 dir, float r,
                   float3 inward, out float3 sphere)
{
  sphere = float3(0.0, 0.0, 0.0);
  float3 diff = p - base;
  float3 proj = dir * dot(diff, dir);
  float len_proj = length(proj);
  float dangle = dot(proj, ray) / len_proj;
  if (abs(dangle) < 0.0001)    // kR_SMALL5 in Basis.cpp
    return false;
  len_proj /= dangle;
  sphere = base + ray * len_proj;
  if (length(sphere - p) > r)
    return false;
  sphere += inward * r;
  return true;
}

// ConeLineToSphereCapped: the cone from 'p0' (radius) along unit 'dir'
// to maxial (small_radius) becomes a virtual sphere at the hit, so the
// usual sphere hit and normal code applies. The CPU solves the quadratic in
// doubles with absolute coordinates; here the same quadratic is written in
// coordinates relative to near_p, which keeps float precision without
// needing double support (MoltenVK has none).
bool cone_line_to_sphere_capped(float3 base, float3 ray, float3 p0, float3 dir,
                                float radius, float small_radius, float maxial,
                                int cap1, int cap2, out float3 sphere,
                                out float asum, out float sph_rad,
                                out float sph_rad_sq)
{
  sphere = float3(0.0, 0.0, 0.0);
  asum = 0.0;
  sph_rad = 0.0;
  sph_rad_sq = 0.0;

  {
    float3 intra = p0 - base;
    float3 perp_axis = normalize_safe(cross(ray, dir));
    float perp_dist = abs(dot(intra, perp_axis));
    if (perp_dist > radius)
      return false;
  }

  float dangle = dot(ray, dir);
  float ab_dangle = abs(dangle);

  float spread = (radius - small_radius) / maxial;
  float orig_axial_len = radius / spread;
  float3 orig = p0 + dir * orig_axial_len;
  float3 base2orig = orig - base;
  float3 radial = base2orig - dir * dot(base2orig, dir);
  float radial_len_sq = dot(radial, radial);
  float b2o_len_sq = dot(base2orig, base2orig);
  float b2o_axial_len = sqrt1(b2o_len_sq - radial_len_sq);
  float b2o_radial_len = sqrt1(radial_len_sq);
  float b2o_spread = b2o_radial_len / b2o_axial_len;
  bool base_inside_cone = (b2o_spread < spread);
  float b2o_len = sqrt(b2o_len_sq);
  float3 b2o_normal = (b2o_len > 0.0001) ? base2orig / b2o_len : float3(0.0, 0.0, 0.0);

  float axial_sum;
  if (ab_dangle > kR_SMALL4) {
    float ray_extend = b2o_axial_len / dangle;
    if (dot(b2o_normal, dir) < 0.0)
      ray_extend = -ray_extend;
    float3 near_p = base + ray * ray_extend;

    float3 w = orig - near_p;
    float dA = dangle;
    float dA2 = dA * dA;
    float dw = dot(dir, w);
    float rw = dot(ray, w);
    float partC = dot(ray, ray) - 2.0 * dA * dA + dA2 * (dot(dir, dir) - spread * spread);
    float g = dA * dw - rw;
    float partB = dA2 * (4.0 * g * g - 4.0 * dot(w, w) * partC);
    if (partB < 0.0)
      return false;            // no real solutions
    float partBroot = sqrt(partB);
    float partA = -dA2 * dw + dA * rw;
    float shift1 = (partA + partBroot * 0.5) / partC;
    float shift2 = (partA - partBroot * 0.5) / partC;

    float axial_sum1 = orig_axial_len + shift1;
    float axial_sum2 = orig_axial_len + shift2;

    if (dangle > 0.0) {
      // cone is narrowing in parallel with the ray
      axial_sum = (shift1 < shift2) ? axial_sum1 : axial_sum2;
      if ((axial_sum < 0.0) || (base_inside_cone && (axial_sum < orig_axial_len))) {
        if (cap1 != CAP_FLAT)
          return false;
        if (!cone_flat_cap(base, ray, p0, dir, radius, dir, sphere))
          return false;
        sph_rad = radius;
        sph_rad_sq = radius * radius;
        asum = 0.0;
        return true;
      } else if (axial_sum > maxial) {
        return false;
      }
    } else {
      // cone is narrowing against the ray
      if (shift1 < shift2) {
        axial_sum = axial_sum2;
        if (axial_sum > orig_axial_len)
          axial_sum = axial_sum1;
      } else {
        axial_sum = axial_sum1;
        if (axial_sum > orig_axial_len)
          axial_sum = axial_sum2;
      }
      if (axial_sum < 0.0) {
        return false;
      } else if (axial_sum >= maxial) {
        if (cap2 != CAP_FLAT)
          return false;
        float3 fpoint = p0 + dir * maxial;
        if (!cone_flat_cap(base, ray, fpoint, dir, small_radius, -dir, sphere))
          return false;
        sph_rad = small_radius;
        sph_rad_sq = small_radius * small_radius;
        asum = maxial;
        return true;
      }
    }
  } else {
    axial_sum = orig_axial_len - b2o_axial_len;
    if ((axial_sum < 0.0) || (axial_sum > maxial))
      return false;
  }

  // normal hit in the mid-section of the cone
  float radius_at_hit = radius - spread * axial_sum;
  float adjustment = radius_at_hit * spread;
  asum = axial_sum;            // color blend based on the actual hit location
  axial_sum -= adjustment;
  sphere = dir * axial_sum + p0;
  sph_rad_sq = (radius_at_hit * radius_at_hit) + (adjustment * adjustment);
  sph_rad = sqrt(sph_rad_sq);
  return true;
}

// ---------------------------------------------------------------------------
// Ellipsoids (LineClipEllipsoidPoint): the ray is mapped into the space where
// the ellipsoid is a sphere of the bounding radius, intersected there, and
// the distance mapped back.

float3 ellipsoid_axis3(GPrim pr)
{
  return normalize_safe(cross(pr.b.xyz, pr.c.xyz));
}

float3 ellipsoid_scale(GPrim pr)
{
  return float3(pr.b.w, pr.c.w, asfloat(pr.d.z));
}

bool line_clip_ellipsoid_point(float3 base, float3 ray, float3 p0, float cutoff,
                               float cutoff2, float3 scale, float3 n1, float3 n2,
                               float3 n3, out float dist)
{
  dist = 0.0;
  float3 point_to_base = base - p0;
  float s1 = dot(point_to_base, n1) / scale.x;
  float s2 = dot(point_to_base, n2) / scale.y;
  float s3 = dot(point_to_base, n3) / scale.z;
  float3 scaled_base = p0;
  scaled_base = (n1 * s1) + scaled_base;
  scaled_base = (n2 * s2) + scaled_base;
  scaled_base = (n3 * s3) + scaled_base;

  s1 = dot(ray, n1) / scale.x;
  s2 = dot(ray, n2) / scale.y;
  s3 = dot(ray, n3) / scale.z;
  float3 scaled_ray = n1 * s1;
  scaled_ray = (n2 * s2) + scaled_ray;
  scaled_ray = (n3 * s3) + scaled_ray;
  float d1 = length(scaled_ray);
  scaled_ray = normalize_safe(scaled_ray);

  float3 hyp = p0 - scaled_base;
  float proj = dot(scaled_ray, hyp);
  float3 opp = hyp - scaled_ray * proj;
  if (abs(opp.x) > cutoff || abs(opp.y) > cutoff || abs(opp.z) > cutoff)
    return false;
  float opp_len_sq = dot(opp, opp);
  if (!(opp_len_sq <= cutoff2))
    return false;
  dist = (proj - sqrt1(cutoff2 - opp_len_sq)) / d1;
  return true;
}

// BasisGetEllipsoidNormal
float3 ellipsoid_normal(GPrim pr, float3 impact, float3 center)
{
  float3 direct = normalize_safe(impact - center);
  float3 n1 = pr.b.xyz;
  float3 n2 = pr.c.xyz;
  float3 n3 = ellipsoid_axis3(pr);
  float3 scale = ellipsoid_scale(pr);
  float s1 = (scale.x > 1e-8) ? dot(direct, n1) / (scale.x * scale.x) : 0.0;
  float s2 = (scale.y > 1e-8) ? dot(direct, n2) / (scale.y * scale.y) : 0.0;
  float s3 = (scale.z > 1e-8) ? dot(direct, n3) / (scale.z * scale.z) : 0.0;
  float3 sn = n1 * s1;
  sn = (n2 * s2) + sn;
  sn = (n3 * s3) + sn;
  return normalize_safe(sn);
}

// Ray along -Z (orthoscopic primary rays and shadow rays). Primary rays first
// require the bounding sphere ahead of the ray origin (ZLineClipPoint),
// shadow rays do not (ZLineClipPointNoZCheck).
bool intersect_ellipsoid_z(GPrim pr, float3 base, bool primary, out float dist)
{
  dist = 0.0;
  float radius = pr.a.w;
  float r2 = radius * radius;
  float3 hyp = pr.a.xyz - base;
  if (abs(hyp.x) > radius || abs(hyp.y) > radius)
    return false;
  if (primary && !(hyp.z < 0.0))
    return false;
  if (!(hyp.x * hyp.x + hyp.y * hyp.y <= r2))
    return false;
  return line_clip_ellipsoid_point(base, float3(0.0, 0.0, -1.0), pr.a.xyz, radius, r2,
                                   ellipsoid_scale(pr), pr.b.xyz, pr.c.xyz,
                                   ellipsoid_axis3(pr), dist);
}

bool intersect_prim(GPrim pr, float3 base, bool primary, float fudge0, float fudge1,
                    out float dist, out float tri1, out float tri2,
                    out float3 sph, out float hit_r2)
{
  hit_r2 = 0.0;
  dist = 0.0;
  tri1 = 0.0;
  tri2 = 0.0;
  sph = pr.a.xyz;
  uint type = pr.d.x;
  float radius = pr.a.w;

  if (is_type(type, PRIM_TRIANGLE) || is_type(type, PRIM_CHARACTER)) {
    if (primary && pr.d.z != 0u)
      return false;            // back face culled (primary rays only)
    if (pr.c.w == 0.0)
      return false;            // degenerate in projection
    precise float tvec0 = base.x - pr.a.x;
    precise float tvec1 = base.y - pr.a.y;
    float invdet = pr.b.w;
    precise float t1 = (tvec0 * pr.c.y - tvec1 * pr.c.x) * invdet;
    precise float t2 = -(tvec0 * pr.b.y - tvec1 * pr.b.x) * invdet;
    if ((t1 < fudge0) || (t2 < fudge0) || (t1 > fudge1) || ((t1 + t2) > fudge1))
      return false;
    precise float pdist = base.z - (t1 * pr.b.z) - (t2 * pr.c.z) - pr.a.z;
    dist = pdist;
    tri1 = t1;
    tri2 = t2;
    return true;
  }

  if (is_type(type, PRIM_ELLIPSOID))
    return intersect_ellipsoid_z(pr, base, primary, dist);

  float3 center = pr.a.xyz;
  float r2 = radius * radius;
  float asum = 0.0;

  if (is_type(type, PRIM_CYLINDER)) {
    if (!zline_to_sphere_capped(base, pr.a.xyz, pr.b.xyz, radius, pr.b.w,
                                pr.c.xy, int(pr.c.z), int(pr.c.w), center, asum))
      return false;
  } else if (is_type(type, PRIM_SAUSAGE)) {
    if (!zline_to_sphere(base, pr.a.xyz, pr.b.xyz, radius, pr.b.w, pr.c.xy,
                         center, asum))
      return false;
  } else if (is_type(type, PRIM_CONE)) {
    // shadow rays treat both cone ends as flat caps (BasisHitShadow)
    int cap1 = primary ? int(pr.c.z) : CAP_FLAT;
    int cap2 = primary ? int(pr.c.w) : CAP_FLAT;
    if (!cone_line_to_sphere_capped(base, float3(0.0, 0.0, -1.0), pr.a.xyz, pr.b.xyz,
                                    radius, pr.c.x, pr.b.w, cap1, cap2, center, asum,
                                    radius, r2))
      return false;
  }

  float alongSq;
  float oppSq = zline_clip_point(base, center, alongSq, radius);
  if (!(oppSq <= r2))
    return false;
  hit_r2 = r2;
  dist = sqrt1(alongSq) - sqrt1(r2 - oppSq);
  sph = center;
  if (type != PRIM_SPHERE && pr.b.w > kR_SMALL4)
    tri1 = asum / pr.b.w;
  return true;
}

// ---------------------------------------------------------------------------
// Perspective (general direction) versions: LineClipPoint, LineToSphere,
// LineToSphereCapped and the triangle test of BasisHitPerspective.

bool line_clip_point(float3 base, float3 ray, float3 p, float cutoff,
                     float cutoff2, out float dist)
{
  dist = 0.0;
  float3 hyp = p - base;
  float proj = dot(ray, hyp);
  float3 opp = hyp - ray * proj;
  if (abs(opp.x) > cutoff || abs(opp.y) > cutoff || abs(opp.z) > cutoff)
    return false;
  float opp_len_sq = dot(opp, opp);
  if (opp_len_sq <= cutoff2) {
    dist = proj - sqrt1(cutoff2 - opp_len_sq);
    return true;
  }
  return false;
}

// Shared core of LineToSphere / LineToSphereCapped: returns the unclamped
// axial position of the stand-in sphere, or false when the ray misses.
// 'inline_hit' is set when the axis is parallel to the ray.
bool line_axial(float3 base, float3 ray, float3 p, float3 dir, float radius,
                out float axial_sum, out float dangle, out bool inline_hit)
{
  axial_sum = 0.0;
  inline_hit = false;
  float3 intra = p - base;
  float3 perpAxis = cross(ray, dir);
  float len = sqrt(dot(perpAxis, perpAxis));
  if (len > 1e-8)
    perpAxis = perpAxis * (1.0 / len);
  float perpDist = dot(intra, perpAxis);
  dangle = dot(ray, dir);
  if (abs(perpDist) > radius)
    return false;
  float ab_dangle = abs(dangle);
  if (ab_dangle > (1.0 - kR_SMALL4)) {
    inline_hit = true;
    return true;
  }
  float tan_acos_dangle;
  if (ab_dangle > kR_SMALL4)
    tan_acos_dangle = sqrt1(1.0 - dangle * dangle) / dangle;
  else
    tan_acos_dangle = FLT_BIG;

  float3 intra_p = intra - perpAxis * dot(intra, perpAxis);
  float3 vradial = intra_p - dir * dot(intra_p, dir);
  float radialsq = dot(vradial, vradial);

  float axial_perp = (ab_dangle < kR_SMALL4) ? 0.0 : sqrt1(radialsq) / tan_acos_dangle;
  float axial = sqrt1(dot(intra_p, intra_p) - radialsq);
  if (dot(intra_p, dir) >= 0.0)
    axial = axial_perp - axial;
  else
    axial = axial_perp + axial;

  float radial = sqrt1(radius * radius - perpDist * perpDist);
  if (ab_dangle > kR_SMALL4)
    axial_sum = axial - radial / tan_acos_dangle;
  else
    axial_sum = axial;
  return true;
}

bool line_to_sphere(float3 base, float3 ray, float3 p, float3 dir, float radius,
                    float maxial, out float3 sphere, out float asum)
{
  sphere = p;
  asum = 0.0;
  float axial_sum, dangle;
  bool inl;
  if (!line_axial(base, ray, p, dir, radius, axial_sum, dangle, inl))
    return false;
  if (inl) {
    if (dangle > 0.0) {
      sphere = p;
      asum = 0.0;
    } else {
      sphere = dir * maxial + p;
      asum = maxial;
    }
    return true;
  }
  axial_sum = clamp(axial_sum, 0.0, maxial);
  sphere = dir * axial_sum + p;
  asum = axial_sum;
  return true;
}

bool line_to_sphere_capped(float3 base, float3 ray, float3 p, float3 dir,
                           float radius, float maxial, int cap1, int cap2,
                           out float3 sphere, out float asum)
{
  sphere = p;
  asum = 0.0;
  float axial_sum, dangle;
  bool inl;
  if (!line_axial(base, ray, p, dir, radius, axial_sum, dangle, inl))
    return false;
  if (inl) {
    // axis parallel to the ray. As on the CPU, cap1 decides both ends.
    float3 vr = p - base;
    if (sqrt(dot(vr, vr)) > radius)
      return false;
    if (dangle > 0.0) {
      sphere = (cap1 == CAP_FLAT) ? (dir * radius + p) : p;
      asum = 0.0;
    } else {
      float m = (cap1 == CAP_FLAT) ? (maxial - radius) : maxial;
      sphere = dir * m + p;
      asum = maxial;
    }
    return true;
  }
  if (axial_sum < 0.0) {
    if (cap1 == CAP_FLAT) {
      float3 diff = p - base;
      float3 proj = dir * dot(diff, dir);
      float len_proj = sqrt(dot(proj, proj));
      float dg = dot(proj, ray) / len_proj;
      if (abs(dg) < kR_SMALL4)
        return false;
      len_proj /= dg;
      sphere = base + ray * len_proj;
      float3 dd = sphere - p;
      if (sqrt(dot(dd, dd)) > radius)
        return false;
      sphere += dir * radius;
      asum = 0.0;
    } else if (cap1 == CAP_ROUND) {
      sphere = p;
      asum = 0.0;
    } else {
      return false;
    }
  } else if (axial_sum > maxial) {
    if (cap2 == CAP_FLAT) {
      float3 fpoint = dir * maxial + p;
      float3 diff = fpoint - base;
      float3 proj = dir * dot(diff, dir);
      float len_proj = sqrt(dot(proj, proj));
      float dg = dot(proj, ray) / len_proj;
      if (abs(dg) < kR_SMALL4)
        return false;
      len_proj /= dg;
      sphere = base + ray * len_proj;
      float3 dd = sphere - fpoint;
      if (sqrt(dot(dd, dd)) > radius)
        return false;
      sphere -= dir * radius;
      asum = maxial;
    } else if (cap2 == CAP_ROUND) {
      sphere = dir * maxial + p;
      asum = maxial;
    } else {
      return false;
    }
  } else {
    sphere = dir * axial_sum + p;
    asum = axial_sum;
  }
  return true;
}

// Camera space hit along a general ray (perspective primary rays).
bool intersect_prim_ray(GPrim pr, float3 base, float3 ray, float fudge0, float fudge1,
                        out float dist, out float tri1, out float tri2, out float3 sph)
{
  dist = 0.0;
  tri1 = 0.0;
  tri2 = 0.0;
  sph = pr.a.xyz;
  uint type = pr.d.x;
  float radius = pr.a.w;

  if (is_type(type, PRIM_TRIANGLE) || is_type(type, PRIM_CHARACTER)) {
    float3 d10 = pr.b.xyz;
    float3 d20 = pr.c.xyz;
    float3 pvec = cross(ray, d20);
    float det = dot(pvec, d10);
    if (!((det >= 0.000001) || (det <= -0.000001)))
      return false;
    float inv_det = 1.0 / det;
    float3 tvec = base - pr.a.xyz;
    float t1 = dot(tvec, pvec) * inv_det;
    if (!((t1 >= fudge0) && (t1 <= fudge1)))
      return false;
    float3 qvec = cross(tvec, d10);
    float t2 = dot(ray, qvec) * inv_det;
    if (!((t2 >= fudge0) && (t2 <= fudge1) && ((t1 + t2) <= fudge1)))
      return false;
    dist = dot(d20, qvec) * inv_det;
    tri1 = t1;
    tri2 = t2;
    return true;
  }

  if (is_type(type, PRIM_ELLIPSOID)) {
    float r2e = radius * radius;
    float bound;
    if (!line_clip_point(base, ray, pr.a.xyz, radius, r2e, bound))
      return false;
    return line_clip_ellipsoid_point(base, ray, pr.a.xyz, radius, r2e,
                                     ellipsoid_scale(pr), pr.b.xyz, pr.c.xyz,
                                     ellipsoid_axis3(pr), dist);
  }

  float3 center = pr.a.xyz;
  float asum = 0.0;
  if (is_type(type, PRIM_CYLINDER)) {
    if (!line_to_sphere_capped(base, ray, pr.a.xyz, pr.b.xyz, radius, pr.b.w,
                               int(pr.c.z), int(pr.c.w), center, asum))
      return false;
  } else if (is_type(type, PRIM_SAUSAGE)) {
    if (!line_to_sphere(base, ray, pr.a.xyz, pr.b.xyz, radius, pr.b.w, center, asum))
      return false;
  }
  float r2 = radius * radius;
  if (is_type(type, PRIM_CONE)) {
    if (!cone_line_to_sphere_capped(base, ray, pr.a.xyz, pr.b.xyz, radius, pr.c.x,
                                    pr.b.w, int(pr.c.z), int(pr.c.w), center, asum,
                                    radius, r2))
      return false;
  }
  if (!line_clip_point(base, ray, center, radius, r2, dist))
    return false;
  sph = center;
  if (type != PRIM_SPHERE && pr.b.w > kR_SMALL4)
    tri1 = asum / pr.b.w;
  return true;
}

// Is the front plane point 'vt' inside the primitive? FrontToInteriorSphere
// (sausages, clamped to the segment) and FrontToInteriorSphereCapped
// (cylinders and cones, nothing past the ends) from Basis.cpp. 'r2' is the
// squared radius the CPU passes: the cone's radius at the hit for
// orthoscopic rays, the start radius otherwise.
bool front_interior(GPrim pr, float3 vt, float r2)
{
  uint type = pr.d.x;
  if (type == PRIM_SPHERE) {
    float3 d = vt - pr.a.xyz;
    return dot(d, d) < r2;
  }
  // triangles, labels and ellipsoids have no interior on the CPU
  if (type == PRIM_TRIANGLE || type == PRIM_CHARACTER || type == PRIM_ELLIPSOID)
    return false;
  float3 p = pr.a.xyz;
  float3 dir = pr.b.xyz;
  float3 intra = p - vt;
  float3 intra_p = intra - dir * dot(intra, dir);
  intra_p = vt + intra_p;
  float3 axis = p - intra_p;
  float axial = -dot(axis, dir);
  if (type == PRIM_SAUSAGE) {
    axial = clamp(axial, 0.0, pr.b.w);
  } else if ((axial < 0.0) || (axial > pr.b.w)) {
    return false;
  }
  float3 sphere = dir * axial + p;
  float3 d = sphere - vt;
  float dsq = dot(d, d);
  return (type == PRIM_SAUSAGE) ? (dsq <= r2) : (dsq < r2);
}

// BVH traversal. Nodes are visited front (largest z) first, and a node is
// skipped when everything in it lies behind the current nearest hit or
// in front of the near clipping plane.

struct Hit {
  int index;      // index into the prim array, -1 for a miss
  float dist;
  float tri1;
  float tri2;
  float3 sph;
  bool interior;  // the front plane point lies inside prim 'index'
};

// Slab test of a ray against a node box; returns the entry distance or
// FLT_BIG when the ray misses the box within [0, tmax].
float ray_box(float3 base, float3 inv, float3 bmin, float3 bmax, float tmax)
{
  float3 t0 = (bmin - base) * inv;
  float3 t1 = (bmax - base) * inv;
  float3 lo = min(t0, t1);
  float3 hi = max(t0, t1);
  float tn = max(max(lo.x, lo.y), max(lo.z, 0.0));
  float tf = min(min(hi.x, hi.y), min(hi.z, tmax));
  return (tn <= tf) ? tn : FLT_BIG;
}

float prim_trans(GPrim pr) { return feat(FEAT_TRANS) ? asfloat(pr.d.w) : 0.0; }

// Primary hit filter shared by both cameras (BasisHitOrthoscopic and
// BasisHitPerspective): skips the last two primitives hit by this ray, fully
// transparent primitives, and transparent sausages in front of excl_trans
// (a ray carried through a stick).
bool primary_skip(GPrim pr, int except1, int except2)
{
  int sid = int(pr.d.y);
  return (sid == except1) || (sid == except2) || (prim_trans(pr) == 1.0);
}

bool sausage_excluded(GPrim pr, float dist, float excl_trans)
{
  return (excl_trans != 0.0) && is_type(pr.d.x, PRIM_SAUSAGE) &&
         (prim_trans(pr) > 0.0) && (dist < excl_trans);
}

// Orthoscopic: rays along -Z from (x, y, 0); hits accepted for
// front <= dist <= back, where front moves to the previous hit on later
// passes through transparent surfaces.
Hit trace_primary_ortho(float3 base, float front, int except1, int except2,
                        float excl_trans, bool check_interior)
{
  Hit h;
  h.index = -1;
  h.dist = FLT_BIG;
  h.tri1 = 0.0;
  h.tri2 = 0.0;
  h.sph = float3(0.0, 0.0, 0.0);
  h.interior = false;
  float3 vt = float3(base.x, base.y, base.z - front);
  uint iindex = 0xFFFFFFFFu;  // index of the chosen interior primitive

  float back = P.clip.y;
  // BasisHitOrthoscopic accepts ellipsoid hits from dist 0 on, not from front
  float node_front = (feat(1u << PRIM_ELLIPSOID) && (P.flags2.y != 0)) ? min(front, 0.0)
                                                                       : front;

  uint stack[64];
  int sp = 0;
  PUSH(0u);

  while (sp > 0) {
    uint top;
    POP_TO(top);
    GNode node = camNodes[top];
    if (base.x < node.bmin.x || base.x > node.bmax.x ||
        base.y < node.bmin.y || base.y > node.bmax.y)
      continue;
    // dist range covered by the node
    float dnear = base.z - node.bmax.z;
    float dfar = base.z - node.bmin.z;
    if (dnear > h.dist || dfar < node_front || dnear > back)
      continue;

    uint first = asuint(node.bmin.w);
    uint count = asuint(node.bmax.w);
    if (count == 0u) {
      // inner node: push the farther child first so the nearer pops first
      uint l = first;
      uint r = first + 1u;
      if (camNodes[l].bmax.z >= camNodes[r].bmax.z) {
        PUSH(r);
        PUSH(l);
      } else {
        PUSH(l);
        PUSH(r);
      }
      continue;
    }

    for (uint k = 0u; k < count; k++) {
      GPrim pr = camPrims[first + k];
      if (primary_skip(pr, except1, except2))
        continue;
      float dist, t1, t2, hr2;
      float3 sph;
      if (!intersect_prim(pr, base, true, P.fudge.x, P.fudge.y, dist, t1, t2, sph, hr2))
        continue;
      if (!(dist < h.dist))
        continue;
      float lo = is_type(pr.d.x, PRIM_ELLIPSOID) ? 0.0 : front;
      if ((dist >= lo) && (dist <= back)) {
        if (!sausage_excluded(pr, dist, excl_trans)) {
          h.index = int(first + k);
          h.dist = dist;
          h.tri1 = t1;
          h.tri2 = t2;
          h.sph = sph;
        }
      } else if (check_interior && (pr.d.y < iindex) && front_interior(pr, vt, hr2)) {
        // the ray starts inside a clipped primitive, so no surface hit can
        // be closer. When several overlap there, the CPU takes the first one
        // its voxel walk meets; the lowest primitive index is the closest
        // match without the voxel map (only atomic or per object interior
        // colors can tell them apart).
        iindex = pr.d.y;
        h.index = int(first + k);
        h.dist = front;
        h.tri1 = 0.0;
        h.tri2 = 0.0;
        h.sph = sph;
        h.interior = true;
      }
    }
  }
  return h;
}

// Perspective: base on the front plane (or nudged past the previous hit),
// unit direction 'ray', hits accepted for 0 <= dist <= back_dist
// (BasisHitPerspective).
Hit trace_primary_persp(float3 base, float3 ray, float back_dist, int except1,
                        int except2, float excl_trans, bool check_interior)
{
  Hit h;
  h.index = -1;
  h.dist = FLT_BIG;
  h.tri1 = 0.0;
  h.tri2 = 0.0;
  h.sph = float3(0.0, 0.0, 0.0);
  h.interior = false;
  uint iindex = 0xFFFFFFFFu;

  float3 inv = float3(1.0 / ray.x, 1.0 / ray.y, 1.0 / ray.z);

  uint stack[64];
  int sp = 0;
  PUSH(0u);

  while (sp > 0) {
    uint top;
    POP_TO(top);
    GNode node = camNodes[top];
    float tmax = min(h.dist, back_dist);
    if (ray_box(base, inv, node.bmin.xyz, node.bmax.xyz, tmax) == FLT_BIG)
      continue;

    uint first = asuint(node.bmin.w);
    uint count = asuint(node.bmax.w);
    if (count == 0u) {
      uint l = first;
      uint r = first + 1u;
      float tl = ray_box(base, inv, camNodes[l].bmin.xyz, camNodes[l].bmax.xyz, tmax);
      float tr = ray_box(base, inv, camNodes[r].bmin.xyz, camNodes[r].bmax.xyz, tmax);
      if (tl <= tr) {
        if (tr != FLT_BIG) PUSH(r);
        if (tl != FLT_BIG) PUSH(l);
      } else {
        if (tl != FLT_BIG) PUSH(l);
        if (tr != FLT_BIG) PUSH(r);
      }
      continue;
    }

    for (uint k = 0u; k < count; k++) {
      GPrim pr = camPrims[first + k];
      if (primary_skip(pr, except1, except2))
        continue;
      float dist, t1, t2;
      float3 sph;
      if (!intersect_prim_ray(pr, base, ray, P.fudge.x, P.fudge.y, dist, t1, t2, sph))
        continue;
      if (!(dist < h.dist))
        continue;
      if ((dist >= 0.0) && (dist <= back_dist)) {
        if (!sausage_excluded(pr, dist, excl_trans)) {
          h.index = int(first + k);
          h.dist = dist;
          h.tri1 = t1;
          h.tri2 = t2;
          h.sph = sph;
        }
      } else if (check_interior && (dist <= back_dist) && (pr.d.y < iindex) &&
                 front_interior(pr, base, pr.a.w * pr.a.w)) {
        iindex = pr.d.y;
        h.index = int(first + k);
        h.dist = 0.0;
        h.tri1 = 0.0;
        h.tri2 = 0.0;
        h.sph = sph;
        h.interior = true;
      }
    }
  }
  return h;
}

// ---------------------------------------------------------------------------
// Labels: CharacterInterpolate (layer1/Character.cpp), bilinear lookup in a
// glyph pixmap with the same edge handling. Returns the transparency
// (1 - alpha) and the color in 'rgb'.

float4 glyph_texel(uint off, int w, int h, int idx)
{
  if (idx < 0 || idx >= w * h)
    return float4(0.0, 0.0, 0.0, 0.0);
  uint t = glyphs[off + uint(idx)];
  return float4(float(t & 0xFFu), float((t >> 8) & 0xFFu),
                float((t >> 16) & 0xFFu), float(t >> 24));
}

float glyph_lookup(GShade s, float3 tc, out float3 rgb)
{
  uint off = uint(s.nf.w);
  int w = int(s.v1.w);
  int h = int(s.v2.w);
  rgb = float3(0.0, 0.0, 0.0);
  if (w <= 0 || h <= 0)
    return 1.0;
  int x = int(tc.x);
  int y = int(tc.y);
  int x1 = x + 1;
  int y1 = y + 1;
  float xdiff = tc.x - float(x);
  float ydiff = tc.y - float(y);
  float xdiff1 = 1.0 - xdiff;
  float ydiff1 = 1.0 - ydiff;
  float4 zero = float4(0.0, 0.0, 0.0, 0.0);
  // the CPU tests only these bounds for each corner
  float4 sx0 = (x < 0 || x > (w - 1)) ? zero : glyph_texel(off, w, h, w * y + x);
  float4 sx1 = (x1 < 0 || x1 > (w - 1)) ? zero : glyph_texel(off, w, h, w * y + x1);
  float4 sy0 = (y1 < 0 || y1 > (h - 1)) ? zero : glyph_texel(off, w, h, w * y1 + x);
  float4 sy1 = (x1 < 0 || x1 > (w - 1) || y1 < 0 || y1 > (h - 1))
                   ? zero : glyph_texel(off, w, h, w * y1 + x1);
  float4 i0 = (xdiff1 * sx0) + (xdiff * sx1);
  float4 i1 = (xdiff1 * sy0) + (xdiff * sy1);
  const float inv255 = 1.0 / 255.0;
  rgb = ((ydiff1 * i0.xyz) + (ydiff * i1.xyz)) * inv255;
  return (255.0 - ((ydiff1 * i0.w) + (ydiff * i1.w))) * inv255;
}

float3 glyph_coord(GShade s, float tri1, float tri2)
{
  float w2 = 1.0 - (tri1 + tri2);
  return (s.c2.xyz * tri1) + (s.c3.xyz * tri2) + (s.c1.xyz * w2);
}

// Shadow ray along -Z in a light's space, excluding one shading id
// (BasisHitShadow without nearest_shadow). Returns 'lit': 0 for an opaque
// blocker, sqrt of the most opaque transparent blocker's transparency with
// ray_transparency_shadows, 1 when nothing blocks the light.
// Node and prim indices in a light's tree are relative to its offsets.
float trace_shadow(float3 base, uint exclude, uint node0, uint prim0)
{
  bool trans_shadows = (P.flags4.y != 0);
  bool found = false;
  float r_trans = 1.0;

  uint stack[64];
  int sp = 0;
  PUSH(0u);

  while (sp > 0) {
    uint top;
    POP_TO(top);
    GNode node = lightNodes[node0 + top];
    if (base.x < node.bmin.x || base.x > node.bmax.x ||
        base.y < node.bmin.y || base.y > node.bmax.y)
      continue;
    if (base.z - node.bmin.z <= -kR_SMALL4)
      continue;                // everything is behind the ray origin

    uint first = asuint(node.bmin.w);
    uint count = asuint(node.bmax.w);
    if (count == 0u) {
      PUSH(first + 1u);
      PUSH(first);
      continue;
    }

    for (uint k = 0u; k < count; k++) {
      GPrim pr = lightPrims[prim0 + first + k];
      if (pr.d.y == exclude)
        continue;
      // labels cast shadows only with label_shadow_mode bit 2
      if (is_type(pr.d.x, PRIM_CHARACTER) && (P.words.z & 2u) == 0u)
        continue;
      float ptrans = prim_trans(pr);
      float dist, t1, t2, hr2;
      float3 sph;
      if (!intersect_prim(pr, base, false, P.fudge.x, P.fudge.y, dist, t1, t2, sph, hr2))
        continue;
      if (!(dist > -kR_SMALL4))
        continue;
      float trans = 0.0;
      if (is_type(pr.d.x, PRIM_CHARACTER)) {
        float3 rgb;
        trans = glyph_lookup(shades[pr.d.y], glyph_coord(shades[pr.d.y], t1, t2), rgb);
      } else if (ptrans != 0.0) {
        if (is_type(pr.d.x, PRIM_TRIANGLE)) {
          GShade s = shades[pr.d.y];
          trans = (s.n1.w * t1) + (s.n2.w * t2) + (s.n0.w * (1.0 - (t1 + t2)));
        } else {
          trans = ptrans;
        }
      }
      if (trans == 0.0)
        return 0.0;            // opaque: pow(0, 0.5)
      // without ray_transparency_shadows transparent primitives cast none
      if (trans_shadows && (r_trans > trans)) {
        r_trans = trans;
        found = true;
      }
    }
  }
  return found ? pow(r_trans, 0.5) : 1.0;
}

// ---------------------------------------------------------------------------
// Shading: port of the opaque, single pass branch of RayTraceThread.

float3 mul_light(GLight L, float3 v)
{
  return float3(dot(L.m0.xyz, v), dot(L.m1.xyz, v), dot(L.m2.xyz, v));
}

// RayProjectTriangle (ray_improve_shadows)
float3 project_triangle(float3 impact, float3 surfnormal, float tri1, float tri2,
                        float3 v0, float3 v1, float3 v2,
                        float3 nf, float3 n0, float3 n1, float3 n2, float scale)
{
  float3 light = lights[0].light.xyz;   // RayProjectTriangle uses the first light
  bool c = (dot(light, nf) >= 0.0) || (dot(light, n0) >= 0.0) ||
           (dot(light, n1) >= 0.0) || (dot(light, n2) >= 0.0);
  if (c) {
    float w2 = 1.0 - (tri1 + tri2);
    float3 d1 = v0 - impact;
    float3 d2 = v1 - impact;
    float3 d3 = v2 - impact;
    float3 p1 = n0 * dot(d1, n0);
    float3 p2 = n1 * dot(d2, n1);
    float3 p3 = n2 * dot(d3, n2);
    float3 d = ((p1 * w2 + p2 * tri1) + p3 * tri2) * scale;
    if (dot(surfnormal, d) >= 0.0)
      impact = d + impact;
  }
  return impact;
}

// ---------------------------------------------------------------------------
// ray_texture: RayReflectAndTexture's normal perturbations (CPrimitive wobble)

// cos with an explicit range reduction (Cody-Waite) and a polynomial
// (Cephes cosf/sinf), so every GPU gets close to the CPU's double precision
// cos. The texture noise indexes a table with cos * 256, so the driver's
// own cos (only about 1e-4 accurate on some GPUs) would pick other entries.
float cos_precise(float x)
{
  float k = round(x * 0.63661977236758134);   // 2 / pi
  float r = x - k * 1.5703125;
  r = r - k * 4.837512969970703125e-4;
  r = r - k * 7.54978995489188216e-8;
  float z = r * r;
  float c = ((2.443315711809948e-5 * z - 1.388731625493765e-3) * z +
             4.166664568298827e-2) * z * z - 0.5 * z + 1.0;
  float s = ((-1.9515295891e-4 * z + 8.3321608736e-3) * z -
             1.6666654611e-1) * z * r + r;
  int q = int(k - 4.0 * floor(k * 0.25));     // k mod 4, also for k < 0
  if (q == 0)
    return c;
  if (q == 1)
    return -s;
  if (q == 2)
    return -c;
  return s;
}

float rnd_at(int i)
{
  i = i & 0xFF;
  return P.rnd[i >> 2][i & 3];
}

// RayApplyMatrixInverse33: camera space point to model space
float3 mv_inverse(float3 v)
{
  float p0 = v.x - P.mv[0].w;
  float p1 = v.y - P.mv[1].w;
  float p2 = v.z - P.mv[2].w;
  return float3(P.mv[0].x * p0 + P.mv[0].y * p1 + P.mv[0].z * p2,
                P.mv[1].x * p0 + P.mv[1].y * p1 + P.mv[1].z * p2,
                P.mv[2].x * p0 + P.mv[2].y * p1 + P.mv[2].z * p2);
}

// RayTransformNormals33: model space normal to camera space, renormalized
float3 mv_normal(float3 n)
{
  return normalize_safe(float3(
      P.mv[0].x * n.x + P.mv[1].x * n.y + P.mv[2].x * n.z,
      P.mv[0].y * n.x + P.mv[1].y * n.y + P.mv[2].y * n.z,
      P.mv[0].z * n.x + P.mv[1].z * n.y + P.mv[2].z * n.z));
}

uint hash_u(uint x)
{
  x ^= x >> 16;
  x *= 0x7feb352du;
  x ^= x >> 15;
  x *= 0x846ca68bu;
  x ^= x >> 16;
  return x;
}

float rand01(inout uint state)
{
  state = hash_u(state);
  return float(state >> 8) * (1.0 / 16777216.0);
}

float3 apply_texture(int mode, float3 sn, float3 impact, uint seed)
{
  if (!feat(FEAT_TEXTURE))
    return sn;
  float3 tp = P.wobble.xyz;
  if (mode == 1) {
    // scatter3f: random noise (the CPU uses rand(), so it never repeats)
    uint st = seed;
    float3 r = float3(0.5 - rand01(st), 0.5 - rand01(st), 0.5 - rand01(st));
    r = normalize_safe(r) * tp.x;
    return normalize_safe(r + sn);
  }
  if (mode == 2) {
    // wiggle3f, on camera space coordinates
    float3 q = float3(cos_precise((impact.x + impact.y + impact.z) * tp.y),
                      cos_precise((impact.x - impact.y + impact.z) * tp.y),
                      cos_precise((impact.x + impact.y - impact.z) * tp.y));
    return normalize_safe(q * tp.x + sn);
  }
  if (mode < 3 || mode > 5)
    return sn;

  float3 v = mv_inverse(impact);
  float3 n;
  if (mode == 3) {
    n = float3(cos_precise((v.x + v.y + v.z) * tp.y),
               cos_precise((v.x - v.y + v.z) * tp.y),
               cos_precise((v.x + v.y - v.z) * tp.y));
    n = mv_normal(n) * tp.x;
    sn = normalize_safe(n + sn);
    // the CPU falls through into mode 4 here
  }
  if (mode == 3 || mode == 4) {
    n.x = rnd_at(int(cos_precise(v.x * tp.y) * 256.0 * tp.z));
    n.y = rnd_at(int(cos_precise(v.y * tp.y) * 256.0 * tp.z + 96.0));
    n.z = rnd_at(int(cos_precise(v.z * tp.y) * 256.0 * tp.z + 148.0));
  } else {
    float s1 = tp.y;
    // first group: the offset is added before the cast to int
    n.x = rnd_at(int(v.x * s1)) + rnd_at(int(v.y * s1 + 20.0)) +
          rnd_at(int(v.z * s1 + 40.0));
    n.y = rnd_at(int(-v.x * s1 + 90.0)) + rnd_at(int(v.y * s1 + 100.0)) +
          rnd_at(int(-v.z * s1 + 120.0));
    n.z = rnd_at(int(v.x * s1 + 200.0)) + rnd_at(int(-v.y * s1 + 70.0)) +
          rnd_at(int(v.z * s1 + 30.0));
    // the other groups add it after the cast

    n.x += rnd_at(int((v.x - v.y) * s1)) + rnd_at(int((v.y - v.z) * s1) + 20) +
           rnd_at(int((v.z - v.x) * s1) + 40);
    n.y += rnd_at(int((v.x + v.y) * s1) + 10) + rnd_at(int((v.y + v.z) * s1) + 90) +
           rnd_at(int((v.z + v.x) * s1) + 30);
    n.z += rnd_at(int((-v.x + v.y) * s1) + 220) + rnd_at(int((-v.y + v.z) * s1) + 20) +
           rnd_at(int((-v.z + v.x) * s1) + 50);

    int a = int((v.x + v.y + v.z) * s1);
    int b = int((-v.x - v.y + v.z) * s1);
    int c = int((v.x + v.y - v.z) * s1);
    n.x += rnd_at(a + 5) + rnd_at(a + 25) + rnd_at(a + 46);
    n.y += rnd_at(b + 90) + rnd_at(b + 45) + rnd_at(b + 176);
    n.z += rnd_at(c + 192) + rnd_at(c + 223) + rnd_at(c + 250);
  }
  n = mv_normal(n) * tp.x;
  return normalize_safe(n + sn);
}

// Interior color source (ray_interior_color): fixed, atomic or the
// primitive's own interior color (per object setting)
float3 interior_fc(GShade s)
{
  if (P.inter1.x == 0)
    return P.inter_color.xyz;
  if (P.inter1.x == 1)
    return s.c1.xyz;
  return s.ic.xyz;
}

uint pack_rgba(float4 fc, bool opaque)
{
  uint cc0 = uint(max(fc.x, 0.0) * 255.0);
  uint cc1 = uint(max(fc.y, 0.0) * 255.0);
  uint cc2 = uint(max(fc.z, 0.0) * 255.0);
  cc0 = min(cc0, 255u);
  cc1 = min(cc1, 255u);
  cc2 = min(cc2, 255u);
  if (opaque)
    return P.words.y | (cc2 << 16) | (cc1 << 8) | cc0;
  uint cc3 = min(uint(max(fc.w, 0.0) * 255.0), 255u);
  return (cc3 << 24) | (cc2 << 16) | (cc1 << 8) | cc0;
}

// Shade one primary hit: the body of the RayTraceThread pass loop for a hit.
// Returns the color (rgb, alpha) before packing. Also returns the hit's
// transparency, surface normal and impact point, and updates ffact and
// first_excess like the CPU does across passes.
// An interior hit (h.interior on entry, or a back face found here) moves
// h.dist to the front plane, like the CPU does with r1.dist.
float4 shade_hit(inout Hit h, float3 base, float3 ray, bool persp, int pass,
                 uint seed, inout float first_excess, inout float ffact,
                 out float trans, out float3 sn, out float3 impact)
{
  GPrim pr = camPrims[h.index];
  uint sid = pr.d.y;
  GShade s = shades[sid];
  uint type = pr.d.x;

  bool no_lighting = (s.c1.w != 0.0);
  int n_basis = no_lighting ? 0 : P.dims.w;
  bool opaque = (P.flags.z != 0);
  bool two_sided = (P.flags.y != 0);
  float front = P.clip.x;
  float inv_trans_cont = P.trans0.y;
  bool is_label = is_type(type, PRIM_CHARACTER);

  trans = prim_trans(pr);
  if ((trans != 0.0) && (P.flags4.w != 0))
    trans = pow(trans, inv_trans_cont);

  int wobble = int(s.ic.w);
  int interior_wobble = (P.inter0.w >= 0) ? P.inter0.w : wobble;
  // where an interior hit sits: the front plane point of this ray
  float3 front_point = persp ? base : float3(base.x, base.y, base.z - front);
  bool interior = feat(FEAT_INTERIOR) && h.interior;

  precise float3 pimpact = base + ray * h.dist;
  impact = pimpact;
  if (!persp)
    impact = float3(base.x, base.y, base.z - h.dist);
  float3 fc;
  float flat_dotgle = 0.0;
  float dotgle;

  if (interior) {
    // the ray starts inside a clipped primitive
    impact = front_point;
    sn = apply_texture(interior_wobble, P.inter_normal.xyz, impact, seed);
    dotgle = persp ? -dot(ray, sn) : sn.z;
    fc = interior_fc(s);
  } else {
  if (is_type(type, PRIM_TRIANGLE)) {
    float w2 = 1.0 - (h.tri1 + h.tri2);
    fc = (s.c2.xyz * h.tri1) + (s.c3.xyz * h.tri2) + (s.c1.xyz * w2);
    if (feat(FEAT_TRANS)) {
      trans = (s.n1.w * h.tri1) + (s.n2.w * h.tri2) + (s.n0.w * w2);
      trans = pow(trans, inv_trans_cont);
    }
    sn = s.n1.xyz * h.tri1;
    sn = s.n2.xyz * h.tri2 + sn;
    sn = s.n0.xyz * w2 + sn;
    sn = normalize_safe(sn);
    if (P.dims.w > 2) {
      impact = project_triangle(impact, sn, h.tri1, h.tri2,
                                pr.a.xyz, s.v1.xyz, s.v2.xyz,
                                s.nf.xyz, s.n0.xyz, s.n1.xyz, s.n2.xyz,
                                P.fudge.w);
    }
    if (wobble != 0)
      sn = apply_texture(wobble, sn, impact, seed);
    flat_dotgle = persp ? -dot(ray, s.nf.xyz) : s.nf.z;
  } else if (is_label) {
    // no ray_improve_shadows projection, and the flat test is the
    // orthoscopic one even with perspective
    float w2 = 1.0 - (h.tri1 + h.tri2);
    sn = s.n1.xyz * h.tri1;
    sn = s.n2.xyz * h.tri2 + sn;
    sn = s.n0.xyz * w2 + sn;
    sn = normalize_safe(sn);
    trans = glyph_lookup(s, glyph_coord(s, h.tri1, h.tri2), fc);
    if (wobble != 0)
      sn = apply_texture(wobble, sn, impact, seed);
    flat_dotgle = s.nf.z;
  } else {
    if (is_type(type, PRIM_ELLIPSOID))
      sn = ellipsoid_normal(pr, impact, h.sph);
    else
      sn = normalize_safe(impact - h.sph);
    if (wobble != 0)
      sn = apply_texture(wobble, sn, impact, seed);
    if (type == PRIM_SPHERE || is_type(type, PRIM_ELLIPSOID))
      fc = s.c1.xyz;
    else
      fc = (s.c1.xyz * (1.0 - h.tri1)) + (s.c2.xyz * h.tri1);
    flat_dotgle = persp ? -dot(ray, sn) : sn.z;
  }

  // ray_transparency_oblique
  float trans_oblique = P.trans1.y;
  if ((trans_oblique != 0.0) && (trans != 0.0)) {
    if ((sn.z > 0.0) || two_sided) {
      float of = abs(sn.z);
      if (of != 1.0) {
        if (of > 0.5)
          of = 0.5 + 0.5 * (1.0 - pow((1.0 - of) * 2.0, P.trans1.z));
        else
          of = 0.5 * pow(of * 2.0, P.trans1.z);
      }
      trans *= (trans_oblique * of) + (1.0 - trans_oblique);
      if (trans < 0.06)
        trans = 0.06;          // don't allow transparent to become opaque
    }
  }

  // RayReflectAndTexture: dotgle = dot(dir, normal); the tracer negates it
  dotgle = persp ? -dot(ray, sn) : sn.z;
  if (feat(FEAT_INTERIOR) && (flat_dotgle < 0.0) && !two_sided && (P.inter0.x != 0) &&
      (P.inter0.y != 2)) {
    // looking at a back face: color it as the interior, on the front plane
    interior = true;
    h.interior = true;
    impact = front_point;
    sn = apply_texture(interior_wobble, P.inter_normal.xyz, impact, seed);
    dotgle = persp ? -dot(ray, sn) : sn.z;
    fc = interior_fc(s);
  }
  if ((flat_dotgle < 0.0) && !interior && two_sided) {
    dotgle = -dotgle;
    sn = -sn;
  }
  } // not a primary interior hit
  if (interior)
    h.dist = persp ? 0.0 : front;

  float power = P.shade1.x;
  float reflect_power = P.shade1.y;
  float legacy = P.shade1.z;
  float legacy_1m = 1.0 - legacy;
  float ray_scatter = P.shade1.w;

  float pow_dotgle, pow_sn2;
  if (power != 1.0) {
    pow_dotgle = pow(dotgle, power);
    pow_sn2 = pow(sn.z, power);
  } else {
    pow_dotgle = dotgle;
    pow_sn2 = sn.z;
  }
  float direct_cmp = legacy_1m * pow_sn2 + legacy * ((dotgle + pow_dotgle) * 0.5);

  float reflect_cmp = 0.0;
  float excess = 0.0;
  if (P.shade2.z != 0.0 && sn.z > 0.0)
    excess = pow(sn.z, P.shade2.w) * P.shade2.z;

  float lit = 1.0;
  if (!feat(FEAT_LIGHTS) || n_basis < 3) {
    reflect_cmp = direct_cmp;
  } else {
    int n_lights = P.flags3.z;
    for (int li = 0; li < n_lights; li++) {
      GLight L = lights[li];
      lit = 1.0;
      // labels receive shadows only with label_shadow_mode bit 1
      if (feat(FEAT_SHADOWS) && P.flags.x != 0 && L.off.z != 0u && (!is_label || (P.words.z & 1u) != 0u) &&
          (!interior || P.inter0.z != 0)) {
        float3 sbase = mul_light(L, impact);
        sbase.z -= P.fudge.z;
        lit = trace_shadow(sbase, sid, L.off.x, L.off.y);
      }
      if (lit > 0.0) {
        float d = -dot(sn, L.light.xyz);
        if (d < 0.0)
          d = 0.0;
        float pd = (reflect_power != 1.0) ? pow(d, reflect_power) : d;
        reflect_cmp += legacy_1m * (lit * pd) + legacy * (lit * (d + pd) * 0.5);

        if (li < P.flags3.w) {   // bc < spec_count + 2
          if (ray_scatter != 0.0)
            excess += ray_scatter * d;
          float ds;
          if (P.flags3.y != 0 && persp) {
            // ray_spec_local: C4D-like local specular
            float3 tmp = normalize_safe(sn + sn + L.light.xyz);
            ds = -dot(ray, tmp) * 1.004;
            ds = clamp(ds, 0.0, 1.0);
            ds = pow(ds, 0.29);
          } else {
            ds = -dot(sn, L.spec.xyz);
          }
          if (ds < 0.0)
            ds = 0.0;
          if (is_label)
            excess += pow(ds, P.shade2.y) * P.shade2.x * lit * P.fog.w;
          else
            excess += pow(ds, P.shade2.y) * P.shade2.x * lit;
        }
      }
    }
  }

  if (feat(FEAT_COLOR_FX) && feat(FEAT_LIGHTS) && (n_basis >= 3) && (P.inter1.y > 0)) {
    // chromadepth: color by depth, from blue (far) to red (near); like the
    // CPU, only for lit primitives with at least one light
    float d = -(impact.z + front) / (P.clip.y - front);
    float hh = clamp(d * 1.5 - 0.25, 0.0, 1.0);
    float hue6 = 4.0 * hh;
    float3 rgb = float3(abs(hue6 - 3.0) - 1.0, 2.0 - abs(hue6 - 2.0),
                        2.0 - abs(hue6 - 4.0));
    rgb = clamp(rgb, 0.0, 1.0);
    if (P.inter1.y == 2)
      rgb *= 0.30 * fc.x + 0.59 * fc.y + 0.11 * fc.z;
    fc = rgb;
  }

  float ambient = P.shade0.x;
  float direct = P.shade0.y;
  float lreflect = P.shade0.z;
  float direct_shade = P.shade0.w;

  float bright = ambient +
      (((1.0 - direct_shade) + direct_shade * lit) * direct * direct_cmp +
       lreflect * reflect_cmp * (legacy_1m + legacy * direct_cmp));
  if (excess > 1.0)
    excess = 1.0;
  if (bright > 1.0)
    bright = 1.0;
  else if (bright < 0.0)
    bright = 0.0;

  float4 outc;
  outc.xyz = bright * fc + excess;
  outc.w = 1.0;

  float trans_spec = P.trans0.z;
  float trans_spec_cut = P.trans0.w;
  float trans_spec_scale = P.trans1.x;

  // labels are never fogged
  if ((n_basis != 0) && (P.flags.w != 0) && !is_label) {
    ffact = persp ? (front + impact.z) * P.clip.w
                  : (front - h.dist) * P.clip.w;
    if (P.flags2.x != 0)
      ffact = (ffact - P.fog.y) * P.fog.z;
    ffact *= P.fog.x;
    ffact = clamp(ffact, 0.0, 1.0);
    float ffact1m = 1.0 - ffact;
    if (opaque) {
      outc.xyz = ffact * P.bkrd.xyz + outc.xyz * ffact1m;
      outc.w = 1.0;
    } else {
      outc.w = ffact1m * (1.0 - trans);
    }
    if (pass == 0) {
      if (trans < trans_spec_cut)
        first_excess = excess * ffact1m * trans_spec;
      else
        first_excess = excess * ffact1m * trans_spec * trans_spec_scale * (1.0 - trans);
    } else {
      outc.xyz += first_excess;  // "dubious?" in the CPU code
    }
  } else {
    if (pass == 0) {
      if (trans < trans_spec_cut)
        first_excess = excess * trans_spec;
      else
        first_excess = excess * trans_spec * trans_spec_scale * (1.0 - trans);
    } else {
      outc.xyz += first_excess;
    }
    outc.w = opaque ? 1.0 : (1.0 - trans);
  }
  return outc;
}

uint byte_at(uint w, uint shift) { return (w >> shift) & 0xFFu; }

// Blend the pixel of a later pass into the accumulated one. Operates on
// the packed words byte by byte, exactly like the CPU (all four channels
// are mixed the same way, the alpha byte is fixed up afterwards).
uint blend_layers(uint pixel, uint last_pixel, bool hit, float mix_in, bool opaque)
{
  float persist_inv = 1.0 - mix_in;
  float fc[4];
  if (!opaque && !hit) {
    // hit nothing: don't blend
    for (int k = 0; k < 4; k++)
      fc[k] = float(byte_at(last_pixel, uint(24 - 8 * k)));
    if (P.flags4.w != 0) {     // unless we are increasing contrast
      float m = 1.0 - float(byte_at(last_pixel, 24u)) / 255.0;
      m = 1.0 - pow(m, P.trans0.x);
      fc[0] = m * 255.0 + 0.499;
    }
  } else {
    for (int k = 0; k < 4; k++) {
      uint sh = uint(24 - 8 * k);
      fc[k] = float(byte_at(pixel, sh)) * mix_in + float(byte_at(last_pixel, sh)) * persist_inv;
    }
    if (!opaque) {
      // make sure opaque objects get opaque alpha
      float o1 = float(byte_at(last_pixel, 24u)) / 255.0;
      float o2 = float(byte_at(pixel, 24u)) / 255.0;
      if (o1 < o2) {
        float m = o1;
        o1 = o2;
        o2 = m;
      }
      float m = o1 + (1.0 - o1) * o2;
      fc[0] = m * 255.0 + 0.499;
    }
  }
  uint cc[4];
  for (int k = 0; k < 4; k++)
    cc[k] = min(uint(max(fc[k], 0.0)), 255u);
  return (cc[0] << 24) | (cc[1] << 16) | (cc[2] << 8) | cc[3];
}

// ray_blend_colors: raise each channel to the blended level of the others
uint blend_colors(uint w)
{
  float3 fc = float3(float(w & 0xFFu), float((w >> 8) & 0xFFu), float((w >> 16) & 0xFFu));
  float3 part = P.blend.xyz * fc;
  float3 lo = float3(max(part.y, part.z), max(part.x, part.z), max(part.y, part.x));
  fc = max(fc, lo);
  uint3 cc = min(uint3(fc), uint3(255u, 255u, 255u));
  return (w & 0xFF000000u) | (cc.z << 16) | (cc.y << 8) | cc.x;
}

// Unfused vector ops. Without 'precise' the compiler may fuse a multiply
// and an add into one FMA, and whether it does depends on the code around
// it, so the specialized pipelines could round differently from the
// generic kernel. (Kept in small functions: 'precise' also covers every
// value it depends on in the same function.)
float3 add_precise(float3 a, float3 b)
{
  precise float3 r = a + b;
  return r;
}

float3 mul_precise(float3 a, float b)
{
  precise float3 r = a * b;
  return r;
}

// Trace and shade one sample, following primary rays through transparent
// surfaces like the RayTraceThread pass loop. Returns the packed pixel.
// 'missWord' is what a miss produces (background for the main pass, 0 for
// edge samples).
uint shade_sample(float bx, float by, uint missWord, out float depthOut)
{
  depthOut = 0.0;
  int max_pass = P.flags4.x;
  if (max_pass < 1)
    return missWord;

  bool persp = feat(FEAT_ORTHO) ? (feat(FEAT_PERSP) && (P.flags3.x != 0)) : true;
  bool opaque = (P.flags.z != 0);
  bool fog_flag = (P.flags.w != 0);
  bool trans_cont_flag = (P.flags4.w != 0);
  float trans_cont = P.trans0.x;
  float front = P.clip.x;
  bool check_interior = feat(FEAT_INTERIOR) && (P.inter0.x != 0);

  float3 base;
  float3 ray;
  if (persp) {
    // eye at the origin, rays start on the front plane
    base = float3(bx, by, -front);
    ray = normalize_safe(base);
  } else {
    base = float3(bx, by, 0.0);
    ray = float3(0.0, 0.0, -1.0);
  }

  uint pixel = missWord;
  uint last_pixel = missWord;
  int except1 = -1;
  int except2 = -1;
  float persist = 1.0;
  float first_excess = 0.0;
  float excl_trans = 0.0;
  float new_front = front;
  float ffact = 0.0;
  float3 nudge = float3(0.0, 0.0, 0.0);

  for (int pass = 0; (persist > 0.0001) && (pass <= max_pass); pass++) {
    Hit h;
    if (persp) {
      if (pass > 0)
        base = add_precise(nudge, base);
      float back_dist = -(P.clip.y + base.z) / ray.z;
      h = trace_primary_persp(base, ray, back_dist, except1, except2, excl_trans,
                              check_interior && (pass == 0));
    } else {
      h = trace_primary_ortho(base, new_front, except1, except2, excl_trans,
                              check_interior && (pass == 0));
    }
    bool hit = (h.index >= 0);
    // BasisHitPerspective reports an interior hit without a hit index, so
    // the CPU stops after shading it
    bool persp_interior = persp && feat(FEAT_INTERIOR) && h.interior;
    bool pixel_flag = false;
    float4 outc = float4(0.0, 0.0, 0.0, 0.0);
    float trans = 0.0;
    float3 sn = float3(0.0, 0.0, 1.0);
    float3 impact = float3(0.0, 0.0, 0.0);

    if (hit && (pass < max_pass)) {
      pixel_flag = true;
      if (!persp)
        new_front = h.dist;
      uint seed = hash_u(asuint(bx) ^ hash_u(asuint(by) ^ hash_u(uint(pass) + 0x9e3779b9u)));
      outc = shade_hit(h, base, ray, persp, pass, seed, first_excess, ffact,
                       trans, sn, impact);
      if (persp_interior)
        hit = false;
    } else if (pass > 0) {
      // hit nothing on a later pass (or ran out of passes): background
      hit = false;
      outc.xyz = first_excess + P.bkrd.xyz;
      outc.w = opaque ? 1.0 : 0.0;
      ffact = 1.0;
      pixel_flag = true;
      if (trans_cont_flag)
        persist = pow(persist, trans_cont);
    } else {
      hit = false;
    }

    if (pixel_flag)
      pixel = pack_rgba(outc, opaque);

    bool label_hit = hit && is_type(camPrims[h.index].d.x, PRIM_CHARACTER);

    if ((pass > 0) && (persist < 1.0)) {
      float mix_in;
      if (hit) {
        if (fog_flag && !label_hit) {
          if (trans_cont_flag && (ffact > 0.5)) {
            mix_in = 2.0 * (persist * (1.0 - ffact) +
                            (pow(persist, trans_cont) * (ffact - 0.5))) *
                     (1.0 - trans * ffact);
          } else {
            mix_in = persist * (1.0 - trans * ffact);
          }
        } else {
          mix_in = persist * (1.0 - trans);
        }
      } else {
        mix_in = persist;
      }
      pixel = blend_layers(pixel, last_pixel, hit, mix_in, opaque);
    }

    if (hit && (trans < P.trans1.w) && (persist > P.edge.z))
      depthOut = front + impact.z;

    if (!hit)
      break;
    // without transparency (labels are partly transparent too) every hit
    // is opaque, so persist drops to 0 below and the loop ends here
    if (!feat(FEAT_TRANS) && !feat(1u << PRIM_CHARACTER))
      break;

    GPrim pr = camPrims[h.index];
    if (is_type(pr.d.x, PRIM_SAUSAGE)) {
      // carry the ray through the stick
      if (persp)
        excl_trans = (2.0 * sn.z * pr.a.w / ray.z);
      else
        excl_trans = new_front + (2.0 * sn.z * pr.a.w);
    }

    if (P.flags4.z != 0) {
      persist = persist * trans;
    } else {
      bool no_lighting = (shades[pr.d.y].c1.w != 0.0);
      if (!no_lighting && (persist < 0.9999) && (trans > 0.05)) {
        pixel = last_pixel;    // don't combine transparent surfaces
      } else {
        persist = persist * trans;
      }
    }

    if (persp)
      nudge = mul_precise(ray, label_hit ? h.dist : (h.dist + 0.00001));
    last_pixel = pixel;
    except2 = except1;
    except1 = int(pr.d.y);
  }
  if (feat(FEAT_COLOR_FX) && (P.inter1.z != 0))
    pixel = blend_colors(pixel);
  return pixel;
}

// find_edge from Ray.cpp: color and depth discontinuity test on the pass 1
// image.
bool find_edge(int idx, int width, int threshold, uint back)
{
  int c0 = int(edging[idx]);
  int nb[8];
  nb[0] = int(edging[idx - 1]);
  nb[1] = int(edging[idx + 1]);
  nb[2] = int(edging[idx - width]);
  nb[3] = int(edging[idx + width]);
  nb[4] = int(edging[idx - width - 1]);
  nb[5] = int(edging[idx + width - 1]);
  nb[6] = int(edging[idx - width + 1]);
  nb[7] = int(edging[idx + width + 1]);

  int iback = int(back);
  bool back_test = (c0 == iback);
  // The CPU code tests seven of the eight neighbours here.
  bool back_two = false;
  for (int k = 0; k < 7; k++)
    back_two = back_two || ((nb[k] == iback) == back_test);
  if (back_two)
    threshold = threshold >> 1;

  int sums[8];
  for (int k = 0; k < 8; k++)
    sums[k] = 0;
  sums[1] = 3;   // the CPU code starts sum2 at 3
  uint shift = 0u;
  for (int a = 0; a < 4; a++) {
    int cur = int((uint(c0) >> shift) & 0xFFu);
    for (int k = 0; k < 8; k++) {
      sums[k] += abs(cur - int((uint(nb[k]) >> shift) & 0xFFu));
      if (sums[k] >= threshold)
        return true;
    }
    shift += 8u;
  }

  float dcut = float(threshold) / 128.0;
  float d0 = depthBuf[idx];
  if (abs(d0 - depthBuf[idx - 1]) > dcut) return true;
  if (abs(d0 - depthBuf[idx + 1]) > dcut) return true;
  if (abs(d0 - depthBuf[idx - width - 1]) > dcut) return true;
  if (abs(d0 - depthBuf[idx - width]) > dcut) return true;
  if (abs(d0 - depthBuf[idx - width + 1]) > dcut) return true;
  if (abs(d0 - depthBuf[idx + width - 1]) > dcut) return true;
  if (abs(d0 - depthBuf[idx + width]) > dcut) return true;
  if (abs(d0 - depthBuf[idx + width + 1]) > dcut) return true;
  return false;
}

float round_pymol(float f)
{
  // pymol_roundf for positive values
  return float(int(f + 0.49999));
}

// ---------------------------------------------------------------------------
// ray_trace_mode outlines: the image space pass at the end of RayRender,
// split into three steps (dims.z 2, 3 and 4) that each touch one pixel.

#define R_SMALL4 0.0001

// step 2: depth gradient (dz/dx, dz/dy, |gradient|) from the traced depth.
// 'precise' keeps the compiler from fusing multiply-adds, so the edge
// thresholds see the same values as the CPU.
void outline_delta(int x, int y, int width, int height)
{
  int idx = y * width + x;
  precise float d = depthBuf[idx];
  precise float dzdx = 0.0;
  precise float dzdy = 0.0;
  bool xc = false;
  bool yc = false;
  precise float dd;
  if (x > 0) {
    dd = d - depthBuf[idx - 1];
    dzdx += dd;
    xc = true;
  }
  if (x < width - 1) {
    dd = depthBuf[idx + 1] - d;
    if (!xc || (abs(dd) > abs(dzdx)))
      dzdx = dd;
  }
  if (y > 0) {
    dd = d - depthBuf[idx - width];
    dzdy += dd;
    yc = true;
  }
  if (y < height - 1) {
    dd = depthBuf[idx + width] - d;
    if (!yc || (abs(dd) > abs(dzdy)))
      dzdy = dd;
  }
  deltaBuf[3 * idx] = dzdx;
  deltaBuf[3 * idx + 1] = dzdy;
  precise float g2 = dzdx * dzdx + dzdy * dzdy;
  deltaBuf[3 * idx + 2] = sqrt1(g2);
}

// step 3 (run three times with fog): fill empty depth pixels from their
// neighbors so the fog of an outline drawn next to an object has a depth.
void outline_fill(int x, int y, int width, int height)
{
  int idx = y * width + x;
  precise float v = depthBuf[idx];
  precise float outv = v;
  if (abs(v) < R_SMALL4) {
    precise float dep = 0.0;
    int cnt = 0;
    precise float q;
    if (x > 0) {
      q = depthBuf[idx - 1];
      if (abs(q) > R_SMALL4) { dep += q; cnt++; }
    }
    if (x < width - 1) {
      q = depthBuf[idx + 1];
      if (abs(q) > R_SMALL4) { dep += q; cnt++; }
    }
    if (y > 0) {
      q = depthBuf[idx - width];
      if (abs(q) > R_SMALL4) { dep += q; cnt++; }
    }
    if (y < height - 1) {
      q = depthBuf[idx + width];
      if (abs(q) > R_SMALL4) { dep += q; cnt++; }
    }
    outv = (cnt > 0) ? dep / float(cnt) : 0.0;
  }
  depthTmp[idx] = outv;
}

// step 4: edge test on the gradients and outline / mode 2 / mode 3 output
void outline_draw(int x, int y, int width, int height)
{
  int idx = y * width + x;
  precise float dx = deltaBuf[3 * idx];
  precise float dy = deltaBuf[3 * idx + 1];
  precise float dz = deltaBuf[3 * idx + 2];
  precise float max_slope = 0.0;
  precise float max_depth = 0.0;
  precise float min_dot = 1.0;
  precise float max_dz = 0.0;
  precise float max_pz = 0.0;
  // Out of range neighbors reuse the previous neighbor's values, like the
  // CPU loop (which carries them over from the previous pixel; those border
  // pixels are cropped by the antialias downsample).
  precise float px = 0.0, py = 0.0, pz = 0.0;
  for (int i = 0; i < 8; i++) {
    int ox = 0, oy = 0;
    bool ok = false;
    if (i == 0)      { ox = -1; oy = 0;  ok = (x > 0); }
    else if (i == 1) { ox = 1;  oy = 0;  ok = (x < width - 1); }
    else if (i == 2) { ox = 0;  oy = -1; ok = (y > 0); }
    else if (i == 3) { ox = 0;  oy = 1;  ok = (y < height - 1); }
    else if (i == 4) { ox = -1; oy = -1; ok = (x > 0) && (y > 0); }
    else if (i == 5) { ox = -1; oy = 1;  ok = (x > 0) && (y < height - 1); }
    else if (i == 6) { ox = 1;  oy = -1; ok = (y > 0) && (x < width - 1); }
    else             { ox = 1;  oy = 1;  ok = (y < height - 1) && (x < width - 1); }
    if (ok) {
      int n = idx + oy * width + ox;
      px = deltaBuf[3 * n];
      py = deltaBuf[3 * n + 1];
      pz = deltaBuf[3 * n + 2];
    }
    precise float ddx = dx - px;
    precise float ddy = dy - py;
    precise float diff = ddx * ddx + ddy * ddy;
    if (max_depth < diff)
      max_depth = diff;
    if ((dz > R_SMALL4) && (pz > R_SMALL4)) {
      precise float dot = (dx / dz) * (px / pz) + (dy / dz) * (py / pz);
      if (dot < min_dot) {
        min_dot = dot;
        max_dz = dz;
        max_pz = pz;
      }
    }
    diff = abs(dz - pz);
    if (diff > max_slope)
      max_slope = diff;
  }

  precise float slope_f = P.post0.x;
  precise float depth_f = P.post0.y;
  precise float disco_f = P.post0.z;
  precise float disco_raw = P.edge.w;
  precise float disco_f_625 = disco_raw * 0.625;
  precise float disco_f_5 = disco_raw * 0.5;
  precise float disco_f_45 = disco_raw * 0.45;
  int mode = P.post1.x;
  uint trace_word = uint(P.post1.y);
  uint background = P.words.x;

  bool edge = (max_slope > slope_f) || (max_depth > depth_f) ||
      ((min_dot < 0.08) && ((max_dz > disco_f) || (max_pz > disco_f))) ||
      ((min_dot < 0.4) && ((max_dz > disco_f_625) || (max_pz > disco_f_625))) ||
      ((min_dot < 0.25) && ((max_dz > disco_f_5) || (max_pz > disco_f_5))) ||
      ((min_dot < -0.25) && ((max_dz > disco_f_45) && (max_pz > disco_f_45)));

  if (edge) {
    if (P.post1.z != 0) {
      precise float ffact = depthBuf[idx] * P.clip.w;
      if (P.flags2.x != 0)
        ffact = (ffact - P.fog.y) * P.fog.z;
      ffact *= P.post0.w;
      ffact = clamp(ffact, 0.0, 1.0);
      float ffact1m = 1.0 - ffact;
      float fc[4];
      if (P.flags.z != 0) {
        for (int k = 0; k < 4; k++) {
          uint sh = uint(24 - 8 * k);
          fc[k] = float(byte_at(background, sh)) * ffact +
                  float(byte_at(trace_word, sh)) * ffact1m;
        }
      } else {
        // transparent background: fog goes into alpha
        fc[1] = float(byte_at(trace_word, 16u));
        fc[2] = float(byte_at(trace_word, 8u));
        fc[0] = float(byte_at(background, 24u)) * ffact +
                float(byte_at(trace_word, 24u)) * ffact1m;
        fc[3] = float(byte_at(trace_word, 0u));
      }
      uint cc[4];
      for (int k = 0; k < 4; k++)
        cc[k] = min(uint(max(fc[k], 0.0)), 255u);
      image[idx] = (cc[0] << 24) | (cc[1] << 16) | (cc[2] << 8) | cc[3];
    } else {
      image[idx] = trace_word;
    }
  } else if (mode == 2) {
    image[idx] = background;   // only draw edges
  } else if (mode == 3) {
    uint q = image[idx] & 0xC0C0C0C0u;   // quantize
    image[idx] = q | (q >> 2) | (q >> 4) | (q >> 6);
  }
}

// ---------------------------------------------------------------------------
// step 5: antialias (RayAntiThread). Folds the supersampled image (mag 2 to
// 4, with a one pixel border of the final image around it) down to the final
// size. Each output pixel reads a (mag + 2) square window that starts at
// (x * mag, y * mag), weighted like the CPU kernel: color averaged by
// weight * alpha, a plain weighted average when the window is fully
// transparent (for mag 4 without the window's last pixel, like the CPU), alpha = weighted sum >> shift. Integer math, so the result is
// bit identical to the CPU.

// The weights are computed instead of read from constant arrays: a
// dynamically indexed static array is a private array, which some drivers
// (Intel) place in scratch memory for the whole kernel, slowing every step.
// The tables they reproduce:
//   mag 2 (4 x 4): border 1, inside 13
//   mag 3 (5 x 5): border 1, inside 5, center 8
//   mag 4 (6 x 6): border 1, inside corners 5, inside edges 7, center 8
uint anti_weight(int mag, int j, int i)
{
  int n = mag + 2;
  if (i == 0 || j == 0 || i == n - 1 || j == n - 1)
    return 1u;
  if (mag == 2)
    return 13u;
  if (mag == 3)
    return (i == 2 && j == 2) ? 8u : 5u;
  int edges = ((i == 1 || i == 4) ? 1 : 0) + ((j == 1 || j == 4) ? 1 : 0);
  return (edges == 2) ? 5u : ((edges == 1) ? 7u : 8u);
}

void antialias(int x, int y, int mag)
{
  int src_w = P.dims.x;
  int out_w = src_w / mag - 2;
  int out_h = P.dims.y / mag - 2;
  if (x >= out_w || y >= out_h)
    return;

  int n = mag + 2;
  uint shift = (mag == 4) ? 7u : 6u;
  uint4 wa = uint4(0u, 0u, 0u, 0u);   // sum of c * a * w, and of a * w
  uint3 wc = uint3(0u, 0u, 0u);       // sum of c * w
  int base = (y * mag) * src_w + x * mag;
  for (int j = 0; j < n; j++) {
    for (int i = 0; i < n; i++) {
      uint p = image[base + j * src_w + i];
      uint w = anti_weight(mag, j, i);
      uint3 c = uint3(p & 0xFFu, (p >> 8) & 0xFFu, (p >> 16) & 0xFFu);
      uint a = (p >> 24) * w;
      wa += uint4(c * a, a);
      // RayAntiThread's plain average for mag 4 leaves out the last pixel
      // of the window (35 of 36 terms); kept so the output stays identical
      if (!(mag == 4 && j == 5 && i == 5))
        wc += c * w;
    }
  }
  uint3 o;
  if (wa.w != 0u)
    o = wa.xyz / wa.w;
  else
    o = wc >> shift;
  o &= 0xFFu;
  uint alpha = (wa.w >> shift) & 0xFFu;
  antiImage[y * out_w + x] = (alpha << 24) | (o.z << 16) | (o.y << 8) | o.x;
}

// One of the four oversampling offsets of the edge pass.
uint edge_sample(float px, float py, int k)
{
  float ew = P.edge.x;
  float eh = P.edge.y;
  float sx = (k < 2) ? (px + ew) : (px - ew);
  float sy = ((k & 1) == 0) ? (py + eh) : (py - eh);
  float dd;
  return shade_sample(sx, sy, 0u, dd);
}

// Average the pass 1 color of pixel idx with its four edge samples.
void edge_merge(int idx, uint w4[4])
{
  uint p0 = edging[idx];
  uint4 c = uint4(p0 & 0xFFu, (p0 >> 8) & 0xFFu, (p0 >> 16) & 0xFFu, p0 >> 24);
  uint4 avg = c;
  uint4 aavg = uint4(c.x * c.w, c.y * c.w, c.z * c.w, c.w);
  uint cnt = 1u;

  for (int k = 0; k < 4; k++) {
    uint w = w4[k];
    uint4 q = uint4(w & 0xFFu, (w >> 8) & 0xFFu, (w >> 16) & 0xFFu, w >> 24);
    avg += q;
    aavg += uint4(q.x * q.w, q.y * q.w, q.z * q.w, q.w);
    cnt++;
  }

  uint4 o;
  if (aavg.w != 0u) {
    uint c4 = aavg.w;
    o = uint4(aavg.x / c4, aavg.y / c4, aavg.z / c4, c4 / cnt);
  } else {
    o = avg / cnt;
  }
  o = min(o, uint4(255u, 255u, 255u, 255u));

  if ((P.flags.z != 0) && (o.w < 255u)) {
    float bkpart = float(255u - o.w) / 255.0;
    float ppart = 1.0 - bkpart;
    o.x = uint(round_pymol(bkpart * P.bkrd.x * 255.0 + ppart * float(o.x))) & 0xFFu;
    o.y = uint(round_pymol(bkpart * P.bkrd.y * 255.0 + ppart * float(o.y))) & 0xFFu;
    o.z = uint(round_pymol(bkpart * P.bkrd.z * 255.0 + ppart * float(o.z))) & 0xFFu;
    o.w = 255u;
  }
  image[idx] = (o.w << 24) | (o.z << 16) | (o.y << 8) | o.x;
}

// Edge list steps, over a 1D list: groups along x, 64 entries per group.
//   7: indirect dispatch sizes for steps 8 and 9 (one thread)
//   8: one oversampling ray per thread (4 per edge pixel)
//   9: merge the 4 samples of each edge pixel into the image
void edge_list_step(uint3 tid)
{
  uint i = (tid.x >> 3u) * 64u + tid.y * 8u + (tid.x & 7u);
  uint n = edgeList[0];
  if (kernel_step() == 7) {
    if (i == 0u) {
      edgeList[1] = (4u * n + 63u) / 64u;
      edgeList[2] = 1u;
      edgeList[3] = 1u;
      edgeList[4] = (n + 63u) / 64u;
      edgeList[5] = 1u;
      edgeList[6] = 1u;
    }
    return;
  }
  if (kernel_step() == 8) {
    if (i >= 4u * n)
      return;
    int idx = int(edgeList[8u + (i >> 2u)]);
    int x = idx % P.dims.x;
    int y = idx / P.dims.x;
    float px = ((float(x) + 0.5 + P.clip.z) * P.view.z) + P.view.x;
    float py = ((float(y) + 0.5 + P.clip.z) * P.view.w) + P.view.y;
    edgeSamples[i] = edge_sample(px, py, int(i & 3u));
    return;
  }
  if (i >= n)
    return;
  uint w4[4];
  for (int k = 0; k < 4; k++)
    w4[k] = edgeSamples[4u * i + uint(k)];
  edge_merge(int(edgeList[8u + i]), w4);
}

[numthreads(8, 8, 1)]
void main(uint3 tid : SV_DispatchThreadID, uint lane : SV_GroupIndex)
{
  g_lane = lane;
  int width = P.dims.x;
  int height = P.dims.y;
  int x = int(tid.x) + tile.origin.x;
  int y = int(tid.y) + tile.origin.y;
  int step = kernel_step();
  if (step == 5) {
    antialias(x, y, tile.origin.z);
    return;
  }
  if (step >= 7) {
    edge_list_step(tid);
    return;
  }
  if (x >= width || y >= height)
    return;

  int idx = y * width + x;
  if (step == 2) {
    outline_delta(x, y, width, height);
    return;
  }
  if (step == 3) {
    outline_fill(x, y, width, height);
    return;
  }
  if (step == 4) {
    outline_draw(x, y, width, height);
    return;
  }
  bool inBox = (x >= P.box.x) && (x < P.box.y) && (y >= P.box.z) && (y < P.box.w);

  float px = ((float(x) + 0.5 + P.clip.z) * P.view.z) + P.view.x;
  float py = ((float(y) + 0.5 + P.clip.z) * P.view.w) + P.view.y;

  if (step == 0) {
    // pass 1: one sample per pixel
    float d = 0.0;
    uint word = P.words.x;
    if (inBox)
      word = shade_sample(px, py, P.words.x, d);
    image[idx] = word;
    depthBuf[idx] = d;
    return;
  }

  // pass 2: edge oversampling (ray_oversample_cutoff)
  if (!inBox)
    return;
  if (!(x > 0 && y > 0 && x < width - 1 && y < height - 1))
    return;
  if (!find_edge(idx, width, P.flags2.w, P.words.x))
    return;
  if (step == 6) {
    // edge list: record the pixel, the samples run in steps 7 and 8
    uint slot;
    InterlockedAdd(edgeList[0], 1u, slot);
    edgeList[8u + slot] = uint(idx);
    return;
  }

  uint w4[4];
  for (int k = 0; k < 4; k++)
    w4[k] = edge_sample(px, py, k);
  edge_merge(idx, w4);
}

