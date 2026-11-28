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
  // triangle:  c = edge 2 (v2 - v0), valid (det not ~0)
  float4 c;
  // x = type, y = shading id, z = cull flag, w = unused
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
  float4 n0;      // triangle vertex normals
  float4 n1;
  float4 n2;
  float4 v1;      // triangle vertices 1 and 2 (vertex 0 is in GPrim.a)
  float4 v2;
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
  int4   flags2;    // fog_range_flag, unused, can_hit (max_pass > 0), edge cutoff
  int4   flags3;    // perspective, spec_local, n_lights, spec_count
  uint4  words;     // background, fore_mask, unused, unused
  float4 view;      // vol0, vol2, invWdthRange, invHgtRange
  float4 clip;      // front, back, border_offset, invFrontMinusBack
  float4 fudge;     // fudge0, fudge1, shadow_fudge, project_triangle
  float4 shade0;    // ambient, direct, lreflect, direct_shade
  float4 shade1;    // power, reflect_power, legacy, ray_scatter
  float4 shade2;    // spec_reflect, spec_power, spec_direct, spec_direct_power
  float4 fog;       // fog, fog_start, inv1minusFogStart, unused
  float4 bkrd;      // background rgb in 0..1 (gamma adjusted), unused
  float4 edge;      // edge_width, edge_height, unused, unused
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

bool intersect_prim(GPrim pr, float3 base, bool primary, float fudge0, float fudge1,
                    out float dist, out float tri1, out float tri2,
                    out float3 sph)
{
  dist = 0.0;
  tri1 = 0.0;
  tri2 = 0.0;
  sph = pr.a.xyz;
  uint type = pr.d.x;
  float radius = pr.a.w;

  if (type == PRIM_TRIANGLE) {
    if (primary && pr.d.z != 0u)
      return false;            // back face culled (primary rays only)
    if (pr.c.w == 0.0)
      return false;            // degenerate in projection
    float tvec0 = base.x - pr.a.x;
    float tvec1 = base.y - pr.a.y;
    float invdet = pr.b.w;
    float t1 = (tvec0 * pr.c.y - tvec1 * pr.c.x) * invdet;
    float t2 = -(tvec0 * pr.b.y - tvec1 * pr.b.x) * invdet;
    if ((t1 < fudge0) || (t2 < fudge0) || (t1 > fudge1) || ((t1 + t2) > fudge1))
      return false;
    dist = base.z - (t1 * pr.b.z) - (t2 * pr.c.z) - pr.a.z;
    tri1 = t1;
    tri2 = t2;
    return true;
  }

  float3 center = pr.a.xyz;
  float r2 = radius * radius;
  float asum = 0.0;

  if (type == PRIM_CYLINDER) {
    if (!zline_to_sphere_capped(base, pr.a.xyz, pr.b.xyz, radius, pr.b.w,
                                pr.c.xy, int(pr.c.z), int(pr.c.w), center, asum))
      return false;
  } else if (type == PRIM_SAUSAGE) {
    if (!zline_to_sphere(base, pr.a.xyz, pr.b.xyz, radius, pr.b.w, pr.c.xy,
                         center, asum))
      return false;
  }

  float alongSq;
  float oppSq = zline_clip_point(base, center, alongSq, radius);
  if (!(oppSq <= r2))
    return false;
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

  if (type == PRIM_TRIANGLE) {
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

  float3 center = pr.a.xyz;
  float asum = 0.0;
  if (type == PRIM_CYLINDER) {
    if (!line_to_sphere_capped(base, ray, pr.a.xyz, pr.b.xyz, radius, pr.b.w,
                               int(pr.c.z), int(pr.c.w), center, asum))
      return false;
  } else if (type == PRIM_SAUSAGE) {
    if (!line_to_sphere(base, ray, pr.a.xyz, pr.b.xyz, radius, pr.b.w, center, asum))
      return false;
  }
  if (!line_clip_point(base, ray, center, radius, radius * radius, dist))
    return false;
  sph = center;
  if (type != PRIM_SPHERE && pr.b.w > kR_SMALL4)
    tri1 = asum / pr.b.w;
  return true;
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

Hit trace_primary_ortho(float3 base)
{
  Hit h;
  h.index = -1;
  h.dist = FLT_BIG;
  h.tri1 = 0.0;
  h.tri2 = 0.0;
  h.sph = float3(0.0, 0.0, 0.0);

  float front = P.clip.x;
  float back = P.clip.y;

  // The BVH builder limits depth to 48, so the stack never exceeds 49.
  uint stack[64];
  int sp = 0;
  stack[sp++] = 0u;

  while (sp > 0) {
    GNode node = camNodes[stack[--sp]];
    if (base.x < node.bmin.x || base.x > node.bmax.x ||
        base.y < node.bmin.y || base.y > node.bmax.y)
      continue;
    // dist range covered by the node
    float dnear = base.z - node.bmax.z;
    float dfar = base.z - node.bmin.z;
    if (dnear > h.dist || dfar < front || dnear > back)
      continue;

    uint first = asuint(node.bmin.w);
    uint count = asuint(node.bmax.w);
    if (count == 0u) {
      // inner node: push the farther child first so the nearer pops first
      uint l = first;
      uint r = first + 1u;
      if (camNodes[l].bmax.z >= camNodes[r].bmax.z) {
        stack[sp++] = r;
        stack[sp++] = l;
      } else {
        stack[sp++] = l;
        stack[sp++] = r;
      }
      continue;
    }

    for (uint k = 0u; k < count; k++) {
      GPrim pr = camPrims[first + k];
      float dist, t1, t2;
      float3 sph;
      if (!intersect_prim(pr, base, true, P.fudge.x, P.fudge.y, dist, t1, t2, sph))
        continue;
      if ((dist < h.dist) && (dist >= front) && (dist <= back)) {
        h.index = int(first + k);
        h.dist = dist;
        h.tri1 = t1;
        h.tri2 = t2;
        h.sph = sph;
      }
    }
  }
  return h;
}

// Perspective: base on the front plane, unit direction 'ray', hits accepted
// for 0 <= dist <= back_dist (BasisHitPerspective).
Hit trace_primary_persp(float3 base, float3 ray, float back_dist)
{
  Hit h;
  h.index = -1;
  h.dist = FLT_BIG;
  h.tri1 = 0.0;
  h.tri2 = 0.0;
  h.sph = float3(0.0, 0.0, 0.0);

  float3 inv = float3(1.0 / ray.x, 1.0 / ray.y, 1.0 / ray.z);

  uint stack[64];
  int sp = 0;
  stack[sp++] = 0u;

  while (sp > 0) {
    GNode node = camNodes[stack[--sp]];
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
        if (tr != FLT_BIG) stack[sp++] = r;
        if (tl != FLT_BIG) stack[sp++] = l;
      } else {
        if (tl != FLT_BIG) stack[sp++] = l;
        if (tr != FLT_BIG) stack[sp++] = r;
      }
      continue;
    }

    for (uint k = 0u; k < count; k++) {
      GPrim pr = camPrims[first + k];
      float dist, t1, t2;
      float3 sph;
      if (!intersect_prim_ray(pr, base, ray, P.fudge.x, P.fudge.y, dist, t1, t2, sph))
        continue;
      if ((dist < h.dist) && (dist >= 0.0) && (dist <= back_dist)) {
        h.index = int(first + k);
        h.dist = dist;
        h.tri1 = t1;
        h.tri2 = t2;
        h.sph = sph;
      }
    }
  }
  return h;
}

// Any opaque hit along -Z in a light's space, excluding one shading id.
// Node and prim indices in a light's tree are relative to its offsets.
bool trace_shadow(float3 base, uint exclude, uint node0, uint prim0)
{
  uint stack[64];
  int sp = 0;
  stack[sp++] = 0u;

  while (sp > 0) {
    GNode node = lightNodes[node0 + stack[--sp]];
    if (base.x < node.bmin.x || base.x > node.bmax.x ||
        base.y < node.bmin.y || base.y > node.bmax.y)
      continue;
    if (base.z - node.bmin.z <= -kR_SMALL4)
      continue;                // everything is behind the ray origin

    uint first = asuint(node.bmin.w);
    uint count = asuint(node.bmax.w);
    if (count == 0u) {
      stack[sp++] = first + 1u;
      stack[sp++] = first;
      continue;
    }

    for (uint k = 0u; k < count; k++) {
      GPrim pr = lightPrims[prim0 + first + k];
      if (pr.d.y == exclude)
        continue;
      float dist, t1, t2;
      float3 sph;
      if (!intersect_prim(pr, base, false, P.fudge.x, P.fudge.y, dist, t1, t2, sph))
        continue;
      if (dist > -kR_SMALL4)
        return true;
    }
  }
  return false;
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

// Trace and shade one sample. Returns the packed pixel. 'missWord' is what
// a miss produces (background for the main pass, 0 for edge samples).
uint shade_sample(float bx, float by, uint missWord, out float depthOut)
{
  depthOut = 0.0;
  if (P.flags2.z == 0)
    return missWord;

  bool persp = (P.flags3.x != 0);
  float front = P.clip.x;
  float3 base;
  float3 ray;
  Hit h;
  if (persp) {
    // eye at the origin, rays start on the front plane
    base = float3(bx, by, -front);
    ray = normalize_safe(base);
    float back_dist = -(P.clip.y + base.z) / ray.z;
    h = trace_primary_persp(base, ray, back_dist);
  } else {
    base = float3(bx, by, 0.0);
    ray = float3(0.0, 0.0, -1.0);
    h = trace_primary_ortho(base);
  }
  if (h.index < 0)
    return missWord;

  GPrim pr = camPrims[h.index];
  uint sid = pr.d.y;
  GShade s = shades[sid];
  uint type = pr.d.x;

  bool no_lighting = (s.c1.w != 0.0);
  int n_basis = no_lighting ? 0 : P.dims.w;
  bool opaque = (P.flags.z != 0);

  float3 impact = base + ray * h.dist;
  if (!persp)
    impact = float3(base.x, base.y, base.z - h.dist);
  float3 sn;
  float3 fc;
  float flat_dotgle;

  if (type == PRIM_TRIANGLE) {
    float w2 = 1.0 - (h.tri1 + h.tri2);
    fc = (s.c2.xyz * h.tri1) + (s.c3.xyz * h.tri2) + (s.c1.xyz * w2);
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
    flat_dotgle = persp ? -dot(ray, s.nf.xyz) : s.nf.z;
  } else {
    sn = normalize_safe(impact - h.sph);
    if (type == PRIM_SPHERE)
      fc = s.c1.xyz;
    else
      fc = (s.c1.xyz * (1.0 - h.tri1)) + (s.c2.xyz * h.tri1);
    flat_dotgle = persp ? -dot(ray, sn) : sn.z;
  }

  // RayReflectAndTexture: dotgle = dot(dir, normal); the tracer negates it
  float dotgle = persp ? -dot(ray, sn) : sn.z;
  if ((flat_dotgle < 0.0) && (P.flags.y != 0)) {
    dotgle = -dotgle;
    sn = -sn;
  }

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
  if (n_basis < 3) {
    reflect_cmp = direct_cmp;
  } else {
    int n_lights = P.flags3.z;
    for (int li = 0; li < n_lights; li++) {
      GLight L = lights[li];
      lit = 1.0;
      if (P.flags.x != 0 && L.off.z != 0u) {
        float3 sbase = mul_light(L, impact);
        sbase.z -= P.fudge.z;
        if (trace_shadow(sbase, sid, L.off.x, L.off.y))
          lit = 0.0;             // pow(trans = 0, 0.5)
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
          excess += pow(ds, P.shade2.y) * P.shade2.x * lit;
        }
      }
    }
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

  if ((n_basis != 0) && (P.flags.w != 0)) {
    float ffact = persp ? (front + impact.z) * P.clip.w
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
      outc.w = ffact1m;          // * (1 - trans), trans is 0 here
    }
  }

  depthOut = front + impact.z;
  return pack_rgba(outc, opaque);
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

[numthreads(8, 8, 1)]
void main(uint3 tid : SV_DispatchThreadID)
{
  int width = P.dims.x;
  int height = P.dims.y;
  int x = int(tid.x);
  int y = int(tid.y);
  if (x >= width || y >= height)
    return;

  int idx = y * width + x;
  bool inBox = (x >= P.box.x) && (x < P.box.y) && (y >= P.box.z) && (y < P.box.w);

  float px = ((float(x) + 0.5 + P.clip.z) * P.view.z) + P.view.x;
  float py = ((float(y) + 0.5 + P.clip.z) * P.view.w) + P.view.y;

  if (P.dims.z == 0) {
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

  uint p0 = edging[idx];
  uint4 c = uint4(p0 & 0xFFu, (p0 >> 8) & 0xFFu, (p0 >> 16) & 0xFFu, p0 >> 24);
  uint4 avg = c;
  uint4 aavg = uint4(c.x * c.w, c.y * c.w, c.z * c.w, c.w);
  uint cnt = 1u;

  float ew = P.edge.x;
  float eh = P.edge.y;
  for (int k = 0; k < 4; k++) {
    float sx = (k < 2) ? (px + ew) : (px - ew);
    float sy = ((k & 1) == 0) ? (py + eh) : (py - eh);
    float dd;
    uint w = shade_sample(sx, sy, 0u, dd);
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
