/*
 * GPU ray tracing for PyMOL (first milestone): feature checks, scene
 * packing, BVH build and kernel parameters. See RayGPU.h.
 */

#include "os_python.h"
#include "os_predef.h"
#include "os_std.h"

#include "RayGPU.h"

#include "Base.h"
#include "Basis.h"
#include "Color.h"
#include "Feedback.h"
#include "Ray.h"
#include "Scene.h"
#include "Setting.h"
#include "Util.h"
#include "Vector.h"

#include <algorithm>
#include <cmath>
#include <cstring>

#ifndef _PYMOL_RAY_GPU

bool RayGPURender(CRay* I, const RayGPURenderArgs&)
{
  static bool warned = false;
  if (!warned) {
    warned = true;
    PRINTFB(I->G, FB_Ray, FB_Warnings)
      " Ray-Warning: ray_gpu is set, but this PyMOL was built without GPU ray\n"
      " tracing support. Using the CPU ray tracer.\n" ENDFB(I->G);
  }
  return false;
}

std::string RayGPUDeviceName()
{
  return {};
}

#else

namespace raygpu
{

static uint32_t f2u(float f)
{
  uint32_t u;
  memcpy(&u, &f, 4);
  return u;
}

static float u2f(uint32_t u)
{
  float f;
  memcpy(&f, &u, 4);
  return f;
}

/* ---------------------------------------------------------------------- */
/* BVH: binned SAH over primitive boxes, built on the CPU. */

void BuildBVH(const std::vector<AABB>& boxes, std::vector<GNode>& nodes,
    std::vector<uint32_t>& order, int max_leaf, int max_depth)
{
  const uint32_t n = (uint32_t) boxes.size();
  order.resize(n);
  for (uint32_t i = 0; i < n; ++i)
    order[i] = i;

  std::vector<float> cen(3 * (size_t) n);
  for (uint32_t i = 0; i < n; ++i)
    for (int k = 0; k < 3; ++k)
      cen[3 * i + k] = 0.5F * (boxes[i].lo[k] + boxes[i].hi[k]);

  nodes.clear();
  nodes.reserve(n ? 2 * (size_t) n : 1);
  nodes.push_back(GNode{});

  struct Task {
    uint32_t node, begin, end;
    int depth;
  };
  std::vector<Task> stack;
  stack.push_back({0, 0, n, 0});

  constexpr int NBIN = 16;

  while (!stack.empty()) {
    Task t = stack.back();
    stack.pop_back();

    float lo[3] = {FLT_MAX, FLT_MAX, FLT_MAX};
    float hi[3] = {-FLT_MAX, -FLT_MAX, -FLT_MAX};
    float clo[3] = {FLT_MAX, FLT_MAX, FLT_MAX};
    float chi[3] = {-FLT_MAX, -FLT_MAX, -FLT_MAX};
    for (uint32_t i = t.begin; i < t.end; ++i) {
      const AABB& b = boxes[order[i]];
      const float* c = &cen[3 * order[i]];
      for (int k = 0; k < 3; ++k) {
        lo[k] = std::min(lo[k], b.lo[k]);
        hi[k] = std::max(hi[k], b.hi[k]);
        clo[k] = std::min(clo[k], c[k]);
        chi[k] = std::max(chi[k], c[k]);
      }
    }

    GNode& node = nodes[t.node];
    for (int k = 0; k < 3; ++k) {
      node.bmin[k] = lo[k];
      node.bmax[k] = hi[k];
    }

    const uint32_t count = t.end - t.begin;
    auto make_leaf = [&]() {
      GNode& nd = nodes[t.node];
      nd.bmin[3] = u2f(t.begin);
      nd.bmax[3] = u2f(count);
    };

    if ((int) count <= max_leaf || t.depth >= max_depth) {
      make_leaf();
      continue;
    }

    int axis = 0;
    float ext[3] = {chi[0] - clo[0], chi[1] - clo[1], chi[2] - clo[2]};
    if (ext[1] > ext[axis])
      axis = 1;
    if (ext[2] > ext[axis])
      axis = 2;

    uint32_t mid = t.begin;

    if (ext[axis] > 0.0F) {
      /* binned SAH */
      struct Bin {
        float lo[3] = {FLT_MAX, FLT_MAX, FLT_MAX};
        float hi[3] = {-FLT_MAX, -FLT_MAX, -FLT_MAX};
        uint32_t n = 0;
      } bins[NBIN];
      const float scale = NBIN / ext[axis];
      auto bin_of = [&](uint32_t prim) {
        int b = (int) ((cen[3 * prim + axis] - clo[axis]) * scale);
        return std::min(std::max(b, 0), NBIN - 1);
      };
      for (uint32_t i = t.begin; i < t.end; ++i) {
        Bin& bn = bins[bin_of(order[i])];
        const AABB& b = boxes[order[i]];
        for (int k = 0; k < 3; ++k) {
          bn.lo[k] = std::min(bn.lo[k], b.lo[k]);
          bn.hi[k] = std::max(bn.hi[k], b.hi[k]);
        }
        bn.n++;
      }
      auto area = [](const float* l, const float* h) {
        float dx = h[0] - l[0], dy = h[1] - l[1], dz = h[2] - l[2];
        if (dx < 0.0F)
          return 0.0F;
        return dx * dy + dy * dz + dz * dx;
      };
      float left_area[NBIN];
      uint32_t left_n[NBIN];
      {
        float l[3] = {FLT_MAX, FLT_MAX, FLT_MAX};
        float h[3] = {-FLT_MAX, -FLT_MAX, -FLT_MAX};
        uint32_t c = 0;
        for (int i = 0; i < NBIN; ++i) {
          for (int k = 0; k < 3; ++k) {
            l[k] = std::min(l[k], bins[i].lo[k]);
            h[k] = std::max(h[k], bins[i].hi[k]);
          }
          c += bins[i].n;
          left_area[i] = area(l, h);
          left_n[i] = c;
        }
      }
      float best_cost = FLT_MAX;
      int best_split = -1;
      {
        float l[3] = {FLT_MAX, FLT_MAX, FLT_MAX};
        float h[3] = {-FLT_MAX, -FLT_MAX, -FLT_MAX};
        uint32_t c = 0;
        for (int i = NBIN - 1; i > 0; --i) {
          for (int k = 0; k < 3; ++k) {
            l[k] = std::min(l[k], bins[i].lo[k]);
            h[k] = std::max(h[k], bins[i].hi[k]);
          }
          c += bins[i].n;
          /* split puts bins [0, i) left and [i, NBIN) right */
          float cost = left_area[i - 1] * left_n[i - 1] + area(l, h) * c;
          if (left_n[i - 1] && c && cost < best_cost) {
            best_cost = cost;
            best_split = i;
          }
        }
      }
      if (best_split > 0) {
        auto it = std::partition(order.begin() + t.begin, order.begin() + t.end,
            [&](uint32_t prim) { return bin_of(prim) < best_split; });
        mid = (uint32_t) (it - order.begin());
      }
    }

    if (mid == t.begin || mid == t.end) {
      /* degenerate centroids: split the range in half */
      mid = t.begin + count / 2;
      std::nth_element(order.begin() + t.begin, order.begin() + mid,
          order.begin() + t.end, [&](uint32_t a, uint32_t b) {
            return cen[3 * a + axis] < cen[3 * b + axis];
          });
    }

    uint32_t left = (uint32_t) nodes.size();
    nodes.push_back(GNode{});
    nodes.push_back(GNode{});
    GNode& nd = nodes[t.node]; /* re-fetch, push_back may reallocate */
    nd.bmin[3] = u2f(left);
    nd.bmax[3] = u2f(0);
    stack.push_back({left + 1, mid, t.end, t.depth + 1});
    stack.push_back({left, t.begin, mid, t.depth + 1});
  }
}

/* ---------------------------------------------------------------------- */
/* Scene packing */

static void set4(float* dst, const float* v3, float w)
{
  dst[0] = v3[0];
  dst[1] = v3[1];
  dst[2] = v3[2];
  dst[3] = w;
}

static void box_point(AABB& b, const float* p, float pad)
{
  for (int k = 0; k < 3; ++k) {
    b.lo[k] = std::min(b.lo[k], p[k] - pad);
    b.hi[k] = std::max(b.hi[k], p[k] + pad);
  }
}

/*
 * Pack every primitive of one basis (camera or light space) into GPU records
 * and boxes. Returns false on a primitive type the kernel does not know.
 */
static bool PackBasis(CRay* I, const CBasis* B, bool camera,
    std::vector<GPrim>& prims, std::vector<AABB>& boxes)
{
  const int n = I->NPrimitive;
  prims.resize(n);
  boxes.resize(n);
  for (int a = 0; a < n; ++a) {
    const CPrimitive* prm = I->Primitive + a;
    const int vert = prm->vert;
    const float* v = B->Vertex + 3 * vert;
    const int ni = B->Vert2Normal[vert];
    const float* nrm = B->Normal + 3 * ni;
    const float* pre = B->Precomp + 3 * ni;
    GPrim& g = prims[a];
    memset(&g, 0, sizeof(g));
    AABB& bx = boxes[a];
    for (int k = 0; k < 3; ++k) {
      bx.lo[k] = FLT_MAX;
      bx.hi[k] = -FLT_MAX;
    }
    g.d[1] = (uint32_t) a;

    switch (prm->type) {
    case cPrimSphere: {
      const float r = B->Radius[vert];
      g.d[0] = cPrimSphere;
      set4(g.a, v, r);
      box_point(bx, v, r);
      break;
    }
    case cPrimCylinder:
    case cPrimSausage: {
      const float r = B->Radius[vert];
      float end[3];
      g.d[0] = prm->type;
      set4(g.a, v, r);
      set4(g.b, nrm, prm->l1);
      g.c[0] = pre[0];
      g.c[1] = pre[1];
      g.c[2] = (float) (int) prm->cap1;
      g.c[3] = (float) (int) prm->cap2;
      end[0] = v[0] + nrm[0] * prm->l1;
      end[1] = v[1] + nrm[1] * prm->l1;
      end[2] = v[2] + nrm[2] * prm->l1;
      /* Flat caps place their stand-in sphere up to one radius beyond the
       * segment end, so pad by two radii to keep it inside the box. */
      const float pad = (prm->type == cPrimCylinder) ? 2.0F * r : r;
      box_point(bx, v, pad);
      box_point(bx, end, pad);
      break;
    }
    case cPrimTriangle: {
      g.d[0] = cPrimTriangle;
      g.d[2] = camera ? (uint32_t) (prm->cull != 0) : 0u;
      set4(g.a, v, 0.0F);
      /* pre: [0..2] = v1 - v0, [3..5] = v2 - v0, [6] = valid, [7] = 1/det */
      g.b[0] = pre[0];
      g.b[1] = pre[1];
      g.b[2] = pre[2];
      g.b[3] = pre[6] ? pre[7] : 0.0F;
      g.c[0] = pre[3];
      g.c[1] = pre[4];
      g.c[2] = pre[5];
      g.c[3] = pre[6];
      float ext = 0.0F;
      for (int k = 0; k < 3; ++k)
        ext = std::max(ext, std::max(fabsf(pre[k]), fabsf(pre[3 + k])));
      const float pad = 1e-5F + ext * 1e-4F;
      box_point(bx, v, pad);
      box_point(bx, v + 3, pad);
      box_point(bx, v + 6, pad);
      break;
    }
    default:
      return false;
    }
  }
  return true;
}

static void PackShades(CRay* I, std::vector<GShade>& shades)
{
  const CBasis* B = I->Basis + 1;
  const int n = I->NPrimitive;
  shades.resize(n);
  for (int a = 0; a < n; ++a) {
    const CPrimitive* prm = I->Primitive + a;
    GShade& s = shades[a];
    memset(&s, 0, sizeof(s));
    set4(s.c1, prm->c1, prm->no_lighting ? 1.0F : 0.0F);
    set4(s.c2, prm->c2, 0.0F);
    set4(s.c3, prm->c3, 0.0F);
    if (prm->type == cPrimTriangle) {
      const int vert = prm->vert;
      const float* v = B->Vertex + 3 * vert;
      const float* nrm = B->Normal + 3 * B->Vert2Normal[vert];
      set4(s.nf, nrm, 0.0F);
      set4(s.n0, nrm + 3, 0.0F);
      set4(s.n1, nrm + 6, 0.0F);
      set4(s.n2, nrm + 9, 0.0F);
      set4(s.v1, v + 3, 0.0F);
      set4(s.v2, v + 6, 0.0F);
    }
  }
}

static void BuildTree(const std::vector<GPrim>& in, const std::vector<AABB>& boxes,
    std::vector<GPrim>& out, std::vector<GNode>& nodes)
{
  std::vector<uint32_t> order;
  BuildBVH(boxes, nodes, order);
  out.resize(in.size());
  for (size_t i = 0; i < order.size(); ++i)
    out[i] = in[order[i]];
}

/* ---------------------------------------------------------------------- */
/* Feature check: everything the kernel does not reproduce goes to the CPU. */

static const char* Unsupported(CRay* I, const RayGPURenderArgs& args)
{
  PyMOLGlobals* G = I->G;
  if (args.perspective)
    return "perspective camera (set ray_orthoscopic or orthoscopic)";
  if (args.ray_trace_mode)
    return "ray_trace_mode outlines";
  if (args.n_light > 2)
    return "more than one directional light (light_count > 2)";
  if (I->BigEndian)
    return "big endian host";
  if (I->bkgrd_data || args.bkrd_is_gradient)
    return "gradient or image background";
  if (I->CheckInterior)
    return "interior checking";
  if (SettingGetGlobal_i(G, cSetting_ray_interior_color) != -1)
    return "ray_interior_color";
  if (SettingGetGlobal_i(G, cSetting_chromadepth))
    return "chromadepth";
  if (SettingGetGlobal_i(G, cSetting_ray_blend_colors))
    return "ray_blend_colors";
  if (SettingGetGlobal_b(G, cSetting_ray_volume))
    return "ray_volume";
  if (SettingGetGlobal_f(G, cSetting_ray_shadow_decay_factor) != 0.0F)
    return "ray_shadow_decay_factor";
  if (SettingGetGlobal_b(G, cSetting_ray_clip_shadows))
    return "ray_clip_shadows";
  if (SettingGetGlobal_i(G, cSetting_ray_max_passes) < 1)
    return "ray_max_passes < 1";

  for (int a = 0; a < I->NPrimitive; ++a) {
    const CPrimitive* prm = I->Primitive + a;
    switch (prm->type) {
    case cPrimSphere:
    case cPrimCylinder:
    case cPrimSausage:
    case cPrimTriangle:
      break;
    case cPrimCharacter:
      return "labels";
    case cPrimEllipsoid:
      return "ellipsoids";
    case cPrimCone:
      return "cones";
    default:
      return "unknown primitive";
    }
    if (prm->trans != 0.0F)
      return "transparency";
    if (prm->type == cPrimTriangle &&
        (prm->tr[0] != 0.0F || prm->tr[1] != 0.0F || prm->tr[2] != 0.0F))
      return "transparency";
    if (prm->wobble)
      return "ray_texture";
    if (prm->ramped)
      return "color ramps";
    if (prm->c1[0] <= (float) cColorExtCutoff ||
        prm->c2[0] <= (float) cColorExtCutoff ||
        (prm->type == cPrimTriangle && prm->c3[0] <= (float) cColorExtCutoff))
      return "color ramps";
  }
  return nullptr;
}

/* ---------------------------------------------------------------------- */
/* Kernel parameters: mirrors the setup at the top of RayTraceThread. */

static void FillParams(CRay* I, const RayGPURenderArgs& args, GParams& P)
{
  PyMOLGlobals* G = I->G;
  memset(&P, 0, sizeof(P));

  const int width = (int) args.width;
  const int height = (int) args.height;
  const int border = args.mag - 1;

  /* lighting, as in RayTraceThread */
  float ray_scatter = SettingGetGlobal_f(G, cSetting_ray_scatter);
  const float legacy = SettingGetGlobal_f(G, cSetting_ray_legacy_lighting);
  int spec_count = SettingGetGlobal_i(G, cSetting_spec_count);
  if (spec_count < 0)
    spec_count = SettingGetGlobal_i(G, cSetting_light_count);

  float ambient = args.ambient;
  float lreflect;
  {
    float reflect_scale = SceneGetReflectScaleValue(G, 10);
    lreflect = reflect_scale *
               (SettingGetGlobal_f(G, cSetting_reflect) - ray_scatter);
    if (lreflect < 0.0F)
      lreflect = 0.0F;
    ray_scatter = ray_scatter * reflect_scale;
  }
  float direct = SettingGetGlobal_f(G, cSetting_direct);
  ambient *= (1.0F - legacy) + (legacy * (0.22F / 0.12F));
  lreflect *= (1.0F - legacy) + (legacy * (0.72F / 0.45F));
  direct *= (1.0F - legacy) + (legacy * (0.24F / 0.45F));

  float spec_reflect, spec_power, spec_direct, spec_direct_power;
  SceneGetAdjustedLightValues(
      G, &spec_reflect, &spec_power, &spec_direct, &spec_direct_power, 10);

  int two_sided = SettingGetGlobal_i(G, cSetting_two_sided_lighting);
  if (two_sided < 0)
    two_sided = SettingGetGlobal_i(G, cSetting_surface_cavity_mode) ? 1 : 0;
  if (SettingGetGlobal_i(G, cSetting_transparency_mode) == 1)
    two_sided = 1;

  int opaque_back = SettingGetGlobal_i(G, cSetting_ray_opaque_background);
  if (opaque_back < 0)
    opaque_back = SettingGetGlobal_i(G, cSetting_opaque_background);

  /* fog / depth cue */
  int fog_flag = 0, fog_range_flag = 0;
  float fog_start = 0.0F, inv1minus_fog_start = 1.0F;
  float fog = SettingGetGlobal_f(G, cSetting_ray_trace_fog);
  if (fog < 0.0F) {
    if (SettingGetGlobal_b(G, cSetting_depth_cue))
      fog = SettingGetGlobal_f(G, cSetting_fog);
    else
      fog = 0.0F;
  }
  if (fog != 0.0F) {
    fog_flag = 1;
    fog_start = SettingGetGlobal_f(G, cSetting_ray_trace_fog_start);
    if (fog_start < 0.0F)
      fog_start = SettingGetGlobal_f(G, cSetting_fog_start);
    if (fog_start > 1.0F)
      fog_start = 1.0F;
    if (fabsf(fog_start) > R_SMALL4) {
      fog_range_flag = 1;
      if (fabsf(fog_start - 1.0F) < R_SMALL4)
        fog_flag = 0;
    }
    inv1minus_fog_start = 1.0F / (1.0F - fog_start);
  }

  /* pixel to camera space mapping (orthoscopic) */
  float invHgt, invWdth;
  if (border) {
    invHgt = 1.0F / (float) (height - (3.0F + border));
    invWdth = 1.0F / (float) (width - (3.0F + border));
  } else {
    invHgt = 1.0F / (float) height;
    invWdth = 1.0F / (float) width;
  }
  const float invWdthRange = invWdth * I->Range[0];
  const float invHgtRange = invHgt * I->Range[1];
  const float border_offset = border ? (-1.50F + border / 2.0F) : 0.0F;

  /* active pixel box, as in RayRender */
  int x_start = (int) ((width * (I->min_box[0] - I->Volume[0])) / I->Range[0]) - 2;
  int x_stop = (int) ((width * (I->max_box[0] - I->Volume[0])) / I->Range[0]) + 2;
  int y_stop = (int) ((height * (I->max_box[1] - I->Volume[2])) / I->Range[1]) + 2;
  int y_start = (int) ((height * (I->min_box[1] - I->Volume[2])) / I->Range[1]) - 2;
  x_start = std::max(x_start, 0);
  y_start = std::max(y_start, 0);
  x_stop = std::min(x_stop, width);
  y_stop = std::min(y_stop, height);

  const int n_basis = I->NBasis;
  const int shadows = SettingGetGlobal_i(G, cSetting_ray_shadows);

  P.dims[0] = width;
  P.dims[1] = height;
  P.dims[2] = 0;
  P.dims[3] = n_basis;
  P.box[0] = x_start;
  P.box[1] = x_stop;
  P.box[2] = y_start;
  P.box[3] = y_stop;
  P.flags[0] = (shadows && n_basis > 2) ? 1 : 0;
  P.flags[1] = two_sided ? 1 : 0;
  P.flags[2] = opaque_back ? 1 : 0;
  P.flags[3] = fog_flag;
  P.flags2[0] = fog_range_flag;
  P.flags2[1] = (2 < spec_count + 2) ? 1 : 0;
  P.flags2[2] = SettingGetGlobal_i(G, cSetting_ray_max_passes) > 0 ? 1 : 0;
  P.flags2[3] = args.oversample_cutoff;
  P.words[0] = args.background;
  P.words[1] = args.fore_mask;
  P.view[0] = I->Volume[0];
  P.view[1] = I->Volume[2];
  P.view[2] = invWdthRange;
  P.view[3] = invHgtRange;
  P.clip[0] = args.front;
  P.clip[1] = args.back;
  P.clip[2] = border_offset;
  P.clip[3] = 1.0F / (args.front - args.back);
  {
    const float fudge = SettingGetGlobal_f(G, cSetting_ray_triangle_fudge);
    P.fudge[0] = 0.0F - fudge;
    P.fudge[1] = 1.0F + fudge;
  }
  P.fudge[2] = SettingGetGlobal_f(G, cSetting_ray_shadow_fudge);
  P.fudge[3] = SettingGetGlobal_f(G, cSetting_ray_improve_shadows);
  if (n_basis > 2) {
    const CBasis* L = I->Basis + 2;
    set4(P.light, L->LightNormal, 0.0F);
    set4(P.spec, L->SpecNormal, 0.0F);
    set4(P.lm0, L->Matrix[0], 0.0F);
    set4(P.lm1, L->Matrix[1], 0.0F);
    set4(P.lm2, L->Matrix[2], 0.0F);
  }
  P.shade0[0] = ambient;
  P.shade0[1] = direct;
  P.shade0[2] = lreflect;
  P.shade0[3] = SettingGetGlobal_f(G, cSetting_ray_direct_shade);
  P.shade1[0] = SettingGetGlobal_f(G, cSetting_power);
  P.shade1[1] = SettingGetGlobal_f(G, cSetting_reflect_power);
  P.shade1[2] = legacy;
  P.shade1[3] = ray_scatter;
  P.shade2[0] = spec_reflect;
  P.shade2[1] = spec_power;
  P.shade2[2] = spec_direct;
  P.shade2[3] = spec_direct_power;
  P.fog[0] = fog;
  P.fog[1] = fog_start;
  P.fog[2] = inv1minus_fog_start;
  set4(P.bkrd, args.bkrd_top, 0.0F);
  P.edge[0] = 0.35356F * invWdthRange;
  P.edge[1] = 0.35356F * invHgtRange;
}

} // namespace raygpu

static std::string s_device_name;

std::string RayGPUDeviceName()
{
  return s_device_name;
}

bool RayGPURender(CRay* I, const RayGPURenderArgs& args)
{
  using namespace raygpu;
  PyMOLGlobals* G = I->G;

  if (!I->NPrimitive || !args.width || !args.height)
    return false;

  if (const char* why = Unsupported(I, args)) {
    PRINTFB(G, FB_Ray, FB_Details)
      " Ray: GPU path skipped (%s), using the CPU ray tracer.\n", why ENDFB(G);
    return false;
  }

  std::string error;
  Backend* backend = GetVulkanBackend(error);
  if (!backend) {
    static bool warned = false;
    if (!warned) {
      warned = true;
      PRINTFB(G, FB_Ray, FB_Warnings)
        " Ray-Warning: no usable GPU for ray_gpu (%s). Using the CPU ray tracer.\n",
        error.c_str() ENDFB(G);
    }
    return false;
  }
  s_device_name = backend->deviceName();

  const double t0 = UtilGetSeconds(G);

  RayComputeBox(I);

  Frame frame;
  FillParams(I, args, frame.params);
  frame.edge_pass = args.oversample_cutoff > 0;
  frame.image = args.image;
  frame.width = args.width;
  frame.height = args.height;

  {
    std::vector<GPrim> prims;
    std::vector<AABB> boxes;
    if (!PackBasis(I, I->Basis + 1, true, prims, boxes))
      return false;
    BuildTree(prims, boxes, frame.cam_prims, frame.cam_nodes);
    if (frame.params.flags[0]) {
      if (!PackBasis(I, I->Basis + 2, false, prims, boxes))
        return false;
      BuildTree(prims, boxes, frame.light_prims, frame.light_nodes);
    }
  }
  PackShades(I, frame.shades);

  const double t1 = UtilGetSeconds(G);

  if (!backend->render(frame, error)) {
    PRINTFB(G, FB_Ray, FB_Warnings)
      " Ray-Warning: GPU ray tracing failed (%s). Using the CPU ray tracer.\n",
      error.c_str() ENDFB(G);
    return false;
  }

  const double t2 = UtilGetSeconds(G);
  PRINTFB(G, FB_Ray, FB_Blather)
    " Ray: GPU (%s): %d primitives, BVH %d + %d nodes, setup %4.3f sec, trace %4.3f sec.\n",
    s_device_name.c_str(), I->NPrimitive, (int) frame.cam_nodes.size(),
    (int) frame.light_nodes.size(), t1 - t0, t2 - t1 ENDFB(G);
  return true;
}

#endif /* _PYMOL_RAY_GPU */
