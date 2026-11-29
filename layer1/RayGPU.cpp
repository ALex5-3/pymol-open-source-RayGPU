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
#include "Character.h"
#include "Color.h"
#include "Feedback.h"
#include "Ray.h"
#include "Scene.h"
#include "Setting.h"
#include "Util.h"
#include "Vector.h"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <functional>
#include <mutex>
#include <thread>
#include <unordered_map>

#ifndef _PYMOL_RAY_GPU

bool RayGPURender(CRay* I, RayGPURenderArgs&)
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

void RayGPUPrewarm() {}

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
/* BVH: binned SAH over primitive boxes, built on the CPU.
 *
 * Big trees are built on several threads. Every split depends only on the
 * primitives in its own range of `order`, so ranges can be split by any
 * thread in any order: large ranges go to a shared queue, small ones are
 * finished by the thread that made them. Nodes are taken from a counter
 * (a tree over n primitives has at most 2n - 1 nodes), so only the node
 * numbering depends on timing. Shape and leaf order are those of a single
 * threaded build, and the images are identical.
 * PYMOL_RAY_GPU_BVH_THREADS=<n> sets the thread count (1: calling thread
 * only). */

namespace {

struct BVHTask {
  uint32_t node, begin, end;
  int depth;
};

struct BVHInput {
  const std::vector<AABB>& boxes;
  const std::vector<float>& cen;
  std::vector<uint32_t>& order; /* tasks touch disjoint ranges only */
  int max_leaf, max_depth;
};


/* Build the subtree of `root`. Children with more than `share_above`
 * primitives go to `share` (when set), the rest are built here. */
void BuildRange(const BVHInput& in, std::vector<GNode>& nodes,
    std::atomic<uint32_t>& next_node, BVHTask root, uint32_t share_above,
    const std::function<void(const BVHTask&)>& share)
{
  const std::vector<AABB>& boxes = in.boxes;
  const std::vector<float>& cen = in.cen;
  std::vector<uint32_t>& order = in.order;
  const int max_leaf = in.max_leaf;
  const int max_depth = in.max_depth;
  std::vector<BVHTask> stack;
  stack.push_back(root);

  constexpr int NBIN = 16;

  while (!stack.empty()) {
    BVHTask t = stack.back();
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

    const uint32_t left = next_node.fetch_add(2, std::memory_order_relaxed);
    GNode& nd = nodes[t.node];
    nd.bmin[3] = u2f(left);
    nd.bmax[3] = u2f(0);
    const BVHTask kids[2] = {{left + 1, mid, t.end, t.depth + 1},
        {left, t.begin, mid, t.depth + 1}};
    for (const BVHTask& k : kids) {
      if (share && k.end - k.begin > share_above)
        share(k);
      else
        stack.push_back(k);
    }
  }
}

unsigned BVHThreads()
{
  if (const char* env = getenv("PYMOL_RAY_GPU_BVH_THREADS")) {
    int n = atoi(env);
    if (n >= 1)
      return (unsigned) std::min(n, 64);
  }
  unsigned n = std::thread::hardware_concurrency();
  return n ? std::min(n, 32u) : 1u;
}

} // namespace

void BuildBVH(const std::vector<AABB>& boxes, std::vector<GNode>& nodes,
    std::vector<uint32_t>& order, int max_leaf, int max_depth, unsigned threads)
{
  const uint32_t n = (uint32_t) boxes.size();
  order.resize(n);
  for (uint32_t i = 0; i < n; ++i)
    order[i] = i;

  std::vector<float> cen(3 * (size_t) n);
  for (uint32_t i = 0; i < n; ++i)
    for (int k = 0; k < 3; ++k)
      cen[3 * i + k] = 0.5F * (boxes[i].lo[k] + boxes[i].hi[k]);

  /* splits never leave a side empty, so there are at most n leaves */
  nodes.assign(n > 1 ? 2 * (size_t) n - 1 : 1, GNode{});
  std::atomic<uint32_t> next_node{1};
  BVHInput in{boxes, cen, order, max_leaf, max_depth};
  const BVHTask root{0, 0, n, 0};

  if (!threads)
    threads = BVHThreads();
  /* below this size threads cost more than they save */
  constexpr uint32_t kParallelMin = 32768;
  if (threads <= 1 || n < kParallelMin) {
    BuildRange(in, nodes, next_node, root, 0, nullptr);
    nodes.resize(next_node.load());
    return;
  }

  /* ranges above this go back to the queue: about 16 per thread keeps the
   * workers evenly loaded */
  const uint32_t share_above = std::max<uint32_t>(2048, n / (16 * threads));
  std::mutex m;
  std::condition_variable cv;
  std::vector<BVHTask> queue{root};
  unsigned busy = 0;
  auto share = [&](const BVHTask& t) {
    {
      std::lock_guard<std::mutex> lock(m);
      queue.push_back(t);
    }
    cv.notify_one();
  };
  auto work = [&]() {
    for (;;) {
      BVHTask t;
      {
        std::unique_lock<std::mutex> lock(m);
        cv.wait(lock, [&]() { return !queue.empty() || busy == 0; });
        if (queue.empty())
          return; /* nothing queued and nobody can queue more */
        t = queue.back();
        queue.pop_back();
        ++busy;
      }
      BuildRange(in, nodes, next_node, t, share_above, share);
      {
        std::lock_guard<std::mutex> lock(m);
        --busy;
      }
      cv.notify_all();
    }
  };
  std::vector<std::thread> pool;
  for (unsigned w = 1; w < threads; ++w)
    pool.emplace_back(work);
  work();
  for (auto& th : pool)
    th.join();
  nodes.resize(next_node.load());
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
static bool PackBasisRange(CRay* I, const CBasis* B, bool camera, bool perspective,
    std::vector<GPrim>& prims, std::vector<AABB>& boxes, int a0, int a1)
{
  for (int a = a0; a < a1; ++a) {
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
    memcpy(&g.d[3], &prm->trans, sizeof(float)); /* asfloat(d.w) = trans */

    switch (prm->type) {
    case cPrimSphere: {
      const float r = B->Radius[vert];
      g.d[0] = cPrimSphere;
      set4(g.a, v, r);
      box_point(bx, v, r);
      break;
    }
    case cPrimEllipsoid: {
      /* a = center, bounding radius; b, c = unit axes 1 and 2 in this basis
       * with their lengths; asfloat(d.z) = length of axis 3, which the
       * kernel rebuilds as cross(axis 1, axis 2) (Unsupported checks that
       * the axes are orthogonal) */
      const float r = B->Radius[vert];
      g.d[0] = cPrimEllipsoid;
      set4(g.a, v, r);
      set4(g.b, nrm, prm->n0[0]);
      set4(g.c, nrm + 3, prm->n0[1]);
      memcpy(&g.d[2], &prm->n0[2], sizeof(float));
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
    case cPrimCone: {
      /* a = start, radius there (r1); b = unit axis, length; c.x = end
       * radius (r2), c.zw = caps */
      const float r = B->Radius[vert];
      float end[3];
      g.d[0] = cPrimCone;
      set4(g.a, v, r);
      set4(g.b, nrm, prm->l1);
      g.c[0] = prm->r2;
      g.c[2] = (float) (int) prm->cap1;
      g.c[3] = (float) (int) prm->cap2;
      end[0] = v[0] + nrm[0] * prm->l1;
      end[1] = v[1] + nrm[1] * prm->l1;
      end[2] = v[2] + nrm[2] * prm->l1;
      /* the flat cap stand-in spheres sit up to one radius inside the ends */
      const float pad = 2.0F * std::max(r, prm->r2);
      box_point(bx, v, pad);
      box_point(bx, end, pad);
      break;
    }
    case cPrimTriangle:
    case cPrimCharacter: {
      /* Labels are two triangles per glyph and hit like triangles.
       * pre: [0..2] = v1 - v0, [3..5] = v2 - v0, and for the orthoscopic
       * precompute also [6] = valid, [7] = 1/det. The perspective precompute
       * (BasisTrianglePrecomputePerspective) only has the edges, and
       * perspective rays never cull. */
      const bool ortho = !(camera && perspective);
      g.d[0] = prm->type;
      g.d[2] = (camera && ortho) ? (uint32_t) (prm->cull != 0) : 0u;
      set4(g.a, v, 0.0F);
      g.b[0] = pre[0];
      g.b[1] = pre[1];
      g.b[2] = pre[2];
      g.b[3] = (ortho && pre[6]) ? pre[7] : 0.0F;
      g.c[0] = pre[3];
      g.c[1] = pre[4];
      g.c[2] = pre[5];
      g.c[3] = ortho ? pre[6] : 1.0F;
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

/* Pack in chunks on `threads` threads (each record depends only on its
 * own primitive). */
static bool PackBasis(CRay* I, const CBasis* B, bool camera, bool perspective,
    std::vector<GPrim>& prims, std::vector<AABB>& boxes, unsigned threads = 1)
{
  const int n = I->NPrimitive;
  prims.resize(n);
  boxes.resize(n);
  const int chunks = (int) std::min<long>(std::max(1u, threads), n / 16384 + 1);
  if (chunks <= 1)
    return PackBasisRange(I, B, camera, perspective, prims, boxes, 0, n);
  std::atomic<bool> ok{true};
  std::vector<std::thread> pool;
  const int step = (n + chunks - 1) / chunks;
  for (int c = 0; c < chunks; ++c) {
    const int b = c * step, e = std::min(n, b + step);
    if (b < e)
      pool.emplace_back([&, b, e]() {
        if (!PackBasisRange(I, B, camera, perspective, prims, boxes, b, e))
          ok = false;
      });
  }
  for (auto& t : pool)
    t.join();
  return ok;
}

/*
 * Label glyph pixmaps (RGBA, 4 bytes per texel) packed into one array of
 * 32 bit words, each glyph once. Returns the first word of char_id's pixmap
 * and its size, or a zero size for an id CharacterInterpolate rejects.
 */
static void PackGlyph(PyMOLGlobals* G, int char_id, std::vector<uint32_t>& glyphs,
    std::unordered_map<int, uint32_t>& seen, uint32_t& offset, uint32_t& width,
    uint32_t& height)
{
  offset = width = height = 0;
  CCharacter* C = G->Character;
  if (!C || char_id <= 0 || char_id > C->MaxAlloc)
    return;
  const CPixmap& pm = C->Char[char_id].Pixmap;
  if (!pm.buffer || pm.width <= 0 || pm.height <= 0)
    return;
  width = (uint32_t) pm.width;
  height = (uint32_t) pm.height;
  auto it = seen.find(char_id);
  if (it != seen.end()) {
    offset = it->second;
    return;
  }
  offset = (uint32_t) glyphs.size();
  seen[char_id] = offset;
  const size_t n = (size_t) width * height;
  glyphs.resize(glyphs.size() + n);
  memcpy(glyphs.data() + offset, pm.buffer, n * 4); /* little endian only */
}

/* What the tracing steps of this frame may meet (FEAT_* bits), so the
 * backend can use pipelines without the code for everything else (smaller
 * kernels use fewer registers, which matters most on integrated GPUs).
 * PYMOL_RAY_GPU_SPECIALIZE=0 keeps the generic kernel. Every image is the
 * same either way. */
static uint32_t FrameFeatures(const Frame& f)
{
  const char* env = getenv("PYMOL_RAY_GPU_SPECIALIZE");
  if (env && env[0] == '0')
    return 0xFFFFFFFFu;
  const GParams& P = f.params;
  uint32_t feat = 0;
  for (const GPrim& g : f.cam_prims) {
    if (g.d[0] < 8)
      feat |= 1u << g.d[0];
    if (g.d[3] != 0)
      feat |= FEAT_TRANS; /* asfloat(d.w) = transparency */
  }
  for (const GShade& s : f.shades) {
    if (s.ic[3] != 0.0F)
      feat |= FEAT_TEXTURE;
  }
  if (feat & (1u << cPrimTriangle)) {
    for (size_t i = 0; i < f.shades.size() && !(feat & FEAT_TRANS); ++i) {
      const GShade& s = f.shades[i];
      if (s.n0[3] != 0.0F || s.n1[3] != 0.0F || s.n2[3] != 0.0F)
        feat |= FEAT_TRANS; /* per vertex transparency */
    }
  }
  if (P.inter0[0] != 0) {
    feat |= FEAT_INTERIOR;
    if (P.inter0[3] > 0)
      feat |= FEAT_TEXTURE; /* ray_interior_texture */
  }
  if (P.dims[3] > 2)
    feat |= FEAT_LIGHTS;
  if (P.flags[0] != 0)
    feat |= FEAT_SHADOWS;
  feat |= P.flags3[0] ? FEAT_PERSP : FEAT_ORTHO;
  if (P.inter1[1] > 0 || P.inter1[2] != 0)
    feat |= FEAT_COLOR_FX;
  /* PYMOL_RAY_GPU_SPECIALIZE=+<hex>: turn on more features (for testing) */
  if (env && env[0] == '+')
    feat |= (uint32_t) strtoul(env + 1, nullptr, 16);
  return feat;
}

static void PackShadesRange(CRay* I, std::vector<GShade>& shades,
    std::vector<uint32_t>& glyphs, std::unordered_map<int, uint32_t>& seen, int a0, int a1)
{
  const CBasis* B = I->Basis + 1;
  for (int a = a0; a < a1; ++a) {
    const CPrimitive* prm = I->Primitive + a;
    GShade& s = shades[a];
    memset(&s, 0, sizeof(s));
    set4(s.c1, prm->c1, prm->no_lighting ? 1.0F : 0.0F);
    set4(s.c2, prm->c2, 0.0F);
    set4(s.c3, prm->c3, 0.0F);
    set4(s.ic, prm->ic, (float) (int) prm->wobble);
    if (prm->type == cPrimTriangle) {
      /* per vertex transparency goes in the w of the vertex normals */
      const int vert = prm->vert;
      const float* v = B->Vertex + 3 * vert;
      const float* nrm = B->Normal + 3 * B->Vert2Normal[vert];
      set4(s.nf, nrm, 0.0F);
      set4(s.n0, nrm + 3, prm->tr[0]);
      set4(s.n1, nrm + 6, prm->tr[1]);
      set4(s.n2, nrm + 9, prm->tr[2]);
      set4(s.v1, v + 3, 0.0F);
      set4(s.v2, v + 6, 0.0F);
    } else if (prm->type == cPrimCharacter) {
      /* c1..c3 hold the glyph texel coordinates of the three corners. The
       * vertex normals all face the camera. nf.w, v1.w and v2.w hold the
       * glyph's first word, width and height as float values (bit patterns
       * of small integers are denormals, which GPUs may flush to zero). */
      const int vert = prm->vert;
      const float* nrm = B->Normal + 3 * B->Vert2Normal[vert];
      uint32_t off, w, h;
      PackGlyph(I->G, prm->char_id, glyphs, seen, off, w, h);
      set4(s.nf, nrm, (float) off);
      set4(s.n0, nrm + 3, 0.0F);
      set4(s.n1, nrm + 6, 0.0F);
      set4(s.n2, nrm + 9, 0.0F);
      s.v1[3] = (float) w;
      s.v2[3] = (float) h;
    }
  }
}

/* Label glyphs are packed in primitive order (their offsets depend on it),
 * so scenes with labels pack on one thread; others in chunks. */
static void PackShades(CRay* I, std::vector<GShade>& shades,
    std::vector<uint32_t>& glyphs, unsigned threads = 1)
{
  std::unordered_map<int, uint32_t> seen;
  const int n = I->NPrimitive;
  shades.resize(n);
  int chunks = (int) std::min<long>(std::max(1u, threads), n / 16384 + 1);
  for (int a = 0; chunks > 1 && a < n; ++a)
    if (I->Primitive[a].type == cPrimCharacter)
      chunks = 1;
  if (chunks <= 1) {
    PackShadesRange(I, shades, glyphs, seen, 0, n);
    return;
  }
  std::vector<std::thread> pool;
  const int step = (n + chunks - 1) / chunks;
  for (int c = 1; c < chunks; ++c) {
    const int b = c * step, e = std::min(n, b + step);
    if (b < e)
      pool.emplace_back([&, b, e]() {
        std::unordered_map<int, uint32_t> no_glyphs;
        PackShadesRange(I, shades, glyphs, no_glyphs, b, e);
      });
  }
  PackShadesRange(I, shades, glyphs, seen, 0, std::min(n, step));
  for (auto& t : pool)
    t.join();
}

/* Build the tree over `in` and write the primitives in leaf order to `out`
 * (room for in.size() records). */
static void BuildTree(const std::vector<GPrim>& in, const std::vector<AABB>& boxes,
    GPrim* out, std::vector<GNode>& nodes, unsigned threads)
{
  std::vector<uint32_t> order;
  BuildBVH(boxes, nodes, order, 4, 48, threads);
  for (size_t i = 0; i < order.size(); ++i)
    out[i] = in[order[i]];
}

/* ---------------------------------------------------------------------- */
/* Feature check: everything the kernel does not reproduce goes to the CPU. */

static const char* Unsupported(CRay* I, RayGPURenderArgs& args)
{
  PyMOLGlobals* G = I->G;
  if (I->BigEndian)
    return "big endian host";
  if (I->bkgrd_data || args.bkrd_is_gradient)
    return "gradient or image background";
  const int interior_color = SettingGetGlobal_i(G, cSetting_ray_interior_color);
  const bool check_interior = (interior_color != -1) || I->CheckInterior;
  if (interior_color <= cColorExtCutoff)
    return "color ramps";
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
    case cPrimCone:
      break;
    case cPrimEllipsoid: {
      /* zero length axes divide by zero on the CPU, and the kernel only
       * stores two axes, so the third has to be their cross product */
      if (!(prm->n0[0] > R_SMALL8 && prm->n0[1] > R_SMALL8 && prm->n0[2] > R_SMALL8))
        return "flat ellipsoids";
      if (fabsf(dot_product3f(prm->n1, prm->n2)) > 1e-4F ||
          fabsf(dot_product3f(prm->n1, prm->n3)) > 1e-4F ||
          fabsf(dot_product3f(prm->n2, prm->n3)) > 1e-4F)
        return "skewed ellipsoid axes";
      /* the surface lies at r1 * length along each axis. Longer than 1 pokes
       * out of the bounding sphere, and the CPU then shows only the parts
       * its voxel grid happens to reach (the ellipsoid rep always scales
       * the longest axis to 1). */
      if (prm->n0[0] > 1.0001F || prm->n0[1] > 1.0001F || prm->n0[2] > 1.0001F)
        return "ellipsoid axes longer than 1";
      break;
    }
    case cPrimCharacter:
      break;
    default:
      return "unknown primitive";
    }
    if (prm->wobble < 0 || prm->wobble > 5)
      return "unknown ray_texture";
    if (check_interior && prm->ic[0] <= (float) cColorExtCutoff)
      return "color ramps";
    if (prm->ramped)
      return "color ramps";
    /* the tracer reads c2 only for cylinders, cones, sausages and triangles
     * and c3 only for triangles (spheres and ellipsoids can leave them
     * uninitialized) */
    const bool uses_c2 = prm->type != cPrimSphere && prm->type != cPrimEllipsoid;
    if (prm->c1[0] <= (float) cColorExtCutoff ||
        (uses_c2 && prm->c2[0] <= (float) cColorExtCutoff) ||
        (prm->type == cPrimTriangle && prm->c3[0] <= (float) cColorExtCutoff))
      return "color ramps";
  }
  return nullptr;
}

/* ---------------------------------------------------------------------- */
/* Kernel parameters: mirrors the setup at the top of RayTraceThread. */

static void FillParams(CRay* I, RayGPURenderArgs& args, GParams& P)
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
  float invWdthRange, invHgtRange, vol0, vol2;
  if (args.perspective) {
    /* subpixel offsets correspond to pixel sizes at the front of the slab */
    const float height_range =
        args.front * 2 * ((float) tan((args.fov / 2.0F) * PI / 180.0F));
    const float width_range = height_range * (I->Range[0] / I->Range[1]);
    invWdthRange = invWdth * width_range;
    invHgtRange = invHgt * height_range;
    vol0 = 0.0F - width_range / 2.0F; /* eye at the origin */
    vol2 = 0.0F - height_range / 2.0F;
  } else {
    invWdthRange = invWdth * I->Range[0];
    invHgtRange = invHgt * I->Range[1];
    vol0 = I->Volume[0];
    vol2 = I->Volume[2];
  }
  const float border_offset = border ? (-1.50F + border / 2.0F) : 0.0F;

  /* active pixel box, as in RayRender */
  int x_start = 0, x_stop = 0, y_start = 0, y_stop = 0;
  if (args.perspective) {
    if (I->min_box[2] > -args.front)
      I->min_box[2] = -args.front;
    if (I->max_box[2] > -args.front)
      I->max_box[2] = -args.front;
    for (int c = 0; c < 4; c++) {
      float x_test = 0.0F, y_test = 0.0F;
      switch (c) {
      case 0:
        x_test = -I->min_box[0] / I->min_box[2];
        y_test = -I->min_box[1] / I->min_box[2];
        break;
      case 1:
        x_test = -I->min_box[0] / I->max_box[2];
        y_test = -I->min_box[1] / I->max_box[2];
        break;
      case 2:
        x_test = -I->max_box[0] / I->min_box[2];
        y_test = -I->max_box[1] / I->min_box[2];
        break;
      case 3:
        x_test = -I->max_box[0] / I->max_box[2];
        y_test = -I->max_box[1] / I->max_box[2];
        break;
      }
      /* project onto back to get the effective range */
      int x_pixel =
          (int) (width * (((x_test * I->Volume[5]) - I->Volume[0]) / I->Range[0]));
      int y_pixel =
          (int) (height * (((y_test * I->Volume[5]) - I->Volume[2]) / I->Range[1]));
      if (!c) {
        x_start = x_stop = x_pixel;
        y_start = y_stop = y_pixel;
      } else {
        x_start = std::min(x_start, x_pixel);
        x_stop = std::max(x_stop, x_pixel);
        y_start = std::min(y_start, y_pixel);
        y_stop = std::max(y_stop, y_pixel);
      }
    }
    x_start -= 2;
    x_stop += 2;
    y_start -= 2;
    y_stop += 2;
  } else {
    x_start = (int) ((width * (I->min_box[0] - I->Volume[0])) / I->Range[0]) - 2;
    x_stop = (int) ((width * (I->max_box[0] - I->Volume[0])) / I->Range[0]) + 2;
    y_stop = (int) ((height * (I->max_box[1] - I->Volume[2])) / I->Range[1]) + 2;
    y_start = (int) ((height * (I->min_box[1] - I->Volume[2])) / I->Range[1]) - 2;
  }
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
  P.flags2[1] = 0;
  for (int a = 0; a < I->NPrimitive; ++a) {
    if (I->Primitive[a].type == cPrimEllipsoid) {
      P.flags2[1] = 1; /* ellipsoid hits count from dist 0, not from front */
      break;
    }
  }
  P.flags3[0] = args.perspective ? 1 : 0;
  P.flags3[1] = SettingGetGlobal_i(G, cSetting_ray_spec_local) ? 1 : 0;
  P.flags3[2] = std::max(n_basis - 2, 0);
  P.flags3[3] = spec_count;
  P.flags2[2] = SettingGetGlobal_i(G, cSetting_ray_max_passes) > 0 ? 1 : 0;
  P.flags2[3] = args.oversample_cutoff;
  P.words[0] = args.background;
  P.words[1] = args.fore_mask;
  P.view[0] = vol0;
  P.view[1] = vol2;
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
  P.fog[3] = SettingGetGlobal_f(G, cSetting_ray_label_specular);
  P.words[2] = (uint32_t) SettingGetGlobal_i(G, cSetting_label_shadow_mode);
  set4(P.bkrd, args.bkrd_top, 0.0F);
  P.edge[0] = 0.35356F * invWdthRange;
  P.edge[1] = 0.35356F * invHgtRange;
  P.edge[2] = SettingGetGlobal_f(G, cSetting_ray_trace_persist_cutoff);

  /* ray_trace_mode outlines, as at the end of RayRender */
  if (args.ray_trace_mode) {
    float gain = I->PixelRadius /
                 (SettingGetGlobal_f(G, cSetting_ray_trace_gain) * I->Magnified);
    gain /= args.mag; /* antialias, at least 2 with outlines */
    P.post0[0] = SettingGetGlobal_f(G, cSetting_ray_trace_slope_factor) * gain;
    P.post0[1] = SettingGetGlobal_f(G, cSetting_ray_trace_depth_factor) * gain;
    const float disco_f = SettingGetGlobal_f(G, cSetting_ray_trace_disco_factor);
    P.post0[2] = disco_f * gain;
    /* RayRender derives the 0.625, 0.5 and 0.45 thresholds before applying
     * the gain, so those stay unscaled */
    P.edge[3] = disco_f;
    P.post0[3] = std::min(fog, 1.0F);
    P.post1[0] = args.ray_trace_mode;
    P.post1[1] = (int32_t) args.trace_word;
    P.post1[2] = fog_flag;
  }

  /* transparency, as in RayTraceThread */
  {
    const int trans_mode = SettingGetGlobal_i(G, cSetting_transparency_mode);
    int backface_cull = SettingGetGlobal_i(G, cSetting_backface_cull);
    if (two_sided || trans_mode == 1 ||
        SettingGetGlobal_i(G, cSetting_ray_interior_color) != -1 ||
        I->CheckInterior)
      backface_cull = 0;
    const float trans_cont = SettingGetGlobal_f(G, cSetting_ray_transparency_contrast);
    const bool trans_cont_flag = trans_cont > 1.0F;
    const float trans_spec_cut =
        SettingGetGlobal_f(G, cSetting_ray_transparency_spec_cut);

    P.flags4[0] = SettingGetGlobal_i(G, cSetting_ray_max_passes);
    P.flags4[1] = SettingGetGlobal_i(G, cSetting_ray_transparency_shadows) ? 1 : 0;
    /* layers combine unless backface_cull or transparency_mode 2 */
    P.flags4[2] = (!backface_cull && trans_mode != 2) ? 1 : 0;
    P.flags4[3] = trans_cont_flag ? 1 : 0;
    P.trans0[0] = trans_cont;
    P.trans0[1] = trans_cont_flag ? 1.0F / trans_cont : 1.0F;
    P.trans0[2] = SettingGetGlobal_f(G, cSetting_ray_transparency_specular);
    P.trans0[3] = trans_spec_cut;
    P.trans1[0] = (trans_spec_cut < 1.0F) ? 1.0F / (1.0F - trans_spec_cut) : 0.0F;
    P.trans1[1] = SettingGetGlobal_f(G, cSetting_ray_transparency_oblique);
    P.trans1[2] = SettingGetGlobal_f(G, cSetting_ray_transparency_oblique_power);
    P.trans1[3] = SettingGetGlobal_f(G, cSetting_ray_trace_trans_cutoff);
  }

  /* interior color and ray_texture, as in RayTraceThread */
  {
    const int interior_color = SettingGetGlobal_i(G, cSetting_ray_interior_color);
    const bool check_interior = (interior_color != -1) || I->CheckInterior;
    P.inter0[0] = check_interior ? 1 : 0;
    P.inter0[1] = SettingGetGlobal_i(G, cSetting_ray_interior_mode);
    P.inter0[2] = SettingGetGlobal_i(G, cSetting_ray_interior_shadows) ? 1 : 0;
    P.inter0[3] = SettingGetGlobal_i(G, cSetting_ray_interior_texture);
    if (interior_color >= 0 || interior_color <= cColorExtCutoff)
      P.inter1[0] = 0;
    else if (interior_color == cColorAtomic)
      P.inter1[0] = 1;
    else
      P.inter1[0] = 2;
    if (check_interior) {
      float inter[3] = {0.0F, 0.0F, 0.0F};
      if (interior_color != -1)
        ColorGetEncoded(G, interior_color, inter);
      set4(P.inter_color, inter, 0.0F);
      const float interior_reflect =
          1.0F - SettingGetGlobal_f(G, cSetting_ray_interior_reflect);
      float n[3] = {0.0F, 0.0F, 1.0F};
      if (I->NBasis > 2) {
        const float* ln = I->Basis[2].LightNormal;
        n[0] = interior_reflect * ln[0];
        n[1] = interior_reflect * ln[1];
        n[2] = 1.0F + interior_reflect * ln[2];
      }
      normalize3f(n);
      set4(P.inter_normal, n, 0.0F);
    }
    set4(P.wobble, I->WobbleParam, 0.0F);
    P.inter1[1] = SettingGetGlobal_i(G, cSetting_chromadepth);
    P.inter1[2] = SettingGetGlobal_i(G, cSetting_ray_blend_colors) ? 1 : 0;
    P.blend[0] = SettingGetGlobal_f(G, cSetting_ray_blend_red);
    P.blend[1] = SettingGetGlobal_f(G, cSetting_ray_blend_green);
    P.blend[2] = SettingGetGlobal_f(G, cSetting_ray_blend_blue);
    const float* m = I->ModelView;
    for (int r = 0; r < 3; ++r) {
      P.mv[r][0] = m[4 * r + 0];
      P.mv[r][1] = m[4 * r + 1];
      P.mv[r][2] = m[4 * r + 2];
      P.mv[r][3] = m[12 + r];
    }
    memcpy(P.rnd, I->Random, sizeof(P.rnd));
  }
}

} // namespace raygpu

static std::string s_device_name;

std::string RayGPUDeviceName()
{
  return s_device_name;
}

/* Tear the GPU down from Python's exit hooks (Py_Finalize), before the
 * driver DLLs are unloaded. */
static void RegisterShutdown()
{
  static bool registered = false;
  if (!registered) {
    registered = true;
    Py_AtExit(raygpu::ShutdownVulkanBackend);
  }
}

void RayGPUPrewarm()
{
  RegisterShutdown();
  raygpu::StartVulkanBackendInit();
}

/*
 * Render `frame`, in strips of rows when its image has more pixels than the
 * backend's buffers can hold (or when an allocation fails anyway). Each strip
 * traces a band of output rows plus a margin of rows above and below, so the
 * edge, outline and antialias steps, which read neighbor pixels a few rows
 * away, see the same pixels as in one pass; the margins are dropped. `frame`
 * is restored before returning, and `strips` gets the number of strips.
 */
static bool RenderStrips(raygpu::Backend* backend, raygpu::Frame& frame,
    std::string& error, int& strips)
{
  using namespace raygpu;
  const size_t W = frame.width, H = frame.height;
  const size_t mag = frame.anti_mag ? (size_t) frame.anti_mag : 1;
  const size_t out_w = frame.anti_mag ? W / mag - 2 : W;
  const size_t out_h = frame.anti_mag ? H / mag - 2 : H;
  /* margin in source rows, a multiple of mag so strips start on the
   * antialias grid; those steps reach at most 6 rows */
  const size_t margin = mag * ((8 + mag - 1) / mag);

  strips = 1;
  size_t max_pix = backend->maxPixels(frame);
  if (!max_pix || W * H <= max_pix) {
    if (backend->render(frame, error))
      return true;
    if (error.find("vkAllocateMemory") == std::string::npos)
      return false;
    /* less memory free than the device reports: try strips */
    max_pix = W * H / 2;
  }

  const GParams params = frame.params;
  unsigned int* const image = frame.image;
  unsigned int* const anti_image = frame.anti_image;
  unsigned int* const dst = frame.anti_mag ? anti_image : image;
  std::vector<unsigned int> strip_out;
  /* source rows a strip needs besides its band: margins, antialias window */
  const size_t extra = 2 * margin + 2 * mag;
  bool ok = false;
  for (;;) {
    const size_t rows = max_pix / W;
    if (rows < extra + mag) {
      if (error.empty())
        error = "image too wide for the GPU memory";
      break;
    }
    const size_t band = (rows - extra) / mag; /* output rows per strip */
    ok = true;
    strips = 0;
    for (size_t o0 = 0; ok && o0 < out_h; o0 += band) {
      const size_t o1 = std::min(out_h, o0 + band);
      const size_t s0 = o0 * mag > margin ? o0 * mag - margin : 0;
      const size_t s1 = std::min(H, o1 * mag + 2 * mag + margin);
      const long long hs = (long long) (s1 - s0);
      const size_t strip_h = frame.anti_mag ? (s1 - s0) / mag - 2 : s1 - s0;
      frame.params = params;
      frame.params.dims[1] = (int32_t) hs;
      frame.params.box[2] = (int32_t) std::min(std::max(params.box[2] - (long long) s0, 0LL), hs);
      frame.params.box[3] = (int32_t) std::min(std::max(params.box[3] - (long long) s0, 0LL), hs);
      frame.params.inter1[3] = (int32_t) s0;
      frame.height = s1 - s0;
      strip_out.resize(out_w * strip_h);
      (frame.anti_mag ? frame.anti_image : frame.image) = strip_out.data();
      ok = backend->render(frame, error);
      if (ok) /* the strip's row 0 is output row s0 / mag */
        memcpy(dst + o0 * out_w, strip_out.data() + (o0 - s0 / mag) * out_w,
            (o1 - o0) * out_w * sizeof(unsigned int));
      ++strips;
    }
    if (ok || error.find("vkAllocateMemory") == std::string::npos)
      break;
    max_pix /= 2;
    error.clear();
  }
  frame.params = params;
  frame.height = H;
  frame.image = image;
  frame.anti_image = anti_image;
  return ok;
}

bool RayGPURender(CRay* I, RayGPURenderArgs& args)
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
  double waited_ms = 0.0;
  bool background = false;
  RegisterShutdown();
  Backend* backend = GetVulkanBackend(error, &waited_ms, &background);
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
  {
    static bool reported = false;
    if (!reported) {
      reported = true;
      PRINTFB(G, FB_Ray, FB_Blather)
        " Ray: GPU %s, %s, first render waited %.0f ms.\n",
        backend->initStats().c_str(),
        background ? "started in background" : "started by this render",
        waited_ms ENDFB(G);
    }
  }

  const double t0 = UtilGetSeconds(G);
  double t_cam_pack = 0.0, t_cam_bvh = 0.0, t_light_pack = 0.0, t_shade_pack = 0.0;

  RayComputeBox(I);

  Frame frame;
  FillParams(I, args, frame.params);
  frame.edge_pass = args.oversample_cutoff > 0;
  frame.image = args.image;
  frame.outline_pass = args.ray_trace_mode != 0;
  frame.outline_fog = frame.outline_pass && frame.params.post1[2] != 0;
  frame.width = args.width;
  frame.height = args.height;
  /* PYMOL_RAY_GPU_ANTI=0 leaves the antialias downsample to the CPU (for
   * comparing the two) */
  const char* anti_env = getenv("PYMOL_RAY_GPU_ANTI");
  if (args.anti_image && args.mag >= 2 && args.mag <= 4 &&
      !(anti_env && anti_env[0] == '0')) {
    frame.anti_mag = args.mag;
    frame.anti_image = args.anti_image;
  }

  {
    /* pack the camera basis and each light basis, then build all trees at
     * once, each on its share of the cores */
    struct TreeJob {
      const CBasis* basis = nullptr;
      bool camera = false;
      GLight* light = nullptr; /* null: camera tree */
      GPrim* out = nullptr;    /* where the sorted primitives go */
      std::vector<GNode> nodes;
      bool ok = true;
      double t_pack = 0.0;
    };
    const size_t n_prim = (size_t) I->NPrimitive;
    std::vector<TreeJob> jobs(1);
    jobs[0].basis = I->Basis + 1;
    jobs[0].camera = true;

    /* one light space BVH per directional light (Basis[2..]) */
    frame.lights.reserve(I->NBasis);
    for (int bc = 2; bc < I->NBasis; ++bc) {
      const CBasis* L = I->Basis + bc;
      GLight gl;
      memset(&gl, 0, sizeof(gl));
      set4(gl.light, L->LightNormal, 0.0F);
      set4(gl.spec, L->SpecNormal, 0.0F);
      frame.lights.push_back(gl);
      if (frame.params.flags[0]) {
        GLight& fl = frame.lights.back();
        set4(fl.m0, L->Matrix[0], 0.0F);
        set4(fl.m1, L->Matrix[1], 0.0F);
        set4(fl.m2, L->Matrix[2], 0.0F);
        jobs.emplace_back();
        jobs.back().basis = L;
        jobs.back().light = &fl;
      }
    }

    double ta = UtilGetSeconds(G);
    {
      /* every basis packs one record per primitive; the sorted records go
       * straight to their place in the frame */
      frame.cam_prims.resize(n_prim);
      jobs[0].out = frame.cam_prims.data();
      frame.light_prims.resize(n_prim * (jobs.size() - 1));
      for (size_t i = 1; i < jobs.size(); ++i) {
        jobs[i].light->off[1] = (uint32_t) (n_prim * (i - 1));
        jobs[i].out = frame.light_prims.data() + n_prim * (i - 1);
      }
      const unsigned all = BVHThreads();
      const unsigned per = std::max(1u, all / (unsigned) jobs.size());
      const bool persp = args.perspective != 0;
      auto build = [&, per, persp](TreeJob& j) {
        std::vector<GPrim> prims;
        std::vector<AABB> boxes;
        const auto tp = std::chrono::steady_clock::now();
        j.ok = PackBasis(I, j.basis, j.camera, j.camera && persp, prims, boxes, per);
        j.t_pack = std::chrono::duration<double>(std::chrono::steady_clock::now() - tp).count();
        if (j.ok)
          BuildTree(prims, boxes, j.out, j.nodes, per);
      };
      /* each basis packs and builds its tree on its own thread, and the
       * shading records, which do not depend on the trees, are packed on
       * this one meanwhile */
      std::vector<std::thread> pool;
      if (all > 1)
        for (size_t i = 0; i < jobs.size(); ++i)
          pool.emplace_back(build, std::ref(jobs[i]));
      const double ts = UtilGetSeconds(G);
      PackShades(I, frame.shades, frame.glyphs, std::max(1u, all / 4));
      t_shade_pack = UtilGetSeconds(G) - ts;
      if (all <= 1)
        for (auto& j : jobs)
          build(j);
      for (auto& th : pool)
        th.join();
      for (auto& j : jobs) {
        if (!j.ok)
          return false;
        (j.camera ? t_cam_pack : t_light_pack) += j.t_pack;
      }
    }
    t_cam_bvh = UtilGetSeconds(G) - ta; /* all trees and shades, together */

    frame.cam_nodes = std::move(jobs[0].nodes);
    if (jobs.size() == 2) {
      jobs[1].light->off[0] = 0;
      jobs[1].light->off[2] = 1;
      frame.light_nodes = std::move(jobs[1].nodes);
    } else {
      size_t n_nodes = 0;
      for (size_t i = 1; i < jobs.size(); ++i)
        n_nodes += jobs[i].nodes.size();
      frame.light_nodes.reserve(n_nodes);
      for (size_t i = 1; i < jobs.size(); ++i) {
        TreeJob& j = jobs[i];
        j.light->off[0] = (uint32_t) frame.light_nodes.size();
        j.light->off[2] = 1;
        frame.light_nodes.insert(frame.light_nodes.end(), j.nodes.begin(), j.nodes.end());
      }
    }
  }
  if (frame.glyphs.size() > (size_t(1) << 24)) {
    /* glyph offsets travel as floats, exact only below 2^24 */
    PRINTFB(G, FB_Ray, FB_Details)
      " Ray: GPU path skipped (too many label glyph texels), using the CPU ray tracer.\n" ENDFB(G);
    return false;
  }

  frame.features = FrameFeatures(frame);

  const double t1 = UtilGetSeconds(G);
  const double t_shades = t1 - t0 - t_cam_bvh; /* packing runs inside bvh_all */

  int n_strips = 0;
  if (!RenderStrips(backend, frame, error, n_strips)) {
    PRINTFB(G, FB_Ray, FB_Warnings)
      " Ray-Warning: GPU ray tracing failed (%s). Using the CPU ray tracer.\n",
      error.c_str() ENDFB(G);
    return false;
  }
  if (n_strips > 1)
    PRINTFB(G, FB_Ray, FB_Blather)
      " Ray: GPU image rendered in %d strips of rows (GPU memory).\n", n_strips ENDFB(G);

  args.outline_done = frame.outline_pass;
  args.anti_done = frame.anti_mag != 0;
  const double t2 = UtilGetSeconds(G);
  PRINTFB(G, FB_Ray, FB_Blather)
    " Ray: GPU (%s): %d primitives, BVH %d + %d nodes, setup %4.3f sec, trace %4.3f sec\n"
    " Ray: GPU %s.\n",
    s_device_name.c_str(), I->NPrimitive, (int) frame.cam_nodes.size(),
    (int) frame.light_nodes.size(), t1 - t0, t2 - t1,
    backend->lastStats().c_str() ENDFB(G);
  /* stage times of this render in ms, for profiling (lines kept short:
   * feedback lines are cut at FEEDBACK_MAX_OUTPUT) */
  PRINTFB(G, FB_Ray, FB_Blather)
    " Ray: GPU profile ms: scene %.1f expand %.1f camera %.1f lights %.1f\n",
    1e3 * (args.t_render - args.t_scene), 1e3 * (args.t_expand - args.t_render),
    1e3 * (args.t_first - args.t_expand), 1e3 * (args.t_lights - args.t_first) ENDFB(G);
  PRINTFB(G, FB_Ray, FB_Blather)
    " Ray: GPU profile ms: pack_cam %.1f pack_lights %.1f (inside) bvh_all %.1f (%u threads,"
    " shades %.1f inside) check %.1f other %.1f\n",
    1e3 * t_cam_pack, 1e3 * t_light_pack, 1e3 * t_cam_bvh, BVHThreads(), 1e3 * t_shade_pack,
    1e3 * (t0 - args.t_lights), 1e3 * t_shades ENDFB(G);
  PRINTFB(G, FB_Ray, FB_Blather)
    " Ray: GPU profile ms: %s\n", backend->lastProfile().c_str() ENDFB(G);
  return true;
}

#endif /* _PYMOL_RAY_GPU */
