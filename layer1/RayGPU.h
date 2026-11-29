/*
 * GPU ray tracing for PyMOL (first milestone).
 *
 * RayRender (Ray.cpp) keeps scene capture, primitive expansion and the camera
 * and light space transforms on the CPU. When the `ray_gpu` setting is on and
 * the scene only uses supported features, it hands the transformed bases to
 * RayGPURender, which builds BVHs, packs the scene, and runs the Slang kernel
 * (layer1/raygpu/raytrace.slang) through a GPU backend. Anything unsupported
 * returns false and RayRender carries on with the CPU tracer.
 */
#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

struct _CRay;
typedef struct _CRay CRay;

/* Inputs that RayRender has already computed and that the GPU path needs. */
struct RayGPURenderArgs {
  unsigned int* image = nullptr; /* width * height, already supersampled */
  size_t width = 0;
  size_t height = 0;
  int mag = 1;                   /* supersampling factor (antialias > 1) */
  int oversample_cutoff = 0;     /* > 0 enables the edge oversampling pass */
  int perspective = 0;
  float front = 0.0F;
  float back = 0.0F;
  unsigned int background = 0;   /* packed background pixel */
  unsigned int fore_mask = 0;
  float bkrd_top[3] = {0.0F, 0.0F, 0.0F};
  float bkrd_bottom[3] = {0.0F, 0.0F, 0.0F};
  int bkrd_is_gradient = 0;
  float ambient = 0.0F;
  int ray_trace_mode = 0;
  int n_light = 0;
  float fov = 0.0F;              /* perspective field of view (degrees) */
  unsigned int trace_word = 0;   /* packed ray_trace_color (outlines) */
  bool outline_done = false;     /* out: the GPU also ran the outline pass */
  /* Final image, (width / mag - 2) * (height / mag - 2), when mag > 1. If
   * set, the GPU also runs the antialias downsample into it. */
  unsigned int* anti_image = nullptr;
  bool anti_done = false;        /* out: anti_image holds the final image */
  /* Profile marks (UtilGetSeconds) taken by SceneRay and RayRender before
   * the GPU hook, printed with `feedback enable, ray, blather`. */
  double t_scene = 0.0;          /* SceneRay start (geometry to ray prims) */
  double t_render = 0.0;         /* RayRender start */
  double t_expand = 0.0;         /* after RayExpandPrimitives */
  double t_first = 0.0;          /* after RayTransformFirst (camera basis) */
  double t_lights = 0.0;         /* after the light bases (RayTransformBasis) */
};

/*
 * Render on the GPU. Returns true when `args.image` holds the finished
 * (still supersampled) image, or, with `args.anti_done`, when
 * `args.anti_image` holds the downsampled final image (`args.image` is then
 * left as it was). Returns false, without touching the image,
 * when the scene or settings need the CPU tracer or no GPU is usable.
 */
bool RayGPURender(CRay* I, RayGPURenderArgs& args);

/* Name of the GPU in use (empty if none was initialized). */
std::string RayGPUDeviceName();

/* Start GPU setup in the background, so the first GPU `ray` does not pay
 * for it. Called when `ray_gpu` is turned on. Safe to call repeatedly. */
void RayGPUPrewarm();

namespace raygpu
{

/* GPU side records. Must match the structs in raygpu/raytrace.slang. */
struct GPrim {
  float a[4];
  float b[4];
  float c[4];
  uint32_t d[4];
};
static_assert(sizeof(GPrim) == 64, "GPrim layout");

struct GNode {
  float bmin[4]; /* w = asfloat(first child / first prim) */
  float bmax[4]; /* w = asfloat(prim count, 0 = inner node) */
};
static_assert(sizeof(GNode) == 32, "GNode layout");

struct GShade {
  float c1[4];
  float c2[4];
  float c3[4];
  float nf[4];
  float n0[4];
  float n1[4];
  float n2[4];
  float v1[4];
  float v2[4];
  float ic[4]; /* interior color, w = ray_texture mode (wobble) */
};
static_assert(sizeof(GShade) == 160, "GShade layout");

struct GLight {
  float light[4];
  float spec[4];
  float m0[4];
  float m1[4];
  float m2[4];
  uint32_t off[4]; /* first node, first prim, has BVH, unused */
};
static_assert(sizeof(GLight) == 96, "GLight layout");

struct GParams {
  int32_t dims[4];
  int32_t box[4];
  int32_t flags[4];
  int32_t flags2[4];
  int32_t flags3[4];
  uint32_t words[4];
  float view[4];
  float clip[4];
  float fudge[4];
  float shade0[4];
  float shade1[4];
  float shade2[4];
  float fog[4];
  float bkrd[4];
  float edge[4];
  int32_t flags4[4];
  float trans0[4];
  float trans1[4];
  float post0[4];
  int32_t post1[4];
  /* interior color (clipped surfaces) and ray_texture */
  int32_t inter0[4];   /* check_interior, ray_interior_mode,
                          ray_interior_shadows, ray_interior_texture */
  int32_t inter1[4];   /* interior color source (0 fixed, 1 atomic, 2 per
                          primitive), chromadepth, ray_blend_colors, first
                          image row of this strip */
  float inter_color[4]; /* fixed interior color */
  float inter_normal[4];
  float wobble[4];      /* ray_texture_settings, unused */
  float blend[4];       /* ray_blend_red, green, blue, unused */
  float mv[3][4];       /* ModelView rotation rows (m0 m1 m2 | m12), ... */
  float rnd[256];       /* CRay::Random, the ray_texture noise table */
};
static_assert(sizeof(GParams) == 29 * 16 + 1024, "GParams layout");

/* Axis aligned box per primitive, used by the BVH builder. */
struct AABB {
  float lo[3];
  float hi[3];
};

/*
 * Build a BVH over `boxes`. On return `nodes` holds the flattened tree
 * (children of an inner node are adjacent, left at index `first`) and
 * `order` maps leaf slots to input indices. Large trees are built on
 * several threads; the result has the same shape for any thread count.
 */
void BuildBVH(const std::vector<AABB>& boxes, std::vector<GNode>& nodes,
    std::vector<uint32_t>& order, int max_leaf = 4, int max_depth = 48,
    unsigned threads = 0 /* 0: PYMOL_RAY_GPU_BVH_THREADS or all cores */);

/* Everything one render hands to a backend. */
struct Frame {
  GParams params{};             /* pass 1 (dims[2] == 0) */
  bool edge_pass = false;       /* run pass 2 with dims[2] == 1 */
  std::vector<GPrim> cam_prims;
  std::vector<GNode> cam_nodes;
  std::vector<GPrim> light_prims; /* all lights' trees, concatenated */
  std::vector<GNode> light_nodes;  /* may be empty when shadows are off */
  std::vector<GLight> lights;      /* one per directional light, may be empty */
  std::vector<GShade> shades;
  std::vector<uint32_t> glyphs;    /* label glyph RGBA texels, may be empty */
  bool outline_pass = false;    /* ray_trace_mode: run steps 2 to 4 */
  bool outline_fog = false;     /* with the depth fill (step 3, three times) */
  unsigned int* image = nullptr;  /* output, width * height */
  size_t width = 0, height = 0;
  /* antialias step (mag 2 to 4): fold the image down into anti_image,
   * (width / anti_mag - 2) * (height / anti_mag - 2), and read back only
   * that. 0 = no antialias step, read back `image`. */
  int anti_mag = 0;
  unsigned int* anti_image = nullptr;
  /* FEAT_* bits of what the tracing steps may meet (see raytrace.slang).
   * The backend builds their pipelines with only that code, and keeps one
   * per set of features. All bits = the generic kernel. */
  uint32_t features = 0xFFFFFFFFu;
};

/* Feature bits of Frame::features, the SC_FEATURES specialization constant
 * of raytrace.slang. Bits 1 to 7 are the primitive types (1 << cPrim*). */
enum : uint32_t {
  FEAT_TRANS = 0x100u,
  FEAT_INTERIOR = 0x200u,
  FEAT_TEXTURE = 0x400u,
  FEAT_LIGHTS = 0x800u,
  FEAT_SHADOWS = 0x1000u,
  FEAT_ORTHO = 0x2000u,
  FEAT_PERSP = 0x4000u,
  FEAT_COLOR_FX = 0x8000u,
};

class Backend
{
public:
  virtual ~Backend() = default;
  virtual const std::string& deviceName() const = 0;
  /* Runs the kernel. On failure returns false and fills `error`. */
  virtual bool render(const Frame& frame, std::string& error) = 0;
  /* Most pixels one render of `frame` may have (its buffers fit in GPU
   * memory), 0 = no limit. Bigger images render in strips of rows. */
  virtual size_t maxPixels(const Frame&) const { return 0; }
  /* One line about the last render (bands, submissions), for blather. */
  virtual std::string lastStats() const { return std::string(); }
  /* Stage times of the last render in ms ("alloc .. upload .. ..."). */
  virtual std::string lastProfile() const { return std::string(); }
  /* One line about how long setting up the GPU took, for blather. */
  virtual std::string initStats() const { return std::string(); }
};

/* Vulkan compute backend (also macOS through MoltenVK). nullptr if absent.
 * Waits for a background init started by StartVulkanBackendInit. Optional
 * outputs: how long this call waited, and whether init ran in background. */
Backend* GetVulkanBackend(std::string& error, double* waited_ms = nullptr,
    bool* background = nullptr);

/* Start setting up the Vulkan backend on a background thread (no-op when
 * already started). PYMOL_RAY_GPU_PREWARM=0 turns this off. */
void StartVulkanBackendInit();

/* Release the Vulkan device and instance (waits for a running init). Later
 * GetVulkanBackend calls return nullptr. */
void ShutdownVulkanBackend();

} // namespace raygpu
