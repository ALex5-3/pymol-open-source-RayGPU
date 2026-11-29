/*
 * Vulkan compute backend for the GPU ray tracer (see RayGPU.h).
 *
 * The Vulkan loader is opened at run time, so PyMOL has no link time
 * dependency on Vulkan and still starts on machines without it. Only the
 * Vulkan headers are needed to build. On macOS this runs on MoltenVK through
 * the portability enumeration extension.
 */

#ifdef _PYMOL_RAY_GPU

#include "RayGPU.h"

#define VK_NO_PROTOTYPES
#include <vulkan/vulkan.h>

#include <algorithm>
#include <cctype>
#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <map>
#include <memory>
#include <mutex>
#include <thread>

#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <direct.h>
#else
#include <dlfcn.h>
#include <sys/stat.h>
#endif

/* SPIR-V for raygpu/raytrace.slang, generated at build time. */
extern const uint32_t RayGPUKernelSpv[];
extern const size_t RayGPUKernelSpvWords;

namespace raygpu
{
namespace
{

#define VKFN(name) PFN_##name name = nullptr

struct VkApi {
  VKFN(vkGetInstanceProcAddr);
  VKFN(vkCreateInstance);
  VKFN(vkEnumerateInstanceExtensionProperties);
  VKFN(vkDestroyInstance);
  VKFN(vkEnumeratePhysicalDevices);
  VKFN(vkGetPhysicalDeviceProperties);
  VKFN(vkGetPhysicalDeviceQueueFamilyProperties);
  VKFN(vkGetPhysicalDeviceMemoryProperties);
  VKFN(vkEnumerateDeviceExtensionProperties);
  VKFN(vkCreateDevice);
  VKFN(vkGetDeviceProcAddr);
  VKFN(vkGetPipelineExecutablePropertiesKHR);
  VKFN(vkGetPipelineExecutableStatisticsKHR);
  VKFN(vkDestroyDevice);
  VKFN(vkGetDeviceQueue);
  VKFN(vkCreateBuffer);
  VKFN(vkDestroyBuffer);
  VKFN(vkGetBufferMemoryRequirements);
  VKFN(vkAllocateMemory);
  VKFN(vkFreeMemory);
  VKFN(vkBindBufferMemory);
  VKFN(vkMapMemory);
  VKFN(vkUnmapMemory);
  VKFN(vkCreateShaderModule);
  VKFN(vkDestroyShaderModule);
  VKFN(vkCreateDescriptorSetLayout);
  VKFN(vkDestroyDescriptorSetLayout);
  VKFN(vkCreatePipelineLayout);
  VKFN(vkDestroyPipelineLayout);
  VKFN(vkCreateComputePipelines);
  VKFN(vkDestroyPipeline);
  VKFN(vkCreatePipelineCache);
  VKFN(vkDestroyPipelineCache);
  VKFN(vkGetPipelineCacheData);
  VKFN(vkCreateDescriptorPool);
  VKFN(vkDestroyDescriptorPool);
  VKFN(vkResetDescriptorPool);
  VKFN(vkAllocateDescriptorSets);
  VKFN(vkUpdateDescriptorSets);
  VKFN(vkCreateCommandPool);
  VKFN(vkDestroyCommandPool);
  VKFN(vkAllocateCommandBuffers);
  VKFN(vkResetCommandPool);
  VKFN(vkBeginCommandBuffer);
  VKFN(vkEndCommandBuffer);
  VKFN(vkCmdBindPipeline);
  VKFN(vkCmdBindDescriptorSets);
  VKFN(vkCmdDispatch);
  VKFN(vkCmdPushConstants);
  VKFN(vkCmdPipelineBarrier);
  VKFN(vkCmdCopyBuffer);
  VKFN(vkCmdFillBuffer);
  VKFN(vkCmdDispatchIndirect);
  VKFN(vkCreateFence);
  VKFN(vkDestroyFence);
  VKFN(vkResetFences);
  VKFN(vkWaitForFences);
  VKFN(vkQueueSubmit);
};

#undef VKFN

struct Buffer {
  VkBuffer buffer = VK_NULL_HANDLE;
  VkDeviceMemory memory = VK_NULL_HANDLE;
  VkDeviceSize size = 0;
  void* mapped = nullptr;
  VkBufferUsageFlags usage = 0;
  bool host_visible = false;
};

enum Binding {
  B_PARAMS = 0,
  B_CAM_PRIMS,
  B_CAM_NODES,
  B_LIGHT_PRIMS,
  B_LIGHT_NODES,
  B_SHADES,
  B_IMAGE,
  B_DEPTH,
  B_EDGING,
  B_LIGHTS,
  B_DELTA,  /* outline pass: depth gradients */
  B_DEPTH2, /* outline pass: depth fill target */
  B_GLYPHS, /* label glyph texels */
  B_ANTI,   /* antialias step output (final image size) */
  B_EDGE_LIST,    /* edge pass: count, indirect sizes, edge pixel indices */
  B_EDGE_SAMPLES, /* edge pass: 4 sample words per edge pixel */
  B_COUNT
};

/* Kernel steps, selected by GParams::dims[2]. Each gets its own copy of the
 * parameters and its own descriptor set. */
enum Step {
  S_TRACE = 0,
  S_EDGE,
  S_OUTLINE_DELTA,
  S_OUTLINE_FILL,
  S_OUTLINE_DRAW,
  S_ANTI,
  S_EDGE_FIND,   /* edge pass with a work list: find edge pixels, */
  S_EDGE_ARGS,   /* size the next two dispatches, */
  S_EDGE_SAMPLE, /* one oversampling ray per thread, */
  S_EDGE_MERGE,  /* average them into the image */
  S_COUNT
};

/* Steps that trace rays, and so depend on the frame's features. */
static bool StepUsesFeatures(int step)
{
  return step == S_TRACE || step == S_EDGE || step == S_EDGE_SAMPLE;
}

/* PYMOL_RAY_GPU_SPECIALIZE=0: one generic pipeline for every step, as
 * before the kernel was specialized (for comparing the two). */
/* Marks every float add, subtract, multiply and dot product of a SPIR-V
 * module NoContraction, so the driver fuses none of them into FMAs. With
 * one pipeline per step and feature set, each smaller pipeline could
 * otherwise fuse (and so round) in other places than the generic kernel,
 * which changes a few pixels between them. The CPU tracer does not fuse
 * either. Returns false (and leaves `out` empty) for malformed input. */
static bool SpirvNoContraction(const uint32_t* words, size_t n, std::vector<uint32_t>& out)
{
  std::vector<uint32_t> results;
  std::vector<bool> have;
  size_t end_of_decorations = 0;
  for (size_t i = 5; i < n;) {
    const uint32_t len = words[i] >> 16, op = words[i] & 0xFFFFu;
    if (len == 0 || i + len > n)
      return false;
    if (op == 71 || op == 72) { /* OpDecorate, OpMemberDecorate */
      end_of_decorations = i + len;
      if (op == 71 && len >= 3 && words[i + 2] == 42) { /* NoContraction */
        if (have.size() <= words[i + 1])
          have.resize(words[i + 1] + 1);
        have[words[i + 1]] = true;
      }
    } else if (op == 129 || op == 131 || op == 133 || (op >= 142 && op <= 146) ||
               op == 148) { /* FAdd FSub FMul *Times* Dot */
      if (len >= 3)
        results.push_back(words[i + 2]);
    }
    i += len;
  }
  if (!end_of_decorations)
    return false;
  out.assign(words, words + end_of_decorations);
  for (uint32_t r : results) {
    if (r < have.size() && have[r])
      continue;
    out.push_back((3u << 16) | 71u);
    out.push_back(r);
    out.push_back(42u);
  }
  out.insert(out.end(), words + end_of_decorations, words + n);
  return true;
}

/* PYMOL_RAY_GPU_PIPELINE_STATS=1: print the driver's statistics of every
 * pipeline built (registers, spills, ...), where the driver offers them
 * (VK_KHR_pipeline_executable_properties). For tuning the kernel. */
static bool PipelineStatsWanted()
{
  const char* env = getenv("PYMOL_RAY_GPU_PIPELINE_STATS");
  return env && env[0] == '1';
}

static bool Specialize()
{
  const char* env = getenv("PYMOL_RAY_GPU_SPECIALIZE");
  return !(env && env[0] == '0');
}

class VulkanBackend : public Backend
{
public:
  ~VulkanBackend() override { shutdown(); }

  bool init(std::string& error);
  const std::string& deviceName() const override { return m_name; }
  std::string lastStats() const override { return m_stats; }
  std::string lastProfile() const override { return m_profile; }
  std::string initStats() const override { return m_init_stats; }
  bool render(const Frame& frame, std::string& error) override;
  size_t maxPixels(const Frame& frame) const override;

private:
  bool loadLoader(std::string& error);
  bool createPipeline(std::string& error);
  VkPipeline getPipeline(int step, uint32_t features, std::string& error);
  std::vector<char> loadPipelineCache();
  void savePipelineCache(VkPipelineCache cache, size_t loaded_bytes);
  int findMemoryType(uint32_t bits, VkMemoryPropertyFlags want) const;
  bool createBuffer(Buffer& b, VkDeviceSize size, VkBufferUsageFlags usage,
      bool host_visible, std::string& error);
  void destroyBuffer(Buffer& b);
  bool upload(Buffer& dst, const void* data, size_t bytes, VkBufferUsageFlags usage,
      std::vector<Buffer>& staging, std::vector<VkBufferCopy>& copies,
      std::vector<std::pair<Buffer*, Buffer*>>& pairs, std::string& error);
  void shutdown();

  VkApi vk;
  void* m_lib = nullptr;
  VkInstance m_instance = VK_NULL_HANDLE;
  VkPhysicalDevice m_phys = VK_NULL_HANDLE;
  VkPhysicalDeviceMemoryProperties m_memprops{};
  VkDevice m_device = VK_NULL_HANDLE;
  VkQueue m_queue = VK_NULL_HANDLE;
  uint32_t m_queue_family = 0;
  VkShaderModule m_shader = VK_NULL_HANDLE;
  VkDescriptorSetLayout m_dsl = VK_NULL_HANDLE;
  VkPipelineLayout m_layout = VK_NULL_HANDLE;
  /* One pipeline per kernel step and, for the tracing steps, per set of
   * features (Frame::features), built when first needed and kept. Key:
   * (step + 1) << 32 | features; step -1 = the generic kernel. */
  std::map<uint64_t, VkPipeline> m_pipelines;
  VkPipelineCache m_cache = VK_NULL_HANDLE;
  size_t m_cache_bytes = 0; /* size of the data the cache file last held */
  int m_new_pipelines = 0;  /* built by the current render */
  double m_pipeline_ms = 0; /* and how long that took */
  bool m_pipeline_stats = false; /* PYMOL_RAY_GPU_PIPELINE_STATS=1 */
  bool m_no_fma = false;         /* kernel built without FMA fusion */
  void printPipelineStats(VkPipeline pipe, int step, uint32_t features);
  VkDescriptorPool m_pool = VK_NULL_HANDLE;
  VkCommandPool m_cmdpool = VK_NULL_HANDLE;
  VkFence m_fence = VK_NULL_HANDLE;
  /* Buffers are kept from one render to the next and reused while they
   * fit, so a render does not pay for allocating (and the driver for
   * clearing) hundreds of MB again. See releaseBuffers. */
  Buffer m_bufs[B_COUNT];
  Buffer m_step_params[S_COUNT];
  Buffer m_readback;
  std::vector<Buffer> m_staging;
  void releaseBuffers();
  int m_new_buffers = 0; /* buffers created by the current render */
  std::string m_stats;
  std::string m_profile;
  std::string m_init_stats;
  std::string m_cache_state = "off";
  std::string m_name;
  std::string m_device_list;
  VkPhysicalDeviceProperties m_props{};
};

#define VKCHECK(expr, what)                                                    \
  do {                                                                         \
    VkResult _r = (expr);                                                      \
    if (_r != VK_SUCCESS) {                                                    \
      error = std::string(what) + " failed (VkResult " + std::to_string(_r) + ")"; \
      return false;                                                            \
    }                                                                          \
  } while (0)

bool VulkanBackend::loadLoader(std::string& error)
{
#if defined(_WIN32)
  HMODULE lib = LoadLibraryA("vulkan-1.dll");
  m_lib = (void*) lib;
  if (lib)
    vk.vkGetInstanceProcAddr =
        (PFN_vkGetInstanceProcAddr) GetProcAddress(lib, "vkGetInstanceProcAddr");
#else
  const char* names[] = {
#if defined(__APPLE__)
      "libvulkan.1.dylib", "libvulkan.dylib", "libMoltenVK.dylib",
      /* Homebrew (brew install molten-vk) is not on the default dlopen
       * path. MoltenVK on its own needs no loader or ICD file. */
      "/opt/homebrew/lib/libMoltenVK.dylib", "/usr/local/lib/libMoltenVK.dylib",
#else
      "libvulkan.so.1", "libvulkan.so",
#endif
  };
  for (const char* n : names) {
    m_lib = dlopen(n, RTLD_NOW | RTLD_LOCAL);
    if (m_lib)
      break;
  }
  if (m_lib)
    vk.vkGetInstanceProcAddr =
        (PFN_vkGetInstanceProcAddr) dlsym(m_lib, "vkGetInstanceProcAddr");
#endif
  if (!vk.vkGetInstanceProcAddr) {
    error = "Vulkan loader not found";
    return false;
  }
#define LOADG(name) vk.name = (PFN_##name) vk.vkGetInstanceProcAddr(nullptr, #name)
  LOADG(vkCreateInstance);
  LOADG(vkEnumerateInstanceExtensionProperties);
#undef LOADG
  if (!vk.vkCreateInstance) {
    error = "Vulkan loader is incomplete";
    return false;
  }
  return true;
}

bool VulkanBackend::init(std::string& error)
{
  if (RayGPUKernelSpvWords == 0) {
    error = "PyMOL was built without a compiled ray tracing kernel";
    return false;
  }
  using clock = std::chrono::steady_clock;
  auto ms_since = [](clock::time_point t0) {
    return std::chrono::duration<double, std::milli>(clock::now() - t0).count();
  };
  const auto t_start = clock::now();
  auto t = t_start;
  if (!loadLoader(error))
    return false;
  const double ms_loader = ms_since(t);
  t = clock::now();

  /* instance, with portability enumeration when available (MoltenVK) */
  std::vector<const char*> inst_ext;
  VkInstanceCreateFlags inst_flags = 0;
  {
    uint32_t n = 0;
    vk.vkEnumerateInstanceExtensionProperties(nullptr, &n, nullptr);
    std::vector<VkExtensionProperties> props(n);
    vk.vkEnumerateInstanceExtensionProperties(nullptr, &n, props.data());
    for (auto& p : props) {
      if (!strcmp(p.extensionName, "VK_KHR_portability_enumeration")) {
        inst_ext.push_back("VK_KHR_portability_enumeration");
        inst_flags |= 0x00000001; /* VK_INSTANCE_CREATE_ENUMERATE_PORTABILITY_BIT_KHR */
      }
    }
  }

  VkApplicationInfo app{VK_STRUCTURE_TYPE_APPLICATION_INFO};
  app.pApplicationName = "PyMOL";
  app.pEngineName = "PyMOL ray_gpu";
  app.apiVersion = VK_MAKE_VERSION(1, 1, 0);
  VkInstanceCreateInfo ici{VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO};
  ici.flags = inst_flags;
  ici.pApplicationInfo = &app;
  ici.enabledExtensionCount = (uint32_t) inst_ext.size();
  ici.ppEnabledExtensionNames = inst_ext.data();
  VKCHECK(vk.vkCreateInstance(&ici, nullptr, &m_instance), "vkCreateInstance");
  const double ms_instance = ms_since(t);
  t = clock::now();

#define LOADI(name) vk.name = (PFN_##name) vk.vkGetInstanceProcAddr(m_instance, #name)
  LOADI(vkDestroyInstance);
  LOADI(vkEnumeratePhysicalDevices);
  LOADI(vkGetPhysicalDeviceProperties);
  LOADI(vkGetPhysicalDeviceQueueFamilyProperties);
  LOADI(vkGetPhysicalDeviceMemoryProperties);
  LOADI(vkEnumerateDeviceExtensionProperties);
  LOADI(vkCreateDevice);
  LOADI(vkGetDeviceProcAddr);
#undef LOADI

  /* pick a device: discrete > integrated > virtual > anything (CPU last) */
  uint32_t ndev = 0;
  vk.vkEnumeratePhysicalDevices(m_instance, &ndev, nullptr);
  if (!ndev) {
    error = "no Vulkan devices";
    return false;
  }
  std::vector<VkPhysicalDevice> devs(ndev);
  vk.vkEnumeratePhysicalDevices(m_instance, &ndev, devs.data());
  auto score = [](VkPhysicalDeviceType t) {
    switch (t) {
    case VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU: return 4;
    case VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU: return 3;
    case VK_PHYSICAL_DEVICE_TYPE_VIRTUAL_GPU: return 2;
    case VK_PHYSICAL_DEVICE_TYPE_CPU: return 0;
    default: return 1;
    }
  };
  /* PYMOL_RAY_GPU_DEVICE picks a device by its index in the Vulkan list
   * (0, 1, ...) or by part of its name, case-insensitive ("intel",
   * "nvidia", "amd"). Without it the highest scoring device wins. */
  const char* want = getenv("PYMOL_RAY_GPU_DEVICE");
  if (want && !*want)
    want = nullptr;
  int want_index = -1;
  if (want) {
    char* end = nullptr;
    long v = strtol(want, &end, 10);
    if (end && !*end && v >= 0)
      want_index = (int) v;
  }
  auto name_matches = [](const char* name, const char* sub) {
    std::string a(name), b(sub);
    for (auto& c : a)
      c = (char) tolower((unsigned char) c);
    for (auto& c : b)
      c = (char) tolower((unsigned char) c);
    return a.find(b) != std::string::npos;
  };
  int best = -1;
  VkPhysicalDeviceProperties best_props{};
  m_device_list.clear();
  for (uint32_t di = 0; di < ndev; ++di) {
    auto d = devs[di];
    VkPhysicalDeviceProperties p;
    vk.vkGetPhysicalDeviceProperties(d, &p);
    m_device_list += std::to_string(di) + ": " + p.deviceName + "\n";
    uint32_t nq = 0;
    vk.vkGetPhysicalDeviceQueueFamilyProperties(d, &nq, nullptr);
    std::vector<VkQueueFamilyProperties> qs(nq);
    vk.vkGetPhysicalDeviceQueueFamilyProperties(d, &nq, qs.data());
    int qf = -1;
    for (uint32_t i = 0; i < nq; ++i)
      if (qs[i].queueFlags & VK_QUEUE_COMPUTE_BIT) {
        qf = (int) i;
        break;
      }
    if (qf < 0)
      continue;
    int s = score(p.deviceType);
    if (want) {
      bool hit = want_index >= 0 ? (int) di == want_index
                                 : name_matches(p.deviceName, want);
      if (!hit)
        continue;
      s += 100; /* first match wins among equal picks */
    }
    if (s > best) {
      best = s;
      m_phys = d;
      m_queue_family = (uint32_t) qf;
      best_props = p;
    }
  }
  if (want && !m_phys) {
    error = std::string("PYMOL_RAY_GPU_DEVICE=") + want +
            " matches no Vulkan device with a compute queue. Devices:\n" +
            m_device_list;
    return false;
  }
  if (!m_phys) {
    error = "no Vulkan device with a compute queue";
    return false;
  }
  m_name = best_props.deviceName;
  m_props = best_props;
  vk.vkGetPhysicalDeviceMemoryProperties(m_phys, &m_memprops);
  const double ms_enumerate = ms_since(t);
  t = clock::now();

  /* device (enable portability subset when the driver requires it) */
  std::vector<const char*> dev_ext;
  {
    uint32_t n = 0;
    vk.vkEnumerateDeviceExtensionProperties(m_phys, nullptr, &n, nullptr);
    std::vector<VkExtensionProperties> props(n);
    vk.vkEnumerateDeviceExtensionProperties(m_phys, nullptr, &n, props.data());
    for (auto& p : props) {
      if (!strcmp(p.extensionName, "VK_KHR_portability_subset"))
        dev_ext.push_back("VK_KHR_portability_subset");
      if (PipelineStatsWanted() &&
          !strcmp(p.extensionName, VK_KHR_PIPELINE_EXECUTABLE_PROPERTIES_EXTENSION_NAME)) {
        dev_ext.push_back(VK_KHR_PIPELINE_EXECUTABLE_PROPERTIES_EXTENSION_NAME);
        m_pipeline_stats = true;
      }
    }
  }
  VkPhysicalDevicePipelineExecutablePropertiesFeaturesKHR pexf{
      VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PIPELINE_EXECUTABLE_PROPERTIES_FEATURES_KHR};
  pexf.pipelineExecutableInfo = VK_TRUE;
  float prio = 1.0F;
  VkDeviceQueueCreateInfo qci{VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO};
  qci.queueFamilyIndex = m_queue_family;
  qci.queueCount = 1;
  qci.pQueuePriorities = &prio;
  VkDeviceCreateInfo dci{VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO};
  dci.queueCreateInfoCount = 1;
  dci.pQueueCreateInfos = &qci;
  dci.enabledExtensionCount = (uint32_t) dev_ext.size();
  dci.ppEnabledExtensionNames = dev_ext.data();
  if (m_pipeline_stats)
    dci.pNext = &pexf;
  VKCHECK(vk.vkCreateDevice(m_phys, &dci, nullptr, &m_device), "vkCreateDevice");

#define LOADD(name) vk.name = (PFN_##name) vk.vkGetDeviceProcAddr(m_device, #name)
  if (m_pipeline_stats) {
    LOADD(vkGetPipelineExecutablePropertiesKHR);
    LOADD(vkGetPipelineExecutableStatisticsKHR);
    m_pipeline_stats = vk.vkGetPipelineExecutablePropertiesKHR &&
                       vk.vkGetPipelineExecutableStatisticsKHR;
  }
  LOADD(vkDestroyDevice);
  LOADD(vkGetDeviceQueue);
  LOADD(vkCreateBuffer);
  LOADD(vkDestroyBuffer);
  LOADD(vkGetBufferMemoryRequirements);
  LOADD(vkAllocateMemory);
  LOADD(vkFreeMemory);
  LOADD(vkBindBufferMemory);
  LOADD(vkMapMemory);
  LOADD(vkUnmapMemory);
  LOADD(vkCreateShaderModule);
  LOADD(vkDestroyShaderModule);
  LOADD(vkCreateDescriptorSetLayout);
  LOADD(vkDestroyDescriptorSetLayout);
  LOADD(vkCreatePipelineLayout);
  LOADD(vkDestroyPipelineLayout);
  LOADD(vkCreateComputePipelines);
  LOADD(vkDestroyPipeline);
  LOADD(vkCreatePipelineCache);
  LOADD(vkDestroyPipelineCache);
  LOADD(vkGetPipelineCacheData);
  LOADD(vkCreateDescriptorPool);
  LOADD(vkDestroyDescriptorPool);
  LOADD(vkResetDescriptorPool);
  LOADD(vkAllocateDescriptorSets);
  LOADD(vkUpdateDescriptorSets);
  LOADD(vkCreateCommandPool);
  LOADD(vkDestroyCommandPool);
  LOADD(vkAllocateCommandBuffers);
  LOADD(vkResetCommandPool);
  LOADD(vkBeginCommandBuffer);
  LOADD(vkEndCommandBuffer);
  LOADD(vkCmdBindPipeline);
  LOADD(vkCmdBindDescriptorSets);
  LOADD(vkCmdDispatch);
  LOADD(vkCmdPushConstants);
  LOADD(vkCmdPipelineBarrier);
  LOADD(vkCmdCopyBuffer);
  LOADD(vkCmdFillBuffer);
  LOADD(vkCmdDispatchIndirect);
  LOADD(vkCreateFence);
  LOADD(vkDestroyFence);
  LOADD(vkResetFences);
  LOADD(vkWaitForFences);
  LOADD(vkQueueSubmit);
#undef LOADD

  vk.vkGetDeviceQueue(m_device, m_queue_family, 0, &m_queue);

  const double ms_device = ms_since(t);
  t = clock::now();

  if (!createPipeline(error))
    return false;
  const double ms_pipeline = ms_since(t);
  t = clock::now();

  VkDescriptorPoolSize sizes[2] = {
      {VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, S_COUNT},
      {VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, S_COUNT * (B_COUNT - 1)},
  };
  VkDescriptorPoolCreateInfo dpci{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};
  dpci.maxSets = S_COUNT;
  dpci.poolSizeCount = 2;
  dpci.pPoolSizes = sizes;
  VKCHECK(vk.vkCreateDescriptorPool(m_device, &dpci, nullptr, &m_pool),
      "vkCreateDescriptorPool");

  VkCommandPoolCreateInfo cpi{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO};
  cpi.queueFamilyIndex = m_queue_family;
  VKCHECK(vk.vkCreateCommandPool(m_device, &cpi, nullptr, &m_cmdpool),
      "vkCreateCommandPool");

  VkFenceCreateInfo fci{VK_STRUCTURE_TYPE_FENCE_CREATE_INFO};
  VKCHECK(vk.vkCreateFence(m_device, &fci, nullptr, &m_fence), "vkCreateFence");
  const double ms_rest = ms_since(t);

  char buf[320];
  snprintf(buf, sizeof(buf),
      "init %.0f ms (loader %.0f, instance %.0f, enumerate %.0f, device %.0f,"
      " pipeline %.0f, other %.0f), pipeline cache %s",
      ms_since(t_start), ms_loader, ms_instance, ms_enumerate, ms_device,
      ms_pipeline, ms_rest, m_cache_state.c_str());
  m_init_stats = buf;
  return true;
}

bool VulkanBackend::createPipeline(std::string& error)
{
  VkShaderModuleCreateInfo smci{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
  smci.codeSize = RayGPUKernelSpvWords * 4;
  smci.pCode = RayGPUKernelSpv;
  /* No FMA fusion (see SpirvNoContraction). Timed on an RTX 4070 Ti and
   * an Intel UHD 770: same speed either way, and closer to the CPU image.
   * PYMOL_RAY_GPU_NO_FMA=0 lets the driver fuse again. */
  {
    const char* env = getenv("PYMOL_RAY_GPU_NO_FMA");
    m_no_fma = !(env && env[0] == '0');
  }
  std::vector<uint32_t> nc_spv;
  if (m_no_fma && SpirvNoContraction((const uint32_t*) smci.pCode, smci.codeSize / 4, nc_spv)) {
    smci.codeSize = nc_spv.size() * 4;
    smci.pCode = nc_spv.data();
  } else {
    m_no_fma = false;
  }
  VKCHECK(vk.vkCreateShaderModule(m_device, &smci, nullptr, &m_shader),
      "vkCreateShaderModule");

  VkDescriptorSetLayoutBinding binds[B_COUNT];
  for (int i = 0; i < B_COUNT; ++i) {
    binds[i] = {};
    binds[i].binding = (uint32_t) i;
    binds[i].descriptorType = (i == B_PARAMS) ? VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER
                                              : VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
    binds[i].descriptorCount = 1;
    binds[i].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
  }
  VkDescriptorSetLayoutCreateInfo dslci{
      VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
  dslci.bindingCount = B_COUNT;
  dslci.pBindings = binds;
  VKCHECK(vk.vkCreateDescriptorSetLayout(m_device, &dslci, nullptr, &m_dsl),
      "vkCreateDescriptorSetLayout");

  VkPipelineLayoutCreateInfo plci{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
  plci.setLayoutCount = 1;
  plci.pSetLayouts = &m_dsl;
  VkPushConstantRange pcr{VK_SHADER_STAGE_COMPUTE_BIT, 0, 4 * sizeof(int32_t)};
  plci.pushConstantRangeCount = 1;
  plci.pPushConstantRanges = &pcr;
  VKCHECK(vk.vkCreatePipelineLayout(m_device, &plci, nullptr, &m_layout),
      "vkCreatePipelineLayout");

  /* A pipeline cache saved by an earlier session lets drivers without their
   * own shader cache skip compiling the kernel. It stays open, and is saved
   * again whenever a render had to build new pipelines. */
  const std::vector<char> cached = loadPipelineCache();
  VkPipelineCacheCreateInfo pcci{VK_STRUCTURE_TYPE_PIPELINE_CACHE_CREATE_INFO};
  pcci.initialDataSize = cached.size();
  pcci.pInitialData = cached.empty() ? nullptr : cached.data();
  m_cache_bytes = cached.size();
  if (vk.vkCreatePipelineCache(m_device, &pcci, nullptr, &m_cache) != VK_SUCCESS) {
    m_cache = VK_NULL_HANDLE;
    m_cache_state = "unavailable";
  }

  /* Build what a first render most likely needs while we are (usually) on
   * the background init thread: the image space steps, and the tracing
   * steps for the features of a default scene (orthoscopic camera, lights
   * with shadows, spheres, sticks and cartoon). Other feature sets are
   * built by the first render that needs them. */
  if (Specialize()) {
    const uint32_t common = (1u << 1) | (1u << 2) | (1u << 3) | (1u << 4) |
                            FEAT_LIGHTS | FEAT_SHADOWS | FEAT_ORTHO;
    for (int st = 0; st < S_COUNT; ++st)
      if (st != S_EDGE && /* only without the edge work list */
          !getPipeline(st, StepUsesFeatures(st) ? common : 0u, error))
        return false;
  } else if (!getPipeline(-1, 0xFFFFFFFFu, error)) {
    return false;
  }
  if (m_cache) {
    savePipelineCache(m_cache, m_cache_bytes);
  }
  return true;
}

/* The pipeline of kernel step `step` (-1: the generic kernel) for frames
 * with `features`, built on first use. */
VkPipeline VulkanBackend::getPipeline(int step, uint32_t features, std::string& error)
{
  if (step < 0)
    features = 0xFFFFFFFFu;
  else if (!StepUsesFeatures(step))
    features = 0u;
  const uint64_t key = ((uint64_t) (step + 1) << 32) | features;
  auto it = m_pipelines.find(key);
  if (it != m_pipelines.end())
    return it->second;

  const auto t0 = std::chrono::steady_clock::now();
  const int32_t sc_step = step;
  const uint32_t sc_features = features;
  struct {
    int32_t step;
    uint32_t features;
  } sc_data = {sc_step, sc_features};
  const VkSpecializationMapEntry entries[2] = {
      {0, 0, sizeof(int32_t)},
      {1, sizeof(int32_t), sizeof(uint32_t)},
  };
  VkSpecializationInfo si{};
  si.mapEntryCount = 2;
  si.pMapEntries = entries;
  si.dataSize = sizeof(sc_data);
  si.pData = &sc_data;

  VkComputePipelineCreateInfo cpci{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};
  cpci.stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
  cpci.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
  cpci.stage.module = m_shader;
  cpci.stage.pName = "main";
  cpci.stage.pSpecializationInfo = &si;
  cpci.layout = m_layout;
  if (m_pipeline_stats)
    cpci.flags |= VK_PIPELINE_CREATE_CAPTURE_STATISTICS_BIT_KHR;
  VkPipeline pipe = VK_NULL_HANDLE;
  const VkResult r = vk.vkCreateComputePipelines(m_device, m_cache, 1, &cpci, nullptr, &pipe);
  if (r != VK_SUCCESS) {
    error = "vkCreateComputePipelines failed (VkResult " + std::to_string(r) + ")";
    return VK_NULL_HANDLE;
  }
  m_pipelines[key] = pipe;
  if (m_pipeline_stats)
    printPipelineStats(pipe, step, features);
  ++m_new_pipelines;
  m_pipeline_ms += std::chrono::duration<double, std::milli>(
      std::chrono::steady_clock::now() - t0).count();
  return pipe;
}

void VulkanBackend::printPipelineStats(VkPipeline pipe, int step, uint32_t features)
{
  VkPipelineInfoKHR pi{VK_STRUCTURE_TYPE_PIPELINE_INFO_KHR};
  pi.pipeline = pipe;
  uint32_t n = 0;
  vk.vkGetPipelineExecutablePropertiesKHR(m_device, &pi, &n, nullptr);
  std::vector<VkPipelineExecutablePropertiesKHR> props(n);
  for (auto& p : props)
    p.sType = VK_STRUCTURE_TYPE_PIPELINE_EXECUTABLE_PROPERTIES_KHR;
  vk.vkGetPipelineExecutablePropertiesKHR(m_device, &pi, &n, props.data());
  for (uint32_t e = 0; e < n; ++e) {
    VkPipelineExecutableInfoKHR ei{VK_STRUCTURE_TYPE_PIPELINE_EXECUTABLE_INFO_KHR};
    ei.pipeline = pipe;
    ei.executableIndex = e;
    uint32_t ns = 0;
    vk.vkGetPipelineExecutableStatisticsKHR(m_device, &ei, &ns, nullptr);
    std::vector<VkPipelineExecutableStatisticKHR> st(ns);
    for (auto& x : st)
      x.sType = VK_STRUCTURE_TYPE_PIPELINE_EXECUTABLE_STATISTIC_KHR;
    vk.vkGetPipelineExecutableStatisticsKHR(m_device, &ei, &ns, st.data());
    std::string line;
    for (auto& x : st) {
      char v[64];
      switch (x.format) {
      case VK_PIPELINE_EXECUTABLE_STATISTIC_FORMAT_BOOL32_KHR:
        snprintf(v, sizeof(v), "%u", (unsigned) x.value.b32);
        break;
      case VK_PIPELINE_EXECUTABLE_STATISTIC_FORMAT_INT64_KHR:
        snprintf(v, sizeof(v), "%lld", (long long) x.value.i64);
        break;
      case VK_PIPELINE_EXECUTABLE_STATISTIC_FORMAT_UINT64_KHR:
        snprintf(v, sizeof(v), "%llu", (unsigned long long) x.value.u64);
        break;
      default:
        snprintf(v, sizeof(v), "%g", x.value.f64);
      }
      line += std::string(x.name) + "=" + v + "; ";
    }
    fprintf(stderr, "RAYGPU-PIPESTATS step %d features %04x exe %u (%s): %s\n", step,
        features & 0xFFFFu, e, props[e].name, line.c_str());
  }
  fflush(stderr);
}

/* ---- pipeline cache on disk ------------------------------------------ */

/* PYMOL_RAY_GPU_PIPELINE_CACHE=0 turns the cache off, any other value is a
 * directory to use instead of the per-user cache directory. */
#ifdef _WIN32
typedef std::wstring PathString;
#define PATH_LIT(x) L##x
#else
typedef std::string PathString;
#define PATH_LIT(x) x
#endif

static bool CacheDisabled()
{
  const char* v = getenv("PYMOL_RAY_GPU_PIPELINE_CACHE");
  return v && (!strcmp(v, "0") || !strcmp(v, "off"));
}

static void MakeDir(const PathString& dir)
{
#ifdef _WIN32
  _wmkdir(dir.c_str());
#else
  mkdir(dir.c_str(), 0755);
#endif
}

/* Returns the cache directory (created if missing), or empty. */
static PathString CacheDir()
{
#ifdef _WIN32
  if (const wchar_t* v = _wgetenv(L"PYMOL_RAY_GPU_PIPELINE_CACHE")) {
    if (*v) {
      MakeDir(v);
      return v;
    }
  }
  const wchar_t* base = _wgetenv(L"LOCALAPPDATA");
  if (!base || !*base)
    return {};
  PathString dir = PathString(base) + L"\\pymol";
  MakeDir(dir);
  dir += L"\\cache";
  MakeDir(dir);
  return dir;
#else
  if (const char* v = getenv("PYMOL_RAY_GPU_PIPELINE_CACHE")) {
    if (*v) {
      MakeDir(v);
      return v;
    }
  }
  const char* home = getenv("HOME");
  PathString dir;
#if defined(__APPLE__)
  if (!home || !*home)
    return {};
  dir = PathString(home) + "/Library/Caches/pymol";
#else
  const char* xdg = getenv("XDG_CACHE_HOME");
  if (xdg && *xdg) {
    dir = xdg;
  } else {
    if (!home || !*home)
      return {};
    dir = PathString(home) + "/.cache";
  }
  MakeDir(dir);
  dir += "/pymol";
#endif
  MakeDir(dir);
  return dir;
#endif
}

static FILE* OpenFile(const PathString& path, bool write)
{
#ifdef _WIN32
  return _wfopen(path.c_str(), write ? L"wb" : L"rb");
#else
  return fopen(path.c_str(), write ? "wb" : "rb");
#endif
}

/* FNV-1a over the kernel, so a rebuilt kernel starts a fresh cache file
 * instead of piling up stale entries. */
static uint64_t KernelHash()
{
  uint64_t h = 1469598103934665603ULL;
  const unsigned char* p = (const unsigned char*) RayGPUKernelSpv;
  for (size_t i = 0; i < RayGPUKernelSpvWords * 4; ++i) {
    h ^= p[i];
    h *= 1099511628211ULL;
  }
  return h;
}

/* File layout: magic, format version, kernel hash, data size, then the
 * driver's pipeline cache data (which starts with its own header). */
static const char CACHE_MAGIC[8] = {'P', 'M', 'R', 'G', 'P', 'C', '0', '1'};

static PathString CacheFile(const VkPhysicalDeviceProperties& props)
{
  if (CacheDisabled())
    return {};
  PathString dir = CacheDir();
  if (dir.empty())
    return {};
  char name[64];
  snprintf(name, sizeof(name), "raygpu-pipeline-%04x-%04x.bin",
      (unsigned) props.vendorID, (unsigned) props.deviceID);
#ifdef _WIN32
  return dir + L"\\" + PathString(name, name + strlen(name));
#else
  return dir + "/" + name;
#endif
}

std::vector<char> VulkanBackend::loadPipelineCache()
{
  std::vector<char> data;
  const PathString path = CacheFile(m_props);
  if (path.empty())
    return data;
  m_cache_state = "miss";
  FILE* f = OpenFile(path, false);
  if (!f)
    return data;
  char magic[8];
  uint64_t hash = 0, size = 0;
  bool ok = fread(magic, 1, 8, f) == 8 && !memcmp(magic, CACHE_MAGIC, 8) &&
            fread(&hash, 8, 1, f) == 1 && hash == KernelHash() &&
            fread(&size, 8, 1, f) == 1 && size >= 32 && size < (256u << 20);
  if (ok) {
    data.resize((size_t) size);
    ok = fread(data.data(), 1, data.size(), f) == data.size();
  }
  fclose(f);
  /* Check the driver header ourselves (VkPipelineCacheHeaderVersionOne):
   * some drivers do not cope well with data from another driver version. */
  if (ok) {
    uint32_t hdr[4];
    memcpy(hdr, data.data(), sizeof(hdr));
    ok = hdr[0] >= 32 && hdr[1] == 1 /* VK_PIPELINE_CACHE_HEADER_VERSION_ONE */ &&
         hdr[2] == m_props.vendorID && hdr[3] == m_props.deviceID &&
         !memcmp(data.data() + 16, m_props.pipelineCacheUUID, VK_UUID_SIZE);
  }
  if (!ok) {
    data.clear();
    m_cache_state = "stale";
  } else {
    m_cache_state = "hit";
  }
  return data;
}

void VulkanBackend::savePipelineCache(VkPipelineCache cache, size_t loaded_bytes)
{
  const PathString path = CacheFile(m_props);
  if (path.empty())
    return;
  size_t size = 0;
  if (vk.vkGetPipelineCacheData(m_device, cache, &size, nullptr) != VK_SUCCESS ||
      size < 32 || size == loaded_bytes)
    return; /* nothing new to store */
  std::vector<char> data(size);
  if (vk.vkGetPipelineCacheData(m_device, cache, &size, data.data()) != VK_SUCCESS)
    return;
  data.resize(size);
  /* write next to the target, then rename, so a crash or a second PyMOL
   * never leaves a half written file behind */
  const PathString tmp = path + PATH_LIT(".tmp");
  FILE* f = OpenFile(tmp, true);
  if (!f)
    return;
  const uint64_t hash = KernelHash(), n = size;
  bool ok = fwrite(CACHE_MAGIC, 1, 8, f) == 8 && fwrite(&hash, 8, 1, f) == 1 &&
            fwrite(&n, 8, 1, f) == 1 &&
            fwrite(data.data(), 1, data.size(), f) == data.size();
  ok = (fclose(f) == 0) && ok;
#ifdef _WIN32
  ok = ok && MoveFileExW(tmp.c_str(), path.c_str(), MOVEFILE_REPLACE_EXISTING);
  if (!ok)
    _wremove(tmp.c_str());
#else
  ok = ok && rename(tmp.c_str(), path.c_str()) == 0;
  if (!ok)
    remove(tmp.c_str());
#endif
  if (ok)
    m_cache_bytes = size;
  if (ok && m_cache_state.find("saved") == std::string::npos)
    m_cache_state += ", saved";
}

void VulkanBackend::releaseBuffers()
{
  for (auto& b : m_bufs)
    destroyBuffer(b);
  for (auto& b : m_step_params)
    destroyBuffer(b);
  destroyBuffer(m_readback);
  for (auto& b : m_staging)
    destroyBuffer(b);
}

void VulkanBackend::shutdown()
{
  if (m_device) {
    releaseBuffers();
    if (m_fence) vk.vkDestroyFence(m_device, m_fence, nullptr);
    if (m_cmdpool) vk.vkDestroyCommandPool(m_device, m_cmdpool, nullptr);
    if (m_pool) vk.vkDestroyDescriptorPool(m_device, m_pool, nullptr);
    for (auto& kv : m_pipelines)
      vk.vkDestroyPipeline(m_device, kv.second, nullptr);
    m_pipelines.clear();
    if (m_cache) vk.vkDestroyPipelineCache(m_device, m_cache, nullptr);
    if (m_layout) vk.vkDestroyPipelineLayout(m_device, m_layout, nullptr);
    if (m_dsl) vk.vkDestroyDescriptorSetLayout(m_device, m_dsl, nullptr);
    if (m_shader) vk.vkDestroyShaderModule(m_device, m_shader, nullptr);
    vk.vkDestroyDevice(m_device, nullptr);
    m_device = VK_NULL_HANDLE;
  }
  if (m_instance && vk.vkDestroyInstance) {
    vk.vkDestroyInstance(m_instance, nullptr);
    m_instance = VK_NULL_HANDLE;
  }
  /* the loader library stays loaded: unloading drivers at exit is fragile */
}

int VulkanBackend::findMemoryType(uint32_t bits, VkMemoryPropertyFlags want) const
{
  for (uint32_t i = 0; i < m_memprops.memoryTypeCount; ++i)
    if ((bits & (1u << i)) &&
        (m_memprops.memoryTypes[i].propertyFlags & want) == want)
      return (int) i;
  return -1;
}

/* The per-pixel buffers of a render (see render) must each fit in one
 * storage buffer binding, and together in half of the largest device local
 * heap, leaving the rest for the scene, the display and other programs. */
size_t VulkanBackend::maxPixels(const Frame& f) const
{
  VkDeviceSize heap = 0;
  for (uint32_t h = 0; h < m_memprops.memoryHeapCount; ++h)
    if (m_memprops.memoryHeaps[h].flags & VK_MEMORY_HEAP_DEVICE_LOCAL_BIT)
      heap = std::max(heap, m_memprops.memoryHeaps[h].size);
  /* image, depth, edging, delta, depth2, antialias output */
  const VkDeviceSize per_pix = 12 + (f.outline_pass ? 12 : 0) + (f.outline_fog ? 4 : 0) +
                               (f.anti_mag ? 4 : 0);
  const VkDeviceSize largest = f.outline_pass ? 12 : 4;
  const VkDeviceSize fixed = VkDeviceSize(128) << 20; /* edge list, slack */
  VkDeviceSize n = m_props.limits.maxStorageBufferRange / largest;
  if (heap / 2 > fixed)
    n = std::min(n, (heap / 2 - fixed) / per_pix);
  /* pixel indices are 32-bit signed ints in the kernel (3 per pixel in delta) */
  n = std::min(n, VkDeviceSize(0x7FFFFFFF) / 3);
  const char* env = getenv("PYMOL_RAY_GPU_MAX_PIXELS");
  if (env && atoll(env) > 0)
    n = std::min(n, (VkDeviceSize) atoll(env));
  return (size_t) n;
}

/* Make `b` a buffer of at least `size` bytes. A buffer kept from an earlier
 * render is reused when it has the same kind and is not much bigger than
 * needed; otherwise it is replaced. */
bool VulkanBackend::createBuffer(Buffer& b, VkDeviceSize size,
    VkBufferUsageFlags usage, bool host_visible, std::string& error)
{
  if (!size)
    size = 16;
  if (b.buffer && b.usage == usage && b.host_visible == host_visible && size <= b.size &&
      b.size <= 2 * size + (VkDeviceSize(1) << 20))
    return true;
  destroyBuffer(b);
  ++m_new_buffers;
  b.size = size;
  b.usage = usage;
  b.host_visible = host_visible;
  VkBufferCreateInfo bci{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
  bci.size = b.size;
  bci.usage = usage;
  bci.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
  VKCHECK(vk.vkCreateBuffer(m_device, &bci, nullptr, &b.buffer), "vkCreateBuffer");

  VkMemoryRequirements req;
  vk.vkGetBufferMemoryRequirements(m_device, b.buffer, &req);

  int type = -1;
  if (host_visible) {
    type = findMemoryType(req.memoryTypeBits,
        VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT |
            VK_MEMORY_PROPERTY_HOST_CACHED_BIT);
    if (type < 0)
      type = findMemoryType(req.memoryTypeBits, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
                                                    VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
  } else {
    type = findMemoryType(req.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
    if (type < 0)
      type = findMemoryType(req.memoryTypeBits, 0);
  }
  if (type < 0) {
    error = "no suitable Vulkan memory type";
    return false;
  }

  VkMemoryAllocateInfo mai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
  mai.allocationSize = req.size;
  mai.memoryTypeIndex = (uint32_t) type;
  VKCHECK(vk.vkAllocateMemory(m_device, &mai, nullptr, &b.memory),
      "vkAllocateMemory");
  VKCHECK(vk.vkBindBufferMemory(m_device, b.buffer, b.memory, 0),
      "vkBindBufferMemory");

  if (m_memprops.memoryTypes[type].propertyFlags & VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT)
    VKCHECK(vk.vkMapMemory(m_device, b.memory, 0, VK_WHOLE_SIZE, 0, &b.mapped),
        "vkMapMemory");
  return true;
}

void VulkanBackend::destroyBuffer(Buffer& b)
{
  if (b.mapped)
    vk.vkUnmapMemory(m_device, b.memory);
  if (b.buffer)
    vk.vkDestroyBuffer(m_device, b.buffer, nullptr);
  if (b.memory)
    vk.vkFreeMemory(m_device, b.memory, nullptr);
  b = Buffer{};
}

/* Create a device buffer holding `data`. When the device memory is not
 * mappable, the data goes through a staging buffer copied in the command
 * buffer. */
bool VulkanBackend::upload(Buffer& dst, const void* data, size_t bytes,
    VkBufferUsageFlags usage, std::vector<Buffer>& staging,
    std::vector<VkBufferCopy>& copies, std::vector<std::pair<Buffer*, Buffer*>>& pairs,
    std::string& error)
{
  if (!createBuffer(dst, bytes, usage | VK_BUFFER_USAGE_TRANSFER_DST_BIT, false, error))
    return false;
  if (!bytes)
    return true;
  if (dst.mapped) {
    memcpy(dst.mapped, data, bytes);
    return true;
  }
  const size_t si = pairs.size();
  if (si >= staging.size()) {
    error = "too many staging buffers";
    return false;
  }
  Buffer& s = staging[si];
  if (!createBuffer(s, bytes, VK_BUFFER_USAGE_TRANSFER_SRC_BIT, true, error))
    return false;
  memcpy(s.mapped, data, bytes);
  VkBufferCopy c{0, 0, bytes};
  copies.push_back(c);
  pairs.emplace_back(&s, &dst);
  return true;
}

bool VulkanBackend::render(const Frame& f, std::string& error)
{
  using pclock = std::chrono::steady_clock;
  auto ms_since = [](pclock::time_point t) {
    return std::chrono::duration<double, std::milli>(pclock::now() - t).count();
  };
  auto tp = pclock::now();
  double p_alloc = 0, p_desc = 0, p_upload = 0, p_trace = 0, p_edge = 0, p_final = 0,
         p_read = 0, p_free = 0;
  const size_t npix = f.width * f.height;
  const VkBufferUsageFlags SSBO = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT;

  m_new_buffers = 0;
  m_new_pipelines = 0;
  m_pipeline_ms = 0;
  Buffer* bufs = m_bufs;
  Buffer* step_params = m_step_params;
  Buffer& readback = m_readback;
  std::vector<Buffer>& staging = m_staging;
  if (staging.size() < 32)
    staging.resize(32); /* pairs keep pointers into it: never reallocate */
  std::vector<VkBufferCopy> copies;
  std::vector<std::pair<Buffer*, Buffer*>> pairs;
  bool ok = true;

  /* empty light arrays still need a valid binding */
  static const GPrim dummy_prim{};
  static const GNode dummy_node{};
  static const GLight dummy_light{};
  const bool have_light = !f.light_prims.empty();
  const bool have_lights = !f.lights.empty();

  /* bufs[B_PARAMS] stays empty: each step binds its own parameters */
  GParams step_p[S_COUNT];
  for (int st = 0; st < S_COUNT; ++st) {
    step_p[st] = f.params;
    step_p[st].dims[2] = st;
    ok = ok && upload(step_params[st], &step_p[st], sizeof(GParams),
                   VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT, staging, copies, pairs, error);
  }
  ok = ok && upload(bufs[B_CAM_PRIMS], f.cam_prims.data(),
                 f.cam_prims.size() * sizeof(GPrim), SSBO, staging, copies, pairs, error);
  ok = ok && upload(bufs[B_CAM_NODES], f.cam_nodes.data(),
                 f.cam_nodes.size() * sizeof(GNode), SSBO, staging, copies, pairs, error);
  ok = ok && upload(bufs[B_LIGHT_PRIMS], have_light ? (const void*) f.light_prims.data() : &dummy_prim,
                 have_light ? f.light_prims.size() * sizeof(GPrim) : sizeof(GPrim), SSBO,
                 staging, copies, pairs, error);
  ok = ok && upload(bufs[B_LIGHT_NODES], have_light ? (const void*) f.light_nodes.data() : &dummy_node,
                 have_light ? f.light_nodes.size() * sizeof(GNode) : sizeof(GNode), SSBO,
                 staging, copies, pairs, error);
  ok = ok && upload(bufs[B_LIGHTS], have_lights ? (const void*) f.lights.data() : &dummy_light,
                 have_lights ? f.lights.size() * sizeof(GLight) : sizeof(GLight), SSBO,
                 staging, copies, pairs, error);
  ok = ok && upload(bufs[B_SHADES], f.shades.data(), f.shades.size() * sizeof(GShade),
                 SSBO, staging, copies, pairs, error);
  {
    static const uint32_t dummy_glyph = 0;
    const bool have_glyphs = !f.glyphs.empty();
    ok = ok && upload(bufs[B_GLYPHS], have_glyphs ? (const void*) f.glyphs.data() : &dummy_glyph,
                   have_glyphs ? f.glyphs.size() * 4 : 4, SSBO, staging, copies, pairs, error);
  }
  ok = ok && createBuffer(bufs[B_IMAGE], npix * 4,
                 SSBO | VK_BUFFER_USAGE_TRANSFER_SRC_BIT, false, error);
  ok = ok && createBuffer(bufs[B_DEPTH], npix * 4,
                 SSBO | VK_BUFFER_USAGE_TRANSFER_DST_BIT, false, error);
  ok = ok && createBuffer(bufs[B_DELTA], f.outline_pass ? npix * 12 : 16, SSBO, false,
                 error);
  ok = ok && createBuffer(bufs[B_DEPTH2], f.outline_fog ? npix * 4 : 16,
                 SSBO | VK_BUFFER_USAGE_TRANSFER_SRC_BIT, false, error);
  ok = ok && createBuffer(bufs[B_EDGING], npix * 4,
                 SSBO | VK_BUFFER_USAGE_TRANSFER_DST_BIT, false, error);
  /* with the antialias step only the final, downsampled image comes back */
  const int anti_mag = f.anti_mag;
  const uint32_t anti_w = anti_mag ? (uint32_t) (f.width / anti_mag - 2) : 0;
  const uint32_t anti_h = anti_mag ? (uint32_t) (f.height / anti_mag - 2) : 0;
  const size_t out_pix = anti_mag ? (size_t) anti_w * anti_h : npix;
  ok = ok && createBuffer(bufs[B_ANTI], anti_mag ? out_pix * 4 : 16,
                 SSBO | VK_BUFFER_USAGE_TRANSFER_SRC_BIT, false, error);
  ok = ok && createBuffer(readback, out_pix * 4, VK_BUFFER_USAGE_TRANSFER_DST_BIT, true,
                 error);
  /* Edge pass work list (PYMOL_RAY_GPU_EDGE_LIST=0: the older pass that
   * traces in place, one thread per pixel). Each band first lists its edge
   * pixels, then traces their samples one per thread, so the GPU is not
   * left mostly idle by the few pixels that are edges. */
  const char* el_env = getenv("PYMOL_RAY_GPU_EDGE_LIST");
  const bool edge_list = f.edge_pass && !(el_env && el_env[0] == '0');
  const uint32_t list_cap = edge_list ? (uint32_t) std::min<size_t>(npix, 1u << 22) : 1;
  ok = ok && createBuffer(bufs[B_EDGE_LIST], 4 * (8 + (VkDeviceSize) list_cap),
                 SSBO | VK_BUFFER_USAGE_INDIRECT_BUFFER_BIT |
                     VK_BUFFER_USAGE_TRANSFER_DST_BIT, false, error);
  ok = ok && createBuffer(bufs[B_EDGE_SAMPLES], 16 * (VkDeviceSize) list_cap, SSBO, false,
                 error);

  /* the pipeline of every step this render runs */
  VkPipeline pipes[S_COUNT] = {};
  {
    const bool spec = Specialize();
    bool used[S_COUNT] = {};
    used[S_TRACE] = true;
    if (f.edge_pass) {
      if (edge_list)
        used[S_EDGE_FIND] = used[S_EDGE_ARGS] = used[S_EDGE_SAMPLE] =
            used[S_EDGE_MERGE] = true;
      else
        used[S_EDGE] = true;
    }
    if (f.outline_pass)
      used[S_OUTLINE_DELTA] = used[S_OUTLINE_FILL] = used[S_OUTLINE_DRAW] = true;
    if (anti_mag)
      used[S_ANTI] = true;
    for (int st = 0; ok && st < S_COUNT; ++st) {
      if (!used[st])
        continue;
      pipes[st] = spec ? getPipeline(st, f.features, error)
                       : getPipeline(-1, 0xFFFFFFFFu, error);
      ok = pipes[st] != VK_NULL_HANDLE;
    }
    if (ok && m_new_pipelines && m_cache)
      savePipelineCache(m_cache, m_cache_bytes);
  }

  p_alloc = ms_since(tp);
  tp = pclock::now();
  VkDescriptorSet sets[S_COUNT] = {};
  if (ok) {
    vk.vkResetDescriptorPool(m_device, m_pool, 0);
    VkDescriptorSetLayout layouts[S_COUNT];
    for (int st = 0; st < S_COUNT; ++st)
      layouts[st] = m_dsl;
    VkDescriptorSetAllocateInfo dsai{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
    dsai.descriptorPool = m_pool;
    dsai.descriptorSetCount = S_COUNT;
    dsai.pSetLayouts = layouts;
    VkResult r = vk.vkAllocateDescriptorSets(m_device, &dsai, sets);
    if (r != VK_SUCCESS) {
      error = "vkAllocateDescriptorSets failed";
      ok = false;
    }
  }

  if (ok) {
    for (int s = 0; s < S_COUNT; ++s) {
      VkDescriptorBufferInfo infos[B_COUNT];
      VkWriteDescriptorSet writes[B_COUNT];
      for (int i = 0; i < B_COUNT; ++i) {
        const Buffer& b = (i == B_PARAMS) ? step_params[s] : bufs[i];
        infos[i] = {b.buffer, 0, VK_WHOLE_SIZE};
        writes[i] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET};
        writes[i].dstSet = sets[s];
        writes[i].dstBinding = (uint32_t) i;
        writes[i].descriptorCount = 1;
        writes[i].descriptorType = (i == B_PARAMS) ? VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER
                                                   : VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        writes[i].pBufferInfo = &infos[i];
      }
      vk.vkUpdateDescriptorSets(m_device, B_COUNT, writes, 0, nullptr);
    }
  }

  /*
   * Long passes are split into bands of rows, each its own submission that
   * the host waits for, so no single GPU call runs long enough to trip a
   * driver watchdog (Windows resets the GPU after about 2 s, TDR). Band
   * heights adapt to the measured time per band, aiming at kBandTarget
   * seconds and growing at most 1.5x per band, so a dense region after an
   * empty one cannot produce a long band. PYMOL_RAY_GPU_BAND_ROWS forces a
   * fixed band height (for testing).
   */
  const double kBandTarget = 0.1;
  const uint32_t kFirstBandPixels = 1u << 16;
  uint32_t fixed_rows = 0;
  if (const char* env = getenv("PYMOL_RAY_GPU_BAND_ROWS"))
    fixed_rows = (uint32_t) std::max(0, atoi(env));

  VkCommandBuffer cmd = VK_NULL_HANDLE;
  if (ok) {
    vk.vkResetCommandPool(m_device, m_cmdpool, 0);
    VkCommandBufferAllocateInfo cbai{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
    cbai.commandPool = m_cmdpool;
    cbai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
    cbai.commandBufferCount = 1;
    if (vk.vkAllocateCommandBuffers(m_device, &cbai, &cmd) != VK_SUCCESS) {
      error = "vkAllocateCommandBuffers failed";
      ok = false;
    }
  }

  auto barrier = [&](VkAccessFlags src, VkAccessFlags dst,
                     VkPipelineStageFlags s1, VkPipelineStageFlags s2) {
    VkMemoryBarrier mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
    mb.srcAccessMask = src;
    mb.dstAccessMask = dst;
    vk.vkCmdPipelineBarrier(cmd, s1, s2, 0, 1, &mb, 0, nullptr, 0, nullptr);
  };
  auto compute_barrier = [&]() {
    barrier(VK_ACCESS_SHADER_WRITE_BIT,
        VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT,
        VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT);
  };

  const uint32_t width = (uint32_t) f.width;
  const uint32_t height = (uint32_t) f.height;
  const uint32_t gx = (width + 7) / 8;

  /* bind the pipeline and the descriptor set of a step */
  auto bind_step = [&](int step) {
    vk.vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipes[step]);
    vk.vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, m_layout, 0, 1,
        &sets[step], 0, nullptr);
  };

  /* Dispatch `rows` rows starting at row y0 (rows a multiple of 8, or the
   * rest of the image). */
  auto dispatch_rows = [&](int step, uint32_t y0, uint32_t rows) {
    const int32_t origin[4] = {0, (int32_t) y0, 0, 0};
    vk.vkCmdPushConstants(cmd, m_layout, VK_SHADER_STAGE_COMPUTE_BIT, 0,
        sizeof(origin), origin);
    bind_step(step);
    vk.vkCmdDispatch(cmd, gx, (rows + 7) / 8, 1);
  };
  auto dispatch = [&](int step) { dispatch_rows(step, 0, height); };

  /* Record one command buffer with `record`, submit it and wait. Each one
   * starts with a barrier against everything submitted before it. */
  int n_submits = 0;
  auto submit = [&](const std::function<void()>& record) -> bool {
    if (!ok)
      return false;
    vk.vkResetCommandPool(m_device, m_cmdpool, 0);
    VkCommandBufferBeginInfo cbbi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
    cbbi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    vk.vkBeginCommandBuffer(cmd, &cbbi);
    barrier(VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_WRITE_BIT,
        VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT |
            VK_ACCESS_UNIFORM_READ_BIT | VK_ACCESS_TRANSFER_READ_BIT |
            VK_ACCESS_TRANSFER_WRITE_BIT,
        VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT,
        VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT);
    record();
    vk.vkEndCommandBuffer(cmd);

    VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO};
    si.commandBufferCount = 1;
    si.pCommandBuffers = &cmd;
    vk.vkResetFences(m_device, 1, &m_fence);
    VkResult r = vk.vkQueueSubmit(m_queue, 1, &si, m_fence);
    if (r == VK_SUCCESS)
      r = vk.vkWaitForFences(m_device, 1, &m_fence, VK_TRUE, UINT64_MAX);
    ++n_submits;
    if (r != VK_SUCCESS) {
      error = "GPU submission failed (VkResult " + std::to_string(r) + ")";
      ok = false;
    }
    return ok;
  };

  /* edge pass of rows [y0, y0 + rows) through the work list */
  auto edge_list_band = [&](uint32_t y0, uint32_t rows) {
    vk.vkCmdFillBuffer(cmd, bufs[B_EDGE_LIST].buffer, 0, 32, 0);
    barrier(VK_ACCESS_TRANSFER_WRITE_BIT,
        VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT,
        VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT);
    dispatch_rows(S_EDGE_FIND, y0, rows);
    compute_barrier();
    const int32_t origin[4] = {0, 0, 0, 0};
    vk.vkCmdPushConstants(cmd, m_layout, VK_SHADER_STAGE_COMPUTE_BIT, 0,
        sizeof(origin), origin);
    bind_step(S_EDGE_ARGS);
    vk.vkCmdDispatch(cmd, 1, 1, 1);
    barrier(VK_ACCESS_SHADER_WRITE_BIT,
        VK_ACCESS_INDIRECT_COMMAND_READ_BIT | VK_ACCESS_SHADER_READ_BIT,
        VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
        VK_PIPELINE_STAGE_DRAW_INDIRECT_BIT | VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT);
    bind_step(S_EDGE_SAMPLE);
    vk.vkCmdDispatchIndirect(cmd, bufs[B_EDGE_LIST].buffer, 4);
    compute_barrier();
    bind_step(S_EDGE_MERGE);
    vk.vkCmdDispatchIndirect(cmd, bufs[B_EDGE_LIST].buffer, 16);
  };

  /* Run a tracing step over the whole image in adaptive bands. */
  double longest = 0.0;
  auto run_bands = [&](int step) -> int {
    const bool listed = step == S_EDGE && edge_list;
    /* a band of the listed edge pass must fit the work list */
    const uint32_t max_rows = listed ? std::max(8u, (list_cap / std::max(width, 1u)) & ~7u)
                                     : UINT32_MAX;
    uint32_t rows = fixed_rows;
    if (!rows)
      rows = std::max(8u, kFirstBandPixels / std::max(width, 1u));
    int bands = 0;
    for (uint32_t y0 = 0; ok && y0 < height;) {
      rows = std::min(max_rows, std::max(8u, (rows + 7) & ~7u));
      const uint32_t n = std::min(rows, height - y0);
      const auto t0 = std::chrono::steady_clock::now();
      if (listed)
        submit([&]() { edge_list_band(y0, n); });
      else
        submit([&]() { dispatch_rows(step, y0, n); });
      const double dt = std::chrono::duration<double>(
          std::chrono::steady_clock::now() - t0).count();
      longest = std::max(longest, dt);
      ++bands;
      y0 += n;
      if (!fixed_rows && n == rows) {
        /* rows that would take kBandTarget at the rate just measured */
        const double want = (dt > 1e-6) ? rows * (kBandTarget / dt) : 1.5 * rows;
        rows = (uint32_t) std::max(8.0, std::min(want, 1.5 * rows));
      }
    }
    return bands;
  };

  p_desc = ms_since(tp);
  tp = pclock::now();
  /* 1. uploads */
  submit([&]() {
    for (size_t i = 0; i < pairs.size(); ++i)
      vk.vkCmdCopyBuffer(cmd, pairs[i].first->buffer, pairs[i].second->buffer, 1,
          &copies[i]);
  });

  p_upload = ms_since(tp);
  tp = pclock::now();
  /* 2. primary rays, shading and shadows */
  const int trace_bands = run_bands(S_TRACE);
  p_trace = ms_since(tp);
  tp = pclock::now();

  /* 3. edge oversampling: reads a frozen copy of the pass 1 image */
  int edge_bands = 0;
  if (f.edge_pass) {
    submit([&]() {
      VkBufferCopy c{0, 0, (VkDeviceSize) (npix * 4)};
      vk.vkCmdCopyBuffer(cmd, bufs[B_IMAGE].buffer, bufs[B_EDGING].buffer, 1, &c);
    });
    edge_bands = run_bands(S_EDGE);
  }
  p_edge = ms_since(tp);
  tp = pclock::now();

  /* 4. outlines (image space, cheap) and read back */
  submit([&]() {
    if (f.outline_pass) {
      /* ray_trace_mode: gradients, optional depth fill, then outlines */
      dispatch(S_OUTLINE_DELTA);
      if (f.outline_fog) {
        const VkBufferCopy dc{0, 0, (VkDeviceSize) (npix * 4)};
        for (int pass = 0; pass < 3; ++pass) {
          compute_barrier();
          dispatch(S_OUTLINE_FILL);
          barrier(VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_SHADER_READ_BIT,
              VK_ACCESS_TRANSFER_READ_BIT | VK_ACCESS_TRANSFER_WRITE_BIT,
              VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT);
          vk.vkCmdCopyBuffer(cmd, bufs[B_DEPTH2].buffer, bufs[B_DEPTH].buffer, 1, &dc);
          barrier(VK_ACCESS_TRANSFER_WRITE_BIT,
              VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT,
              VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT);
        }
      }
      compute_barrier();
      dispatch(S_OUTLINE_DRAW);
    }
    if (anti_mag) {
      /* antialias: one thread per final pixel, mag in the push constant */
      compute_barrier();
      const int32_t origin[4] = {0, 0, anti_mag, 0};
      vk.vkCmdPushConstants(cmd, m_layout, VK_SHADER_STAGE_COMPUTE_BIT, 0,
          sizeof(origin), origin);
      bind_step(S_ANTI);
      vk.vkCmdDispatch(cmd, (anti_w + 7) / 8, (anti_h + 7) / 8, 1);
    }
    barrier(VK_ACCESS_SHADER_WRITE_BIT, VK_ACCESS_TRANSFER_READ_BIT,
        VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT);
    VkBufferCopy c{0, 0, (VkDeviceSize) (out_pix * 4)};
    vk.vkCmdCopyBuffer(cmd, bufs[anti_mag ? B_ANTI : B_IMAGE].buffer, readback.buffer, 1,
        &c);
    barrier(VK_ACCESS_TRANSFER_WRITE_BIT, VK_ACCESS_HOST_READ_BIT,
        VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_HOST_BIT);
  });

  p_final = ms_since(tp);
  tp = pclock::now();
  if (ok)
    memcpy(anti_mag ? f.anti_image : f.image, readback.mapped, out_pix * 4);
  p_read = ms_since(tp);
  tp = pclock::now();

  {
    char buf[256];
    snprintf(buf, sizeof(buf),
        "%d trace band(s), %d edge band(s)%s, %d submissions, longest %4.3f sec%s,"
        " features %04x%s, %d new pipeline(s) %.0f ms",
        trace_bands, edge_bands, edge_list ? " (work list)" : "", n_submits, longest,
        anti_mag ? ", antialias on the GPU" : "", Specialize() ? f.features : 0xFFFFu,
        m_no_fma ? " no-FMA" : "", m_new_pipelines, m_pipeline_ms);
    m_stats = buf;
  }

  /* keep the buffers for the next render, unless they hold more than
   * 2 GB or a quarter of the GPU's largest memory heap, the render failed,
   * or PYMOL_RAY_GPU_KEEP_BUFFERS=0 */
  VkDeviceSize kept = m_readback.size;
  bool released = false;
  {
    for (auto& b : m_bufs)
      kept += b.size;
    for (auto& b : m_staging)
      kept += b.size;
    const char* keep_env = getenv("PYMOL_RAY_GPU_KEEP_BUFFERS");
    VkDeviceSize heap = 0;
    for (uint32_t h = 0; h < m_memprops.memoryHeapCount; ++h)
      if (m_memprops.memoryHeaps[h].flags & VK_MEMORY_HEAP_DEVICE_LOCAL_BIT)
        heap = std::max(heap, m_memprops.memoryHeaps[h].size);
    const VkDeviceSize limit = std::min(VkDeviceSize(2) << 30, std::max(heap / 4,
                                                                    VkDeviceSize(256) << 20));
    if (!ok || kept > limit || (keep_env && keep_env[0] == '0')) {
      releaseBuffers();
      released = true;
    }
  }
  p_free = ms_since(tp);
  {
    char buf[256];
    snprintf(buf, sizeof(buf),
        "alloc %.1f desc %.1f upload %.1f trace %.1f edge %.1f final %.1f read %.1f"
        " free %.1f | upload MB %.1f, %d new buffers, %.0f MB %s",
        p_alloc, p_desc, p_upload, p_trace, p_edge, p_final, p_read, p_free,
        (f.cam_prims.size() * sizeof(GPrim) + f.cam_nodes.size() * sizeof(GNode) +
            f.light_prims.size() * sizeof(GPrim) + f.light_nodes.size() * sizeof(GNode) +
            f.shades.size() * sizeof(GShade) + f.glyphs.size() * 4) / 1048576.0,
        m_new_buffers, kept / 1048576.0, released ? "released" : "kept");
    m_profile = buf;
  }
  return ok;
}

} // namespace

/*
 * Setting up Vulkan (loader, instance, device, kernel pipeline) takes from a
 * few hundred ms to seconds. StartVulkanBackendInit runs it on a background
 * thread as soon as `ray_gpu` is turned on, so the first `ray` usually finds
 * the GPU ready. GetVulkanBackend waits for that thread, or does the work
 * itself if nothing started it.
 *
 * The state is never freed: a background init may still be running while
 * the process exits, and its mutex must outlive it. The backend is released
 * by ShutdownVulkanBackend, which RayGPU.cpp runs from Python's exit hooks,
 * while the driver is still loaded. Releasing it later, from a C++ static
 * destructor, crashes on Windows because the driver is already torn down.
 */
namespace
{
struct InitState {
  std::mutex mutex;
  std::condition_variable cv;
  bool started = false;
  bool done = false;
  bool background = false;
  VulkanBackend* backend = nullptr;
  std::string error;
};

InitState& State()
{
  static InitState* s = new InitState;
  return *s;
}

void RunInit()
{
  auto* b = new VulkanBackend;
  std::string error;
  const bool ok = b->init(error);
  if (!ok) {
    delete b;
    b = nullptr;
  }
  InitState& st = State();
  {
    std::lock_guard<std::mutex> lock(st.mutex);
    st.backend = b;
    st.error = error;
    st.done = true;
  }
  st.cv.notify_all();
}

} // namespace

void ShutdownVulkanBackend()
{
  InitState& st = State();
  std::unique_lock<std::mutex> lock(st.mutex);
  if (!st.started)
    return;
  /* let a background init finish before releasing what it made */
  st.cv.wait(lock, [&] { return st.done; });
  if (const char* v = getenv("PYMOL_RAY_GPU_EXIT"))
    if (!strcmp(v, "leak"))
      return; /* debugging aid: leave the device to the OS */
  delete st.backend;
  st.backend = nullptr;
  st.error = "GPU backend was shut down";
}

void StartVulkanBackendInit()
{
  if (const char* v = getenv("PYMOL_RAY_GPU_PREWARM"))
    if (!strcmp(v, "0") || !strcmp(v, "off"))
      return;
  InitState& st = State();
  {
    std::lock_guard<std::mutex> lock(st.mutex);
    if (st.started)
      return;
    st.started = true;
    st.background = true;
  }
  try {
    std::thread(RunInit).detach();
  } catch (...) {
    /* no thread: the first render will initialize */
    std::lock_guard<std::mutex> lock(st.mutex);
    st.started = false;
    st.background = false;
  }
}

Backend* GetVulkanBackend(std::string& error, double* waited_ms, bool* background)
{
  InitState& st = State();
  const auto t0 = std::chrono::steady_clock::now();
  bool run_here = false;
  {
    std::lock_guard<std::mutex> lock(st.mutex);
    if (!st.started) {
      st.started = true;
      run_here = true;
    }
  }
  if (run_here)
    RunInit();
  std::unique_lock<std::mutex> lock(st.mutex);
  st.cv.wait(lock, [&] { return st.done; });
  if (waited_ms)
    *waited_ms =
        std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0)
            .count();
  if (background)
    *background = st.background;
  if (!st.backend)
    error = st.error;
  return st.backend;
}

} // namespace raygpu

#endif /* _PYMOL_RAY_GPU */
