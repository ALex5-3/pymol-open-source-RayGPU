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
#include <cstdlib>
#include <cstring>
#include <functional>
#include <memory>
#include <mutex>

#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#else
#include <dlfcn.h>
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
  S_COUNT
};

class VulkanBackend : public Backend
{
public:
  ~VulkanBackend() override { shutdown(); }

  bool init(std::string& error);
  const std::string& deviceName() const override { return m_name; }
  std::string lastStats() const override { return m_stats; }
  bool render(const Frame& frame, std::string& error) override;

private:
  bool loadLoader(std::string& error);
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
  VkPipeline m_pipeline = VK_NULL_HANDLE;
  VkDescriptorPool m_pool = VK_NULL_HANDLE;
  VkCommandPool m_cmdpool = VK_NULL_HANDLE;
  VkFence m_fence = VK_NULL_HANDLE;
  std::string m_stats;
  std::string m_name;
  std::string m_device_list;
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
  if (!loadLoader(error))
    return false;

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
  vk.vkGetPhysicalDeviceMemoryProperties(m_phys, &m_memprops);

  /* device (enable portability subset when the driver requires it) */
  std::vector<const char*> dev_ext;
  {
    uint32_t n = 0;
    vk.vkEnumerateDeviceExtensionProperties(m_phys, nullptr, &n, nullptr);
    std::vector<VkExtensionProperties> props(n);
    vk.vkEnumerateDeviceExtensionProperties(m_phys, nullptr, &n, props.data());
    for (auto& p : props)
      if (!strcmp(p.extensionName, "VK_KHR_portability_subset"))
        dev_ext.push_back("VK_KHR_portability_subset");
  }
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
  VKCHECK(vk.vkCreateDevice(m_phys, &dci, nullptr, &m_device), "vkCreateDevice");

#define LOADD(name) vk.name = (PFN_##name) vk.vkGetDeviceProcAddr(m_device, #name)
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
  LOADD(vkCreateFence);
  LOADD(vkDestroyFence);
  LOADD(vkResetFences);
  LOADD(vkWaitForFences);
  LOADD(vkQueueSubmit);
#undef LOADD

  vk.vkGetDeviceQueue(m_device, m_queue_family, 0, &m_queue);

  /* pipeline */
  VkShaderModuleCreateInfo smci{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
  smci.codeSize = RayGPUKernelSpvWords * 4;
  smci.pCode = RayGPUKernelSpv;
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

  VkComputePipelineCreateInfo cpci{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};
  cpci.stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
  cpci.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
  cpci.stage.module = m_shader;
  cpci.stage.pName = "main";
  cpci.layout = m_layout;
  VKCHECK(vk.vkCreateComputePipelines(
              m_device, VK_NULL_HANDLE, 1, &cpci, nullptr, &m_pipeline),
      "vkCreateComputePipelines");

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
  return true;
}

void VulkanBackend::shutdown()
{
  if (m_device) {
    if (m_fence) vk.vkDestroyFence(m_device, m_fence, nullptr);
    if (m_cmdpool) vk.vkDestroyCommandPool(m_device, m_cmdpool, nullptr);
    if (m_pool) vk.vkDestroyDescriptorPool(m_device, m_pool, nullptr);
    if (m_pipeline) vk.vkDestroyPipeline(m_device, m_pipeline, nullptr);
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

bool VulkanBackend::createBuffer(Buffer& b, VkDeviceSize size,
    VkBufferUsageFlags usage, bool host_visible, std::string& error)
{
  b.size = size ? size : 16;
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
  staging.emplace_back();
  Buffer& s = staging.back();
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
  const size_t npix = f.width * f.height;
  const VkBufferUsageFlags SSBO = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT;

  Buffer bufs[B_COUNT];
  Buffer step_params[S_COUNT], readback;
  std::vector<Buffer> staging;
  staging.reserve(32); /* pairs keep pointers into it: never reallocate */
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
  ok = ok && createBuffer(readback, npix * 4, VK_BUFFER_USAGE_TRANSFER_DST_BIT, true, error);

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

  /* Dispatch `rows` rows starting at row y0 (rows a multiple of 8, or the
   * rest of the image). */
  auto dispatch_rows = [&](int step, uint32_t y0, uint32_t rows) {
    const int32_t origin[4] = {0, (int32_t) y0, 0, 0};
    vk.vkCmdPushConstants(cmd, m_layout, VK_SHADER_STAGE_COMPUTE_BIT, 0,
        sizeof(origin), origin);
    vk.vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, m_layout, 0, 1,
        &sets[step], 0, nullptr);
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
    vk.vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, m_pipeline);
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

  /* Run a tracing step over the whole image in adaptive bands. */
  double longest = 0.0;
  auto run_bands = [&](int step) -> int {
    uint32_t rows = fixed_rows;
    if (!rows)
      rows = std::max(8u, kFirstBandPixels / std::max(width, 1u));
    int bands = 0;
    for (uint32_t y0 = 0; ok && y0 < height;) {
      rows = std::max(8u, (rows + 7) & ~7u);
      const uint32_t n = std::min(rows, height - y0);
      const auto t0 = std::chrono::steady_clock::now();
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

  /* 1. uploads */
  submit([&]() {
    for (size_t i = 0; i < pairs.size(); ++i)
      vk.vkCmdCopyBuffer(cmd, pairs[i].first->buffer, pairs[i].second->buffer, 1,
          &copies[i]);
  });

  /* 2. primary rays, shading and shadows */
  const int trace_bands = run_bands(S_TRACE);

  /* 3. edge oversampling: reads a frozen copy of the pass 1 image */
  int edge_bands = 0;
  if (f.edge_pass) {
    submit([&]() {
      VkBufferCopy c{0, 0, (VkDeviceSize) (npix * 4)};
      vk.vkCmdCopyBuffer(cmd, bufs[B_IMAGE].buffer, bufs[B_EDGING].buffer, 1, &c);
    });
    edge_bands = run_bands(S_EDGE);
  }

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
    barrier(VK_ACCESS_SHADER_WRITE_BIT, VK_ACCESS_TRANSFER_READ_BIT,
        VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT);
    VkBufferCopy c{0, 0, (VkDeviceSize) (npix * 4)};
    vk.vkCmdCopyBuffer(cmd, bufs[B_IMAGE].buffer, readback.buffer, 1, &c);
    barrier(VK_ACCESS_TRANSFER_WRITE_BIT, VK_ACCESS_HOST_READ_BIT,
        VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_HOST_BIT);
  });

  if (ok)
    memcpy(f.image, readback.mapped, npix * 4);

  {
    char buf[160];
    snprintf(buf, sizeof(buf),
        "%d trace band(s), %d edge band(s), %d submissions, longest %4.3f sec",
        trace_bands, edge_bands, n_submits, longest);
    m_stats = buf;
  }

  for (auto& b : bufs)
    destroyBuffer(b);
  for (int st = 0; st < S_COUNT; ++st)
    destroyBuffer(step_params[st]);
  destroyBuffer(readback);
  for (auto& s : staging)
    destroyBuffer(s);
  return ok;
}

} // namespace

/*
 * The backend is released by ShutdownVulkanBackend, which RayGPU.cpp runs
 * from Python's exit hooks while the driver is still loaded. Releasing it
 * later, from a C++ static destructor, crashes on Windows at process exit
 * because the driver is already torn down by then.
 */
static std::mutex& BackendMutex()
{
  static std::mutex* m = new std::mutex; /* never freed, see above */
  return *m;
}
static VulkanBackend* s_backend = nullptr;
static bool s_tried = false;
static std::string* s_init_error = nullptr;

Backend* GetVulkanBackend(std::string& error)
{
  std::lock_guard<std::mutex> lock(BackendMutex());
  if (!s_tried) {
    s_tried = true;
    s_init_error = new std::string;
    auto* b = new VulkanBackend;
    if (b->init(*s_init_error))
      s_backend = b;
    else
      delete b;
  }
  if (!s_backend)
    error = s_init_error ? *s_init_error : "GPU backend was shut down";
  return s_backend;
}

void ShutdownVulkanBackend()
{
  std::lock_guard<std::mutex> lock(BackendMutex());
  s_tried = true;
  delete s_backend;
  s_backend = nullptr;
  if (s_init_error)
    *s_init_error = "GPU backend was shut down";
}

} // namespace raygpu

#endif /* _PYMOL_RAY_GPU */
