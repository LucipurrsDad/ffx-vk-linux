// Frame generation smoke test: AMD's frame generation swapchain and context through the bridge, on a headless Vulkan
// surface (VK_EXT_headless_surface). Renders N real frames and checks that the swapchain presented generated ones too.
//
//   fgsmoke <SDK DLL directory> [--frames N] [--fsr3] [--validate] [--context-only]
//
// --context-only creates only the frame generation context (all its pipelines), no surface or swapchain: for drivers
// without VK_EXT_headless_surface.
//
// --fsr3 asks for FSR 3 frame generation instead of the SDK's first choice (FSR Frame Generation 4 on RDNA 4).
#include "ffx_vk_linux.h"
#include "ffx_framegeneration.h"
#include "vk/ffx_api_framegeneration_vk.h"
#include "fsr4_vulkan_features.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <string>
#include <cstdlib>
#include <mutex>
#include <thread>
#include <vector>

namespace {
std::atomic<unsigned> validationErrors{0};
VKAPI_ATTR VkBool32 VKAPI_CALL validation(VkDebugUtilsMessageSeverityFlagBitsEXT severity,
        VkDebugUtilsMessageTypeFlagsEXT, const VkDebugUtilsMessengerCallbackDataEXT* data, void*) {
    if (severity & VK_DEBUG_UTILS_MESSAGE_SEVERITY_ERROR_BIT_EXT) ++validationErrors;
    std::fprintf(stderr, "[Vulkan] %s\n", data->pMessage);
    return VK_FALSE;
}

std::atomic<unsigned> generationCallbacks{0};
ffxContext frameGenerationContext = nullptr;
// The program's frame generation callback, called by the DLL (through the bridge) for each generated frame.
ffxReturnCode_t generate(ffxDispatchDescFrameGeneration* params, void* context) {
    ++generationCallbacks;
    return ffxDispatch(static_cast<ffxContext*>(context), &params->header);
}

// Vulkan queues need external synchronisation, and AMD's swapchain submits from its own threads: every submission to a
// queue goes through that queue's lock - the program's own, and the DLL's through VkQueueInfoFFXAPI::submitFunc.
enum QueueRole { kGame, kAsync, kPresent, kAcquire, kRoles };
VkQueue roleQueue[kRoles];
std::mutex* roleMutex[kRoles];
std::mutex queueMutexes[kRoles];
VkResult lockedSubmit(QueueRole role, uint32_t count, const VkSubmitInfo* submits, VkFence fence) {
    static const char* names[kRoles] = {"game", "async", "present", "acquire"};
    std::lock_guard<std::mutex> lock(*roleMutex[role]);
    ffxvkTraceSubmit(names[role], roleQueue[role], count, submits);
    return vkQueueSubmit(roleQueue[role], count, submits, fence);
}
std::atomic<int> progress{0};   // frames completed (the watchdog's view)
template <QueueRole Role>
VkResult submitFor(uint32_t count, const VkSubmitInfo* submits, VkFence fence) { return lockedSubmit(Role, count, submits, fence); }

struct Image {
    VkImage image = VK_NULL_HANDLE;
    VkDeviceMemory memory = VK_NULL_HANDLE;
    VkImageCreateInfo info{VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO};
};

bool makeImage(VkDevice device, VkPhysicalDevice gpu, VkFormat format, VkExtent2D extent, VkImageUsageFlags usage, Image& out) {
    out.info.imageType = VK_IMAGE_TYPE_2D;
    out.info.format = format;
    out.info.extent = {extent.width, extent.height, 1};
    out.info.mipLevels = 1;
    out.info.arrayLayers = 1;
    out.info.samples = VK_SAMPLE_COUNT_1_BIT;
    out.info.tiling = VK_IMAGE_TILING_OPTIMAL;
    out.info.usage = usage;
    out.info.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
    if (vkCreateImage(device, &out.info, nullptr, &out.image) != VK_SUCCESS) return false;
    VkMemoryRequirements req;
    vkGetImageMemoryRequirements(device, out.image, &req);
    VkPhysicalDeviceMemoryProperties mem;
    vkGetPhysicalDeviceMemoryProperties(gpu, &mem);
    uint32_t type = 0;
    while (type < mem.memoryTypeCount && !((req.memoryTypeBits & (1u << type)) &&
           (mem.memoryTypes[type].propertyFlags & VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT))) ++type;
    if (type == mem.memoryTypeCount) return false;
    VkMemoryAllocateInfo alloc{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
    alloc.allocationSize = req.size;
    alloc.memoryTypeIndex = type;
    return vkAllocateMemory(device, &alloc, nullptr, &out.memory) == VK_SUCCESS &&
           vkBindImageMemory(device, out.image, out.memory, 0) == VK_SUCCESS;
}

void barrier(VkCommandBuffer cmd, VkImage image, VkImageAspectFlags aspect, VkImageLayout from, VkImageLayout to) {
    VkImageMemoryBarrier b{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER};
    b.srcAccessMask = VK_ACCESS_MEMORY_WRITE_BIT;
    b.dstAccessMask = VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT;
    b.oldLayout = from;
    b.newLayout = to;
    b.srcQueueFamilyIndex = b.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    b.image = image;
    b.subresourceRange = {aspect, 0, 1, 0, 1};
    vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, 0, 0, nullptr, 0, nullptr, 1, &b);
}
} // namespace

int main(int argc, char** argv) {
    std::setvbuf(stdout, nullptr, _IONBF, 0);
    const char* directory = nullptr;
    int frames = 120;
    bool fsr3 = false, validate = false, contextOnly = false;
    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        if (arg == "--frames" && i + 1 < argc) frames = std::max(8, std::atoi(argv[++i]));
        else if (arg == "--fsr3") fsr3 = true;
        else if (arg == "--validate") validate = true;
        else if (arg == "--context-only") contextOnly = true;
        else if (!directory && arg[0] != '-') directory = argv[i];
        else { std::fprintf(stderr, "unknown or incomplete argument: %s\n", argv[i]); return 2; }
    }
    if (!directory) { std::fprintf(stderr, "fgsmoke <SDK DLL directory> [--frames N] [--fsr3] [--validate]\n"); return 2; }

    // ---- instance with a headless surface
    VkApplicationInfo app{VK_STRUCTURE_TYPE_APPLICATION_INFO};
    app.pApplicationName = "fgsmoke";
    app.apiVersion = VK_API_VERSION_1_3;
    std::vector<const char*> instanceExtensions;
    if (!contextOnly) instanceExtensions = {VK_KHR_SURFACE_EXTENSION_NAME, VK_EXT_HEADLESS_SURFACE_EXTENSION_NAME};
    const char* layer = "VK_LAYER_KHRONOS_validation";
    VkDebugUtilsMessengerCreateInfoEXT debug{VK_STRUCTURE_TYPE_DEBUG_UTILS_MESSENGER_CREATE_INFO_EXT};
    debug.messageSeverity = VK_DEBUG_UTILS_MESSAGE_SEVERITY_WARNING_BIT_EXT | VK_DEBUG_UTILS_MESSAGE_SEVERITY_ERROR_BIT_EXT;
    debug.messageType = VK_DEBUG_UTILS_MESSAGE_TYPE_GENERAL_BIT_EXT | VK_DEBUG_UTILS_MESSAGE_TYPE_VALIDATION_BIT_EXT;
    debug.pfnUserCallback = validation;
    VkInstanceCreateInfo ici{VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO};
    ici.pApplicationInfo = &app;
    if (validate) {
        instanceExtensions.push_back(VK_EXT_DEBUG_UTILS_EXTENSION_NAME);
        ici.enabledLayerCount = 1; ici.ppEnabledLayerNames = &layer;
        ici.pNext = &debug;
    }
    ici.enabledExtensionCount = uint32_t(instanceExtensions.size());
    ici.ppEnabledExtensionNames = instanceExtensions.data();
    VkInstance instance;
    if (VkResult r = vkCreateInstance(&ici, nullptr, &instance); r != VK_SUCCESS) { std::fprintf(stderr, "no instance (%d)\n", r); return 1; }

    uint32_t n = 0;
    vkEnumeratePhysicalDevices(instance, &n, nullptr);
    std::vector<VkPhysicalDevice> gpus(n);
    vkEnumeratePhysicalDevices(instance, &n, gpus.data());
    VkPhysicalDevice gpu = VK_NULL_HANDLE;
    for (auto candidate : gpus) {
        VkPhysicalDeviceProperties p{}; vkGetPhysicalDeviceProperties(candidate, &p);
        if (p.vendorID == 0x1002 && p.deviceType == VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU) { gpu = candidate; break; }
    }
    if (!gpu) { std::fprintf(stderr, "no AMD discrete GPU\n"); return 1; }
    VkPhysicalDeviceProperties props; vkGetPhysicalDeviceProperties(gpu, &props);
    std::printf("GPU: %s\n", props.deviceName);

    VkSurfaceKHR surface = VK_NULL_HANDLE;
    if (!contextOnly) {
        auto createHeadless = reinterpret_cast<PFN_vkCreateHeadlessSurfaceEXT>(vkGetInstanceProcAddr(instance, "vkCreateHeadlessSurfaceEXT"));
        VkHeadlessSurfaceCreateInfoEXT hci{VK_STRUCTURE_TYPE_HEADLESS_SURFACE_CREATE_INFO_EXT};
        if (!createHeadless || createHeadless(instance, &hci, nullptr, &surface) != VK_SUCCESS) { std::fprintf(stderr, "no headless surface\n"); return 1; }
    }

    // ---- queues: the graphics family (game + present when it has two queues), a compute-only family for async compute
    uint32_t nq = 0; vkGetPhysicalDeviceQueueFamilyProperties(gpu, &nq, nullptr);
    std::vector<VkQueueFamilyProperties> families(nq);
    vkGetPhysicalDeviceQueueFamilyProperties(gpu, &nq, families.data());
    uint32_t graphics = 0, compute = UINT32_MAX;
    while (graphics < nq && !(families[graphics].queueFlags & VK_QUEUE_GRAPHICS_BIT)) ++graphics;
    for (uint32_t f = 0; f < nq; ++f)
        if ((families[f].queueFlags & VK_QUEUE_COMPUTE_BIT) && !(families[f].queueFlags & VK_QUEUE_GRAPHICS_BIT)) { compute = f; break; }
    VkBool32 presentable = VK_FALSE, computePresentable = VK_FALSE;
    if (contextOnly) presentable = VK_TRUE;
    else vkGetPhysicalDeviceSurfaceSupportKHR(gpu, graphics, surface, &presentable);
    if (graphics == nq || !presentable) { std::fprintf(stderr, "no presentable graphics queue\n"); return 1; }
    if (compute != UINT32_MAX && !contextOnly) vkGetPhysicalDeviceSurfaceSupportKHR(gpu, compute, surface, &computePresentable);
    const uint32_t graphicsQueues = std::min(2u, families[graphics].queueCount);
    // AMD's swapchain presents and composes on a queue of its own. With a single graphics queue (RADV), that is a
    // compute queue that can present: compute queue 0 async compute, 1 present, 2 image acquire.
    const uint32_t computeQueues = compute != UINT32_MAX ? std::min(3u, families[compute].queueCount) : 0;
    // FGSMOKE_PRESENT=game: present (and acquire) on the game queue instead of a compute queue
    const bool presentOnGame = std::getenv("FGSMOKE_PRESENT") && std::strcmp(std::getenv("FGSMOKE_PRESENT"), "game") == 0;
    const bool presentOnCompute = !presentOnGame && graphicsQueues < 2 && computePresentable && computeQueues >= 2;
    const float priorities[3] = {1.f, 1.f, 1.f};
    std::vector<VkDeviceQueueCreateInfo> queueInfos;
    VkDeviceQueueCreateInfo q{VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO};
    q.queueFamilyIndex = graphics; q.queueCount = graphicsQueues; q.pQueuePriorities = priorities;
    queueInfos.push_back(q);
    if (compute != UINT32_MAX) { q.queueFamilyIndex = compute; q.queueCount = computeQueues; queueInfos.push_back(q); }

    // ---- device: the features AMD's providers use (as ffxquery) plus the swapchain
    VkPhysicalDeviceVulkan13Features f13{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES};
    VkPhysicalDeviceVulkan12Features f12{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES, &f13};
    VkPhysicalDeviceVulkan11Features f11{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_FEATURES, &f12};
    VkPhysicalDeviceFeatures2 feats{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2, &f11};
    uint32_t extensionCount = 0;
    vkEnumerateDeviceExtensionProperties(gpu, nullptr, &extensionCount, nullptr);
    std::vector<VkExtensionProperties> available(extensionCount);
    vkEnumerateDeviceExtensionProperties(gpu, nullptr, &extensionCount, available.data());
    auto supports = [&](const char* name) {
        return std::any_of(available.begin(), available.end(), [&](const auto& e) { return std::strcmp(e.extensionName, name) == 0; });
    };
    std::vector<const char*> extensions;
    if (!contextOnly) extensions.push_back(VK_KHR_SWAPCHAIN_EXTENSION_NAME);
    VkPhysicalDeviceComputeShaderDerivativesFeaturesKHR derivatives{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COMPUTE_SHADER_DERIVATIVES_FEATURES_KHR};
    if (supports(VK_KHR_COMPUTE_SHADER_DERIVATIVES_EXTENSION_NAME)) {
        extensions.push_back(VK_KHR_COMPUTE_SHADER_DERIVATIVES_EXTENSION_NAME);
        derivatives.pNext = f13.pNext; f13.pNext = &derivatives;
    }
    // FSR Frame Generation 4's optical flow uses 64-bit image atomics (SPV_EXT_shader_image_int64), as Nanite does
    VkPhysicalDeviceShaderImageAtomicInt64FeaturesEXT imageAtomic64{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_IMAGE_ATOMIC_INT64_FEATURES_EXT};
    if (supports(VK_EXT_SHADER_IMAGE_ATOMIC_INT64_EXTENSION_NAME)) {
        extensions.push_back(VK_EXT_SHADER_IMAGE_ATOMIC_INT64_EXTENSION_NAME);
        imageAtomic64.pNext = f13.pNext; f13.pNext = &imageAtomic64;
    }
    Fsr4VulkanFeatures fp8;
    fp8.append(f13, extensions, supports);
    vkGetPhysicalDeviceFeatures2(gpu, &feats);
    std::printf("64-bit image atomics: %u, int64: %u\n", imageAtomic64.shaderImageInt64Atomics, feats.features.shaderInt64);
    VkDeviceCreateInfo dci{VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO, &feats};
    dci.queueCreateInfoCount = uint32_t(queueInfos.size()); dci.pQueueCreateInfos = queueInfos.data();
    dci.enabledExtensionCount = uint32_t(extensions.size()); dci.ppEnabledExtensionNames = extensions.data();
    VkDevice device;
    if (VkResult r = vkCreateDevice(gpu, &dci, nullptr, &device); r != VK_SUCCESS) { std::fprintf(stderr, "no device (%d)\n", r); return 1; }
    VkQueue gameQueue, presentQueue, acquireQueue, computeQueue = VK_NULL_HANDLE;
    uint32_t presentFamily = graphics;
    vkGetDeviceQueue(device, graphics, 0, &gameQueue);
    if (compute != UINT32_MAX) vkGetDeviceQueue(device, compute, 0, &computeQueue);
    if (presentOnCompute) {
        presentFamily = compute;
        vkGetDeviceQueue(device, compute, 1, &presentQueue);
        vkGetDeviceQueue(device, compute, computeQueues - 1, &acquireQueue);
    } else {
        vkGetDeviceQueue(device, graphics, graphicsQueues - 1, &presentQueue);
        acquireQueue = presentQueue;
    }
    std::printf("queues: game %u/0, async compute %s, present %u (%s), image acquire %s\n", graphics,
                compute != UINT32_MAX ? (std::to_string(compute) + "/0").c_str() : "none", presentFamily,
                presentOnCompute ? "compute queue 1" : "graphics", presentOnCompute ? "compute queue 2" : "= present");

    if (ffxvkLoad(directory) != 0) { std::fprintf(stderr, "ffxvkLoad: %s\n", ffxvkError()); return 1; }
    // AMD's own diagnostics for both effects
    for (uint64_t effect : {uint64_t(FFX_API_EFFECT_ID_FRAMEGENERATION), uint64_t(FFX_API_EFFECT_ID_FRAMEGENERATIONSWAPCHAIN_VK)}) {
        ffxConfigureDescGlobalDebug debugDesc{};
        debugDesc.header.type = FFX_API_CONFIGURE_DESC_TYPE_GLOBALDEBUG;
        debugDesc.effectId = effect;
        debugDesc.fpMessage = [](uint32_t type, const wchar_t* text) { std::fprintf(stderr, "[ffx %u] %ls\n", type, text); };
        debugDesc.debugLevel = FFX_API_CONFIGURE_GLOBALDEBUG_LEVEL_VERBOSE;
        ffxConfigure(nullptr, &debugDesc.header);
    }

    if (contextOnly) {
        VkDeviceContext dc{device, gpu, vkGetDeviceProcAddr};
        for (const bool wantFsr3 : {false, true}) {
            uint64_t count = 0;
            ffxQueryDescGetVersions v{};
            v.header.type = FFX_API_QUERY_DESC_TYPE_GET_VERSIONS;
            v.createDescType = FFX_API_CREATE_CONTEXT_DESC_TYPE_FRAMEGENERATION;
            v.device = &dc; v.outputCount = &count;
            ffxQuery(nullptr, &v.header);
            std::vector<uint64_t> vids(count);
            std::vector<const char*> vnames(count);
            v.versionIds = vids.data(); v.versionNames = vnames.data();
            ffxQuery(nullptr, &v.header);
            uint64_t id = count ? vids[0] : 0;
            for (uint64_t i = 0; i < count; ++i) if (wantFsr3 && vnames[i] && vnames[i][0] == '3') id = vids[i];
            ffxCreateContextDescFrameGenerationVersion fv{};
            fv.header.type = FFX_API_CREATE_CONTEXT_DESC_TYPE_FRAMEGENERATION_VERSION;
            fv.version = FFX_FRAMEGENERATION_VERSION;
            ffxOverrideVersion ov{};
            ov.header.type = FFX_API_DESC_TYPE_OVERRIDE_VERSION;
            ov.header.pNext = &fv.header;
            ov.versionId = id;
            ffxCreateBackendVKDesc be{};
            be.header.type = FFX_API_CREATE_CONTEXT_DESC_TYPE_BACKEND_VK;
            be.header.pNext = &ov.header;
            be.deviceContext = dc;
            ffxCreateContextDescFrameGeneration d{};
            d.header.type = FFX_API_CREATE_CONTEXT_DESC_TYPE_FRAMEGENERATION;
            d.header.pNext = &be.header;
            d.flags = FFX_FRAMEGENERATION_ENABLE_DEPTH_INVERTED;
            d.displaySize = {1280, 720};
            d.maxRenderSize = {1280, 720};
            d.backBufferFormat = ffxApiGetSurfaceFormatVK(VK_FORMAT_B8G8R8A8_UNORM);
            ffxContext c = nullptr;
            const ffxReturnCode_t r = ffxCreateContext(&c, &d.header, nullptr);
            ffxQueryGetProviderVersion pv{};
            pv.header.type = FFX_API_QUERY_DESC_TYPE_GET_PROVIDER_VERSION;
            if (r == FFX_API_RETURN_OK) ffxQuery(&c, &pv.header);
            std::printf("frame generation context %s: %s\n", pv.versionName ? pv.versionName : "?", r == FFX_API_RETURN_OK ? "created" : "FAILED");
            if (r != FFX_API_RETURN_OK) return 1;
            ffxDestroyContext(&c, nullptr);
        }
        vkDestroyDevice(device, nullptr);
        vkDestroyInstance(instance, nullptr);
        std::printf("PASS (context only)\n");
        return 0;
    }

    // ---- the program's swapchain, then AMD's frame generation swapchain in its place
    const VkExtent2D extent{1280, 720};
    VkSwapchainCreateInfoKHR sci{VK_STRUCTURE_TYPE_SWAPCHAIN_CREATE_INFO_KHR};
    sci.surface = surface;
    sci.minImageCount = std::getenv("FGSMOKE_IMAGES") ? uint32_t(std::atoi(std::getenv("FGSMOKE_IMAGES"))) : 3u;   // swapchain depth
    sci.imageFormat = VK_FORMAT_B8G8R8A8_UNORM;
    sci.imageColorSpace = VK_COLOR_SPACE_SRGB_NONLINEAR_KHR;
    sci.imageExtent = extent;
    sci.imageArrayLayers = 1;
    sci.imageUsage = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT;
    sci.imageSharingMode = VK_SHARING_MODE_EXCLUSIVE;
    sci.preTransform = VK_SURFACE_TRANSFORM_IDENTITY_BIT_KHR;
    sci.compositeAlpha = VK_COMPOSITE_ALPHA_OPAQUE_BIT_KHR;
    sci.presentMode = VK_PRESENT_MODE_FIFO_KHR;
    sci.clipped = VK_TRUE;
    VkSwapchainKHR swapchain;
    if (VkResult r = vkCreateSwapchainKHR(device, &sci, nullptr, &swapchain); r != VK_SUCCESS) { std::fprintf(stderr, "no swapchain (%d)\n", r); return 1; }

    ffxCreateContextDescFrameGenerationSwapChainVersionVK scVersionDesc{};
    scVersionDesc.header.type = FFX_API_CREATE_CONTEXT_DESC_TYPE_FRAMEGENERATIONSWAPCHAIN_VERSION_VK;
    scVersionDesc.version = FFX_FRAMEGENERATION_SWAPCHAIN_VK_VERSION;
    // FGSMOKE_COMPOSE=game|present: where UI composition runs (ffxCreateContextDescFrameGenerationSwapChainModeVK)
    ffxCreateContextDescFrameGenerationSwapChainModeVK scModeDesc{};
    scModeDesc.header.type = FFX_API_CREATE_CONTEXT_DESC_TYPE_FGSWAPCHAIN_MODE_VK;
    const char* compose = std::getenv("FGSMOKE_COMPOSE");
    if (compose) {
        scModeDesc.composeOnPresentQueue = std::strcmp(compose, "present") == 0;
        scModeDesc.header.pNext = scVersionDesc.header.pNext;
        scVersionDesc.header.pNext = &scModeDesc.header;
        std::printf("UI composition on the %s queue\n", scModeDesc.composeOnPresentQueue ? "present" : "game");
    }
    ffxCreateContextDescFrameGenerationSwapChainVK scDesc{};
    scDesc.header.type = FFX_API_CREATE_CONTEXT_DESC_TYPE_FGSWAPCHAIN_VK;
    scDesc.header.pNext = &scVersionDesc.header;
    scDesc.physicalDevice = gpu;
    scDesc.device = device;
    scDesc.swapchain = &swapchain;
    scDesc.createInfo = sci;
    // one lock per distinct VkQueue (roles sharing a queue share its lock)
    roleQueue[kGame] = gameQueue;
    roleQueue[kAsync] = computeQueue ? computeQueue : gameQueue;
    roleQueue[kPresent] = presentQueue;
    roleQueue[kAcquire] = acquireQueue;
    for (int r = 0; r < kRoles; ++r) {
        roleMutex[r] = &queueMutexes[r];
        for (int earlier = 0; earlier < r; ++earlier)
            if (roleQueue[earlier] == roleQueue[r]) { roleMutex[r] = roleMutex[earlier]; break; }
    }
    scDesc.gameQueue = {gameQueue, graphics, &submitFor<kGame>};
    scDesc.asyncComputeQueue = {roleQueue[kAsync], computeQueue ? compute : graphics, &submitFor<kAsync>};
    scDesc.presentQueue = {presentQueue, presentFamily, &submitFor<kPresent>};
    scDesc.imageAcquireQueue = {acquireQueue, presentFamily, &submitFor<kAcquire>};
    ffxContext swapchainContext = nullptr;
    if (ffxReturnCode_t r = ffxCreateContext(&swapchainContext, &scDesc.header, nullptr); r != FFX_API_RETURN_OK) {
        std::fprintf(stderr, "frame generation swapchain: %u\n", r); return 1;
    }
    ffxQueryGetProviderVersion scVersion{};
    scVersion.header.type = FFX_API_QUERY_DESC_TYPE_GET_PROVIDER_VERSION;
    ffxQuery(&swapchainContext, &scVersion.header);
    std::printf("frame generation swapchain: %s\n", scVersion.versionName ? scVersion.versionName : "?");

    ffxQueryDescSwapchainReplacementFunctionsVK fns{};
    fns.header.type = FFX_API_QUERY_DESC_TYPE_FGSWAPCHAIN_FUNCTIONS_VK;
    if (ffxQuery(&swapchainContext, &fns.header) != FFX_API_RETURN_OK || !fns.pOutAcquireNextImageKHR || !fns.pOutQueuePresentKHR ||
        !fns.pOutGetSwapchainImagesKHR || !fns.pOutGetLastPresentCountFFXAPI) {
        std::fprintf(stderr, "no replacement swapchain functions\n"); return 1;
    }
    uint32_t imageCount = 0;
    fns.pOutGetSwapchainImagesKHR(device, swapchain, &imageCount, nullptr);
    std::vector<VkImage> images(imageCount);
    fns.pOutGetSwapchainImagesKHR(device, swapchain, &imageCount, images.data());
    std::printf("swapchain images: %u\n", imageCount);

    // ---- the frame generation context (the SDK's first version unless --fsr3)
    VkDeviceContext dc{device, gpu, vkGetDeviceProcAddr};
    uint64_t versionCount = 0;
    ffxQueryDescGetVersions versions{};
    versions.header.type = FFX_API_QUERY_DESC_TYPE_GET_VERSIONS;
    versions.createDescType = FFX_API_CREATE_CONTEXT_DESC_TYPE_FRAMEGENERATION;
    versions.device = &dc;
    versions.outputCount = &versionCount;
    ffxQuery(nullptr, &versions.header);
    std::vector<uint64_t> ids(versionCount);
    std::vector<const char*> names(versionCount);
    versions.versionIds = ids.data(); versions.versionNames = names.data();
    ffxQuery(nullptr, &versions.header);
    uint64_t wanted = 0;
    for (uint64_t i = 0; i < versionCount; ++i)
        if (fsr3 && names[i] && names[i][0] == '3') wanted = ids[i];
    if (fsr3 && !wanted) { std::fprintf(stderr, "no FSR 3 frame generation offered\n"); return 1; }

    ffxCreateContextDescFrameGenerationVersion fgVersion{};
    fgVersion.header.type = FFX_API_CREATE_CONTEXT_DESC_TYPE_FRAMEGENERATION_VERSION;
    fgVersion.version = FFX_FRAMEGENERATION_VERSION;
    ffxOverrideVersion override{};
    override.header.type = FFX_API_DESC_TYPE_OVERRIDE_VERSION;
    override.header.pNext = &fgVersion.header;
    override.versionId = wanted;
    ffxCreateBackendVKDesc backend{};
    backend.header.type = FFX_API_CREATE_CONTEXT_DESC_TYPE_BACKEND_VK;
    backend.header.pNext = wanted ? &override.header : &fgVersion.header;
    backend.deviceContext = dc;
    ffxCreateContextDescFrameGeneration fgDesc{};
    fgDesc.header.type = FFX_API_CREATE_CONTEXT_DESC_TYPE_FRAMEGENERATION;
    fgDesc.header.pNext = &backend.header;
    fgDesc.flags = FFX_FRAMEGENERATION_ENABLE_DEPTH_INVERTED;
    fgDesc.displaySize = {extent.width, extent.height};
    fgDesc.maxRenderSize = {extent.width, extent.height};
    fgDesc.backBufferFormat = ffxApiGetSurfaceFormatVK(sci.imageFormat);
    if (ffxReturnCode_t r = ffxCreateContext(&frameGenerationContext, &fgDesc.header, nullptr); r != FFX_API_RETURN_OK) {
        std::fprintf(stderr, "frame generation context: %u\n", r); return 1;
    }
    ffxQueryGetProviderVersion fgProvider{};
    fgProvider.header.type = FFX_API_QUERY_DESC_TYPE_GET_PROVIDER_VERSION;
    ffxQuery(&frameGenerationContext, &fgProvider.header);
    std::printf("frame generation: %s\n", fgProvider.versionName ? fgProvider.versionName : "?");

    // ---- inputs: depth (inverted, all far) and zero motion vectors at display size
    Image depth, motion;
    if (!makeImage(device, gpu, VK_FORMAT_D32_SFLOAT, extent, VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT, depth) ||
        !makeImage(device, gpu, VK_FORMAT_R16G16_SFLOAT, extent, VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT, motion)) {
        std::fprintf(stderr, "no input images\n"); return 1;
    }
    const FfxApiResource depthResource = ffxApiGetResourceVK(reinterpret_cast<void*>(depth.image),
        ffxApiGetImageResourceDescriptionVK(depth.image, depth.info, 0), FFX_API_RESOURCE_STATE_PIXEL_COMPUTE_READ);
    const FfxApiResource motionResource = ffxApiGetResourceVK(reinterpret_cast<void*>(motion.image),
        ffxApiGetImageResourceDescriptionVK(motion.image, motion.info, 0), FFX_API_RESOURCE_STATE_PIXEL_COMPUTE_READ);

    VkCommandPoolCreateInfo pci{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO};
    pci.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
    pci.queueFamilyIndex = graphics;
    VkCommandPool pool;
    vkCreateCommandPool(device, &pci, nullptr, &pool);
    constexpr int kInFlight = 2;
    VkCommandBuffer cmds[kInFlight];
    VkCommandBufferAllocateInfo cai{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
    cai.commandPool = pool; cai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY; cai.commandBufferCount = kInFlight;
    vkAllocateCommandBuffers(device, &cai, cmds);
    VkSemaphore acquired[kInFlight], rendered[kInFlight];
    VkFence done[kInFlight];
    for (int i = 0; i < kInFlight; ++i) {
        VkSemaphoreCreateInfo si{VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO};
        vkCreateSemaphore(device, &si, nullptr, &acquired[i]);
        vkCreateSemaphore(device, &si, nullptr, &rendered[i]);
        VkFenceCreateInfo fi{VK_STRUCTURE_TYPE_FENCE_CREATE_INFO};
        fi.flags = VK_FENCE_CREATE_SIGNALED_BIT;
        vkCreateFence(device, &fi, nullptr, &done[i]);
    }

    // inputs cleared once, then left in shader-read layout
    {
        VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
        vkResetFences(device, 1, &done[0]);
        vkBeginCommandBuffer(cmds[0], &bi);
        barrier(cmds[0], depth.image, VK_IMAGE_ASPECT_DEPTH_BIT, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL);
        barrier(cmds[0], motion.image, VK_IMAGE_ASPECT_COLOR_BIT, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL);
        VkClearDepthStencilValue far{0.f, 0};
        VkImageSubresourceRange depthRange{VK_IMAGE_ASPECT_DEPTH_BIT, 0, 1, 0, 1}, colorRange{VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
        vkCmdClearDepthStencilImage(cmds[0], depth.image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, &far, 1, &depthRange);
        VkClearColorValue zero{};
        vkCmdClearColorImage(cmds[0], motion.image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, &zero, 1, &colorRange);
        barrier(cmds[0], depth.image, VK_IMAGE_ASPECT_DEPTH_BIT, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
        barrier(cmds[0], motion.image, VK_IMAGE_ASPECT_COLOR_BIT, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
        vkEndCommandBuffer(cmds[0]);
        VkSubmitInfo submit{VK_STRUCTURE_TYPE_SUBMIT_INFO};
        submit.commandBufferCount = 1; submit.pCommandBuffers = &cmds[0];
        lockedSubmit(kGame, 1, &submit, done[0]);
    }

    // FFXVK_TRACE_RING: a watchdog dumps the trace (and the timeline semaphores' values) if no frame completes for 5 s
    std::atomic<bool> finished{false};
    std::thread watchdog;
    if (ffxvkTraceEnabled()) {
        auto counterValue = reinterpret_cast<PFN_vkGetSemaphoreCounterValue>(vkGetDeviceProcAddr(device, "vkGetSemaphoreCounterValue"));
        watchdog = std::thread([&, counterValue] {
            int last = -1;
            auto since = std::chrono::steady_clock::now();
            while (!finished) {
                std::this_thread::sleep_for(std::chrono::milliseconds(200));
                const int now = progress.load();
                if (now != last) { last = now; since = std::chrono::steady_clock::now(); continue; }
                if (std::chrono::steady_clock::now() - since > std::chrono::seconds(5)) {
                    std::fprintf(stderr, "WATCHDOG: no frame completed for 5 s (completed %d)\n", now);
                    ffxvkTraceDump(device, counterValue, 0);
                    std::fflush(stderr);
                    std::_Exit(3);
                }
            }
        });
    }
    // Health line every 2 s from the bridge's always-on counters. Frame generation healthy = ~2.00 real presents per
    // game frame; ~1 means interpolated frames are being dropped (the named-event bug looked exactly like that).
    std::atomic<bool> healthDone{false};
    std::thread health([&] {
        FfxvkStats last{};
        int lastFrames = 0;
        auto next = std::chrono::steady_clock::now();
        while (!healthDone) {
            next += std::chrono::seconds(2);
            while (!healthDone && std::chrono::steady_clock::now() < next) std::this_thread::sleep_for(std::chrono::milliseconds(50));
            if (healthDone) break;
            FfxvkStats now{};
            ffxvkGetStats(&now);
            ffxvkResetWaitMax();
            const int framesNow = progress.load();
            const int dFrames = framesNow - lastFrames;
            const double ratio = dFrames > 0 ? double(now.realPresents - last.realPresents) / dFrames : 0.0;
            std::fprintf(stderr, "health: frames +%d, real presents +%llu (%.2f per frame%s), present errors %llu, "
                "longest cpu wait %.1f ms, wait timeouts %llu, refusals %llu\n", dFrames,
                (unsigned long long)(now.realPresents - last.realPresents), ratio,
                dFrames == 0 ? " - STALLED: no frame completed" : (ratio < 1.8 || ratio > 2.2) ? " - UNHEALTHY" : "",
                (unsigned long long)now.realPresentErrors, now.cpuWaitMaxNs / 1e6,
                (unsigned long long)now.cpuWaitTimeouts, (unsigned long long)now.refusals);
            last = now;
            lastFrames = framesNow;
        }
    });

    // ---- frames: configure, prepare (recorded in the frame's command buffer), present - AMD's required order
    const auto start = std::chrono::steady_clock::now();
    unsigned failures = 0;
    for (int frame = 0; frame < frames && !failures; ++frame) {
        const int slot = frame % kInFlight;
        // FGSMOKE_FRAME_MS: pace real frames like a game (default: as fast as possible)
        static const int frameMs = std::getenv("FGSMOKE_FRAME_MS") ? std::atoi(std::getenv("FGSMOKE_FRAME_MS")) : 0;
        if (frameMs > 0) std::this_thread::sleep_for(std::chrono::milliseconds(frameMs));
        const bool trace = std::getenv("FGSMOKE_TRACE") != nullptr;
        auto step = [&](const char* what) {
            if (trace) std::fprintf(stderr, "frame %d: %s\n", frame, what);
            if (ffxvkTraceEnabled()) { char note[64]; std::snprintf(note, sizeof note, "main frame %d: %s", frame, what); ffxvkTraceNote(note); }
        };
        step("wait fence");
        vkWaitForFences(device, 1, &done[slot], VK_TRUE, UINT64_MAX);
        vkResetFences(device, 1, &done[slot]);
        step("acquire");
        uint32_t index = 0;
        if (VkResult r = fns.pOutAcquireNextImageKHR(device, swapchain, UINT64_MAX, acquired[slot], VK_NULL_HANDLE, &index);
            r != VK_SUCCESS && r != VK_SUBOPTIMAL_KHR) { std::fprintf(stderr, "acquire: %d\n", r); ++failures; break; }

        step("configure");
        ffxConfigureDescFrameGeneration config{};
        config.header.type = FFX_API_CONFIGURE_DESC_TYPE_FRAMEGENERATION;
        config.swapChain = reinterpret_cast<void*>(swapchain);
        config.frameGenerationCallback = &generate;
        config.frameGenerationCallbackUserContext = &frameGenerationContext;
        config.frameGenerationEnabled = true;
        config.allowAsyncWorkloads = computeQueue != VK_NULL_HANDLE && !std::getenv("FGSMOKE_NO_ASYNC");
        config.generationRect = {0, 0, int32_t(extent.width), int32_t(extent.height)};
        config.frameID = uint64_t(frame) + 1;
        if (ffxReturnCode_t r = ffxConfigure(&frameGenerationContext, &config.header); r != FFX_API_RETURN_OK) {
            std::fprintf(stderr, "configure (frame %d): %u\n", frame, r); ++failures; break;
        }

        step("record + prepare");
        VkCommandBuffer cmd = cmds[slot];
        VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
        vkBeginCommandBuffer(cmd, &bi);
        // a frame that changes: a colour sweep
        barrier(cmd, images[index], VK_IMAGE_ASPECT_COLOR_BIT, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL);
        const float t = float(frame) / float(frames);
        VkClearColorValue colour{{t, 1.f - t, 0.5f, 1.f}};
        VkImageSubresourceRange range{VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
        vkCmdClearColorImage(cmd, images[index], VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, &colour, 1, &range);
        barrier(cmd, images[index], VK_IMAGE_ASPECT_COLOR_BIT, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_IMAGE_LAYOUT_PRESENT_SRC_KHR);

        ffxDispatchDescFrameGenerationPrepareV2 prepare{};
        prepare.header.type = FFX_API_DISPATCH_DESC_TYPE_FRAMEGENERATION_PREPARE_V2;
        prepare.frameID = config.frameID;
        prepare.commandList = cmd;
        prepare.renderSize = {extent.width, extent.height};
        prepare.motionVectorScale = {1.f, 1.f};
        prepare.frameTimeDelta = 16.6f;
        prepare.reset = frame == 0;
        prepare.cameraNear = 10.f;
        prepare.cameraFar = 100000.f;
        prepare.cameraFovAngleVertical = 1.0f;
        prepare.viewSpaceToMetersFactor = 0.01f;
        prepare.depth = depthResource;
        prepare.motionVectors = motionResource;
        prepare.cameraUp[2] = 1.f; prepare.cameraRight[1] = 1.f; prepare.cameraForward[0] = 1.f;
        if (ffxReturnCode_t r = ffxDispatch(&frameGenerationContext, &prepare.header); r != FFX_API_RETURN_OK) {
            std::fprintf(stderr, "prepare (frame %d): %u\n", frame, r); ++failures; vkEndCommandBuffer(cmd); break;
        }
        vkEndCommandBuffer(cmd);

        step("submit");
        const VkPipelineStageFlags wait = VK_PIPELINE_STAGE_ALL_COMMANDS_BIT;
        VkSubmitInfo submit{VK_STRUCTURE_TYPE_SUBMIT_INFO};
        submit.waitSemaphoreCount = 1; submit.pWaitSemaphores = &acquired[slot]; submit.pWaitDstStageMask = &wait;
        submit.commandBufferCount = 1; submit.pCommandBuffers = &cmd;
        submit.signalSemaphoreCount = 1; submit.pSignalSemaphores = &rendered[slot];
        lockedSubmit(kGame, 1, &submit, done[slot]);

        step("present");
        VkPresentInfoKHR present{VK_STRUCTURE_TYPE_PRESENT_INFO_KHR};
        present.waitSemaphoreCount = 1; present.pWaitSemaphores = &rendered[slot];
        present.swapchainCount = 1; present.pSwapchains = &swapchain; present.pImageIndices = &index;
        if (VkResult r = fns.pOutQueuePresentKHR(gameQueue, &present); r != VK_SUCCESS && r != VK_SUBOPTIMAL_KHR) {
            std::fprintf(stderr, "present (frame %d): %d\n", frame, r); ++failures; break;
        }
        ++progress;
    }
    // Shutdown order: frame generation off first (the swapchain would otherwise keep waiting for a next real frame to
    // pace its generated one against), then wait for the presents still queued, then destroy.
    {
        ffxConfigureDescFrameGeneration off{};
        off.header.type = FFX_API_CONFIGURE_DESC_TYPE_FRAMEGENERATION;
        off.swapChain = reinterpret_cast<void*>(swapchain);
        off.frameGenerationEnabled = false;
        off.frameID = uint64_t(frames) + 1;
        ffxConfigure(&frameGenerationContext, &off.header);
    }
    if (ffxvkTraceEnabled()) ffxvkTraceNote("main: shutdown (frame generation off, waiting for presents)");
    ffxDispatchDescFrameGenerationSwapChainWaitForPresentsVK waitPresents{};
    waitPresents.header.type = FFX_API_DISPATCH_DESC_TYPE_FGSWAPCHAIN_WAIT_FOR_PRESENTS_VK;
    ffxDispatch(&swapchainContext, &waitPresents.header);
    vkDeviceWaitIdle(device);
    finished = true;
    healthDone = true;
    if (watchdog.joinable()) watchdog.join();
    health.join();
    const double seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
    const uint64_t presents = fns.pOutGetLastPresentCountFFXAPI(swapchain);
    std::printf("real frames %d, presents %llu, generation callbacks %u, %.2f s, validation errors %u\n", frames,
                (unsigned long long)presents, generationCallbacks.load(), seconds, validationErrors.load());
    FfxvkStats stats{};
    ffxvkGetStats(&stats);
    const double perFrame = frames > 0 ? double(presents) / frames : 0.0;
    std::printf("bridge: real presents %llu (%.3f per frame), present errors %llu, cpu waits %llu (timeouts %llu), refusals %llu\n",
                (unsigned long long)stats.realPresents, perFrame, (unsigned long long)stats.realPresentErrors,
                (unsigned long long)stats.cpuWaits, (unsigned long long)stats.cpuWaitTimeouts, (unsigned long long)stats.refusals);

    // ---- teardown: frame generation context, then the swapchain context, then its swapchain
    ffxDestroyContext(&frameGenerationContext, nullptr);
    ffxDestroyContext(&swapchainContext, nullptr);
    if (fns.pOutDestroySwapchainFFXAPI) fns.pOutDestroySwapchainFFXAPI(device, swapchain, nullptr, nullptr);
    for (int i = 0; i < kInFlight; ++i) {
        vkDestroySemaphore(device, acquired[i], nullptr);
        vkDestroySemaphore(device, rendered[i], nullptr);
        vkDestroyFence(device, done[i], nullptr);
    }
    vkDestroyCommandPool(device, pool, nullptr);
    for (Image* image : {&depth, &motion}) { vkDestroyImage(device, image->image, nullptr); vkFreeMemory(device, image->memory, nullptr); }
    vkDestroyDevice(device, nullptr);
    reinterpret_cast<PFN_vkDestroySurfaceKHR>(vkGetInstanceProcAddr(instance, "vkDestroySurfaceKHR"))(instance, surface, nullptr);
    vkDestroyInstance(instance, nullptr);

    // Pass: no failures, generation ran, and frame generation really doubled the frames: at least 1.9 presents per
    // rendered frame (a little slack for start-up), with no failed presents. "More presents than frames" alone passed
    // runs that silently dropped half the interpolated frames.
    const bool doubled = presents + 4 >= uint64_t(1.9 * frames);
    if (!doubled) std::printf("FAIL reason: %.3f presents per frame (frame generation should give ~2)\n", perFrame);
    if (stats.realPresentErrors) std::printf("FAIL reason: %llu failed presents\n", (unsigned long long)stats.realPresentErrors);
    const bool passed = !failures && generationCallbacks > 0 && doubled && !stats.realPresentErrors && !validationErrors;
    std::printf("%s\n", passed ? "PASS" : "FAIL");
    return passed ? 0 : 1;
}
