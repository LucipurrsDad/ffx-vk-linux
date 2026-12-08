#pragma once

#include <vulkan/vulkan.h>
#include <vector>

struct Fsr4VulkanFeatures {
    VkPhysicalDeviceCooperativeMatrixFeaturesKHR matrix{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COOPERATIVE_MATRIX_FEATURES_KHR};
    VkPhysicalDeviceCooperativeMatrixMaintenance1FeaturesEXT conversions{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COOPERATIVE_MATRIX_MAINTENANCE_1_FEATURES_EXT};
    VkPhysicalDeviceShaderFloat8FeaturesEXT float8{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_FLOAT8_FEATURES_EXT};

    template <typename SupportsExtension>
    void append(VkPhysicalDeviceVulkan13Features& core, std::vector<const char*>& extensions,
                SupportsExtension supports) {
        if (!supports(VK_KHR_COOPERATIVE_MATRIX_EXTENSION_NAME)) return;
        extensions.push_back(VK_KHR_COOPERATIVE_MATRIX_EXTENSION_NAME);
        matrix.pNext = core.pNext;
        core.pNext = &matrix;
        if (supports(VK_EXT_COOPERATIVE_MATRIX_MAINTENANCE_1_EXTENSION_NAME)) {
            extensions.push_back(VK_EXT_COOPERATIVE_MATRIX_MAINTENANCE_1_EXTENSION_NAME);
            conversions.pNext = core.pNext;
            core.pNext = &conversions;
        }
        if (supports(VK_EXT_SHADER_FLOAT8_EXTENSION_NAME)) {
            extensions.push_back(VK_EXT_SHADER_FLOAT8_EXTENSION_NAME);
            float8.pNext = core.pNext;
            core.pNext = &float8;
        }
    }
};
