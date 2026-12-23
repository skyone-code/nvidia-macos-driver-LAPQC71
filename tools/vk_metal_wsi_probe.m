// Host probe for the generic Vulkan-for-apps route: Khronos loader -> NVK ICD -> VK_EXT_metal_surface.
// Requires a GUI session. Builds against the Vulkan headers and links the loader passed on the command line.
// Build it linked against the Khronos loader (see tools/test_vulkan_wsi.sh) and set VK_DRIVER_FILES (or
// VK_ICD_FILENAMES) to a manifest pointing at the driver's libvulkan_nouveau.dylib.

#define VK_USE_PLATFORM_METAL_EXT
#include <vulkan/vulkan.h>

#import <Cocoa/Cocoa.h>
#import <QuartzCore/QuartzCore.h>
#import <Metal/Metal.h>

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static int failures = 0;

static void check(VkResult r, const char *what)
{
    if (r != VK_SUCCESS) {
        fprintf(stderr, "FAIL %s: VkResult %d\n", what, (int)r);
        failures++;
    } else {
        fprintf(stderr, "ok   %s\n", what);
    }
}

static void check_cond(int cond, const char *what)
{
    if (!cond) {
        fprintf(stderr, "FAIL %s\n", what);
        failures++;
    } else {
        fprintf(stderr, "ok   %s\n", what);
    }
}

int main(void)
{
    @autoreleasepool {
        [NSApplication sharedApplication];
        [NSApp setActivationPolicy:NSApplicationActivationPolicyAccessory];

        NSWindow *window = [[NSWindow alloc] initWithContentRect:NSMakeRect(80, 80, 640, 360)
                                                       styleMask:NSWindowStyleMaskTitled | NSWindowStyleMaskClosable
                                                         backing:NSBackingStoreBuffered
                                                           defer:NO];
        window.title = @"NVK Metal WSI probe";
        NSView *view = window.contentView;
        view.wantsLayer = YES;
        CAMetalLayer *layer = [CAMetalLayer layer];
        layer.frame = view.bounds;
        layer.contentsScale = 1.0;
        id<MTLDevice> metal = MTLCreateSystemDefaultDevice();
        if (metal)
            layer.device = metal;
        view.layer = layer;
        [window makeKeyAndOrderFront:nil];
        [NSApp finishLaunching];

        // Give the window server a moment to attach the layer.
        [[NSRunLoop currentRunLoop] runUntilDate:[NSDate dateWithTimeIntervalSinceNow:0.1]];

        VkApplicationInfo app = {
            .sType = VK_STRUCTURE_TYPE_APPLICATION_INFO,
            .pApplicationName = "vk_metal_wsi_probe",
            .applicationVersion = 1,
            .pEngineName = "probe",
            .engineVersion = 1,
            .apiVersion = VK_API_VERSION_1_3,
        };
        const char *exts[] = {
            VK_KHR_SURFACE_EXTENSION_NAME,
            VK_EXT_METAL_SURFACE_EXTENSION_NAME,
        };
        VkInstanceCreateInfo ici = {
            .sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO,
            .pApplicationInfo = &app,
            .enabledExtensionCount = (uint32_t)(sizeof(exts) / sizeof(exts[0])),
            .ppEnabledExtensionNames = exts,
        };
        VkInstance instance = VK_NULL_HANDLE;
        check(vkCreateInstance(&ici, NULL, &instance), "vkCreateInstance(surface+metal_surface)");
        if (!instance)
            return 1;

        uint32_t count = 0;
        check(vkEnumeratePhysicalDevices(instance, &count, NULL), "vkEnumeratePhysicalDevices(count)");
        VkPhysicalDevice *pdevs = calloc(count ? count : 1, sizeof(*pdevs));
        check(vkEnumeratePhysicalDevices(instance, &count, pdevs), "vkEnumeratePhysicalDevices(list)");
        check_cond(count > 0, "at least one physical device");
        if (count == 0)
            return 1;
        VkPhysicalDevice pdev = pdevs[0];
        VkPhysicalDeviceProperties props;
        vkGetPhysicalDeviceProperties(pdev, &props);
        fprintf(stderr, "device: %s (api %u.%u.%u)\n", props.deviceName,
                VK_VERSION_MAJOR(props.apiVersion), VK_VERSION_MINOR(props.apiVersion),
                VK_VERSION_PATCH(props.apiVersion));

        VkMetalSurfaceCreateInfoEXT sci = {
            .sType = VK_STRUCTURE_TYPE_METAL_SURFACE_CREATE_INFO_EXT,
            .pLayer = layer,
        };
        VkSurfaceKHR surface = VK_NULL_HANDLE;
        check(vkCreateMetalSurfaceEXT(instance, &sci, NULL, &surface), "vkCreateMetalSurfaceEXT");
        if (!surface)
            return 1;

        uint32_t qcount = 0;
        vkGetPhysicalDeviceQueueFamilyProperties(pdev, &qcount, NULL);
        VkQueueFamilyProperties *qp = calloc(qcount, sizeof(*qp));
        vkGetPhysicalDeviceQueueFamilyProperties(pdev, &qcount, qp);
        uint32_t qfamily = UINT32_MAX;
        for (uint32_t i = 0; i < qcount; i++) {
            VkBool32 present = VK_FALSE;
            vkGetPhysicalDeviceSurfaceSupportKHR(pdev, i, surface, &present);
            if ((qp[i].queueFlags & VK_QUEUE_GRAPHICS_BIT) && present) {
                qfamily = i;
                break;
            }
        }
        check_cond(qfamily != UINT32_MAX, "graphics+present queue family");
        if (qfamily == UINT32_MAX)
            return 1;

        float prio = 1.0f;
        VkDeviceQueueCreateInfo qci = {
            .sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO,
            .queueFamilyIndex = qfamily,
            .queueCount = 1,
            .pQueuePriorities = &prio,
        };
        const char *dexts[] = { VK_KHR_SWAPCHAIN_EXTENSION_NAME };
        VkDeviceCreateInfo dci = {
            .sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO,
            .queueCreateInfoCount = 1,
            .pQueueCreateInfos = &qci,
            .enabledExtensionCount = 1,
            .ppEnabledExtensionNames = dexts,
        };
        VkDevice dev = VK_NULL_HANDLE;
        check(vkCreateDevice(pdev, &dci, NULL, &dev), "vkCreateDevice(swapchain)");
        if (!dev)
            return 1;
        VkQueue queue = VK_NULL_HANDLE;
        vkGetDeviceQueue(dev, qfamily, 0, &queue);

        VkSurfaceCapabilitiesKHR caps;
        check(vkGetPhysicalDeviceSurfaceCapabilitiesKHR(pdev, surface, &caps), "surface capabilities");
        uint32_t fcount = 0, mcount = 0;
        vkGetPhysicalDeviceSurfaceFormatsKHR(pdev, surface, &fcount, NULL);
        vkGetPhysicalDeviceSurfacePresentModesKHR(pdev, surface, &mcount, NULL);
        VkSurfaceFormatKHR *formats = calloc(fcount ? fcount : 1, sizeof(*formats));
        VkPresentModeKHR *modes = calloc(mcount ? mcount : 1, sizeof(*modes));
        vkGetPhysicalDeviceSurfaceFormatsKHR(pdev, surface, &fcount, formats);
        vkGetPhysicalDeviceSurfacePresentModesKHR(pdev, surface, &mcount, modes);
        check_cond(fcount > 0 && mcount > 0, "surface formats and present modes");
        if (fcount == 0 || mcount == 0)
            return 1;
        VkSurfaceFormatKHR fmt = formats[0];
        for (uint32_t i = 0; i < fcount; i++) {
            if (formats[i].format == VK_FORMAT_B8G8R8A8_UNORM) {
                fmt = formats[i];
                break;
            }
        }
        VkExtent2D extent = caps.currentExtent;
        if (extent.width == UINT32_MAX) {
            extent.width = 640;
            extent.height = 360;
        }
        fprintf(stderr, "surface: %ux%u format=%d presentModes=%u\n", extent.width, extent.height,
                (int)fmt.format, mcount);

        VkSwapchainCreateInfoKHR swci = {
            .sType = VK_STRUCTURE_TYPE_SWAPCHAIN_CREATE_INFO_KHR,
            .surface = surface,
            .minImageCount = caps.minImageCount + (caps.minImageCount < caps.maxImageCount ? 1 : 0),
            .imageFormat = fmt.format,
            .imageColorSpace = fmt.colorSpace,
            .imageExtent = extent,
            .imageArrayLayers = 1,
            .imageUsage = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT,
            .imageSharingMode = VK_SHARING_MODE_EXCLUSIVE,
            .preTransform = caps.currentTransform,
            .compositeAlpha = VK_COMPOSITE_ALPHA_OPAQUE_BIT_KHR,
            .presentMode = VK_PRESENT_MODE_FIFO_KHR,
            .clipped = VK_TRUE,
        };
        VkSwapchainKHR swap = VK_NULL_HANDLE;
        check(vkCreateSwapchainKHR(dev, &swci, NULL, &swap), "vkCreateSwapchainKHR");
        if (!swap)
            return 1;

        uint32_t icount = 0;
        vkGetSwapchainImagesKHR(dev, swap, &icount, NULL);
        VkImage *images = calloc(icount, sizeof(*images));
        vkGetSwapchainImagesKHR(dev, swap, &icount, images);
        check_cond(icount > 0, "swapchain has images");

        VkAttachmentDescription att = {
            .format = fmt.format,
            .samples = VK_SAMPLE_COUNT_1_BIT,
            .loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR,
            .storeOp = VK_ATTACHMENT_STORE_OP_STORE,
            .stencilLoadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE,
            .stencilStoreOp = VK_ATTACHMENT_STORE_OP_DONT_CARE,
            .initialLayout = VK_IMAGE_LAYOUT_UNDEFINED,
            .finalLayout = VK_IMAGE_LAYOUT_PRESENT_SRC_KHR,
        };
        VkAttachmentReference ref = { .attachment = 0, .layout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL };
        VkSubpassDescription sub = {
            .pipelineBindPoint = VK_PIPELINE_BIND_POINT_GRAPHICS,
            .colorAttachmentCount = 1,
            .pColorAttachments = &ref,
        };
        VkRenderPassCreateInfo rpci = {
            .sType = VK_STRUCTURE_TYPE_RENDER_PASS_CREATE_INFO,
            .attachmentCount = 1,
            .pAttachments = &att,
            .subpassCount = 1,
            .pSubpasses = &sub,
        };
        VkRenderPass rp = VK_NULL_HANDLE;
        check(vkCreateRenderPass(dev, &rpci, NULL, &rp), "vkCreateRenderPass(clear)");
        if (!rp)
            return 1;

        VkImageView *views = calloc(icount, sizeof(*views));
        VkFramebuffer *fbs = calloc(icount, sizeof(*fbs));
        for (uint32_t i = 0; i < icount; i++) {
            VkImageViewCreateInfo ivci = {
                .sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO,
                .image = images[i],
                .viewType = VK_IMAGE_VIEW_TYPE_2D,
                .format = fmt.format,
                .subresourceRange = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1 },
            };
            check(vkCreateImageView(dev, &ivci, NULL, &views[i]), "vkCreateImageView");
            VkFramebufferCreateInfo fbci = {
                .sType = VK_STRUCTURE_TYPE_FRAMEBUFFER_CREATE_INFO,
                .renderPass = rp,
                .attachmentCount = 1,
                .pAttachments = &views[i],
                .width = extent.width,
                .height = extent.height,
                .layers = 1,
            };
            check(vkCreateFramebuffer(dev, &fbci, NULL, &fbs[i]), "vkCreateFramebuffer");
        }

        VkCommandPoolCreateInfo cpci = {
            .sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO,
            .flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT,
            .queueFamilyIndex = qfamily,
        };
        VkCommandPool pool = VK_NULL_HANDLE;
        check(vkCreateCommandPool(dev, &cpci, NULL, &pool), "vkCreateCommandPool");
        VkCommandBufferAllocateInfo cbai = {
            .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
            .commandPool = pool,
            .level = VK_COMMAND_BUFFER_LEVEL_PRIMARY,
            .commandBufferCount = 1,
        };
        VkCommandBuffer cmd = VK_NULL_HANDLE;
        check(vkAllocateCommandBuffers(dev, &cbai, &cmd), "vkAllocateCommandBuffers");

        VkSemaphoreCreateInfo smci = { .sType = VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO };
        VkSemaphore imgAvail = VK_NULL_HANDLE, renderDone = VK_NULL_HANDLE;
        check(vkCreateSemaphore(dev, &smci, NULL, &imgAvail), "vkCreateSemaphore(acquire)");
        check(vkCreateSemaphore(dev, &smci, NULL, &renderDone), "vkCreateSemaphore(render)");
        VkFenceCreateInfo fci = { .sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO };
        VkFence fence = VK_NULL_HANDLE;
        check(vkCreateFence(dev, &fci, NULL, &fence), "vkCreateFence");

        for (int frame = 0; frame < 5 && failures == 0; frame++) {
            uint32_t index = 0;
            VkResult ar = vkAcquireNextImageKHR(dev, swap, UINT64_MAX, imgAvail, VK_NULL_HANDLE, &index);
            check(ar, "vkAcquireNextImageKHR");
            if (ar != VK_SUCCESS)
                break;

            vkResetCommandBuffer(cmd, 0);
            VkCommandBufferBeginInfo bi = { .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO, .flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT };
            check(vkBeginCommandBuffer(cmd, &bi), "vkBeginCommandBuffer");
            VkClearValue clear = { .color = { .float32 = { 0.15f, 0.45f, 0.75f, 1.0f } } };
            VkRenderPassBeginInfo rbi = {
                .sType = VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO,
                .renderPass = rp,
                .framebuffer = fbs[index],
                .renderArea = { .offset = {0, 0}, .extent = extent },
                .clearValueCount = 1,
                .pClearValues = &clear,
            };
            vkCmdBeginRenderPass(cmd, &rbi, VK_SUBPASS_CONTENTS_INLINE);
            vkCmdEndRenderPass(cmd);
            check(vkEndCommandBuffer(cmd), "vkEndCommandBuffer");

            VkPipelineStageFlags waitStage = VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT;
            VkSubmitInfo si = {
                .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO,
                .waitSemaphoreCount = 1,
                .pWaitSemaphores = &imgAvail,
                .pWaitDstStageMask = &waitStage,
                .commandBufferCount = 1,
                .pCommandBuffers = &cmd,
                .signalSemaphoreCount = 1,
                .pSignalSemaphores = &renderDone,
            };
            check(vkResetFences(dev, 1, &fence), "vkResetFences");
            check(vkQueueSubmit(queue, 1, &si, fence), "vkQueueSubmit(clear)");
            VkPresentInfoKHR pi = {
                .sType = VK_STRUCTURE_TYPE_PRESENT_INFO_KHR,
                .waitSemaphoreCount = 1,
                .pWaitSemaphores = &renderDone,
                .swapchainCount = 1,
                .pSwapchains = &swap,
                .pImageIndices = &index,
            };
            check(vkQueuePresentKHR(queue, &pi), "vkQueuePresentKHR");
            check(vkWaitForFences(dev, 1, &fence, VK_TRUE, 2 * 1000 * 1000 * 1000ULL), "vkWaitForFences(2s)");
            [[NSRunLoop currentRunLoop] runUntilDate:[NSDate dateWithTimeIntervalSinceNow:0.02]];
        }

        vkDeviceWaitIdle(dev);
        fprintf(stderr, failures ? "RESULT FAIL\n" : "RESULT PASS\n");
        [window orderOut:nil];
        return failures ? 1 : 0;
    }
}