#!/bin/bash
# Runtime probe for the generic Vulkan-for-apps route: Khronos loader -> NVK ICD -> VK_EXT_metal_surface.
# Needs a macOS GUI session and the driver's NVK library installed. Override paths with VK_LOADER / NVK_LIB.
set -euo pipefail
HERE=$(cd "$(dirname "$0")/.." && pwd)
LOADER=${VK_LOADER:-/Library/NullMoth/vulkan/libvulkan.1.dylib}
NVK_LIB=${NVK_LIB:-/Library/GPUBundles/nvmtl/libvulkan_nouveau.dylib}
HEADERS=${VK_HEADERS:-/Users/skyone/.local/vulkan-hpp/Vulkan-Headers/include}
T=$(mktemp -d); trap 'rm -rf "$T"' EXIT
[ -f "$LOADER" ] || { echo "STOP: loader not found at $LOADER"; exit 2; }
[ -f "$NVK_LIB" ] || { echo "STOP: NVK library not found at $NVK_LIB"; exit 2; }
[ -f "$HEADERS/vulkan/vulkan.h" ] || { echo "STOP: Vulkan headers not found at $HEADERS"; exit 2; }
cat > "$T/nvk_icd.json" <<JSON
{
  "file_format_version": "1.0.0",
  "ICD": {
    "library_path": "$NVK_LIB",
    "api_version": "1.4.0"
  }
}
JSON
xcrun clang -arch x86_64 -mmacosx-version-min=15.0 -fobjc-arc -O2 -Wall -Wextra -Wno-unused-parameter \
  -I "$HEADERS" "$HERE/tools/vk_metal_wsi_probe.m" "$LOADER" \
  -Wl,-rpath,"$(dirname "$LOADER")" -framework Cocoa -framework QuartzCore -framework Metal \
  -o "$T/vk_metal_wsi_probe"
VK_DRIVER_FILES="$T/nvk_icd.json" VK_LOADER_DEBUG=error "$T/vk_metal_wsi_probe"
