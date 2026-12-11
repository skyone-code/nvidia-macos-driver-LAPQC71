# glslc shim

glslangValidator 16.6.0 前置 shim，供 llama.cpp vulkan-shaders-gen 在无官方 glslc 的环境使用。

- 规范安装位：`~/bin-glslc-shim/glslc`（构建时把该目录放到 PATH 最前）
- 覆盖调用形：`glslc [-O] -fshader-stage=compute --target-env=vulkanX.Y [-DVAR=VAL...] IN -o OUT [-MD -MF FILE]`，以及 CMake 扩展探测的 `-o -` 形
- 实现要点：-D 定义须在 -* 通配分支之前解析；#include 文件需 awk 注入 GL_GOOGLE_include_directive；并行编译用 $$-$RANDOM 命名临时文件；glslang 成功时也往 stderr 打文件名，须 `--quiet` 抑制
- 调试钩子：NVK_GLSLC_DEBUG=1
