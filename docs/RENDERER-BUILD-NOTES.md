# 渲染器（libvulkan_nouveau）构建笔记

本地记录，不入仓库。`build/build_nvk.sh` 的参数与两个隐式前提，都是踩过才知道的。

## 调用形式

```
source /Users/skyone/nvk-toolchain/nvk-env.sh    # 注意：走 ASCII 软链，见下
bash build/build_nvk.sh <mesa 源树> <ogkm 树> <输出目录> <线号>
# 例：build_nvk.sh .../nvk-toolchain/mesa-git .../upstream/ogkm-610.57.04/open-gpu-kernel-modules-610.57.04 /Users/skyone/nvk-work/winfix 3.1
```

线号（3.1）决定打哪一套 nvk-fixes 补丁链，和驱动版本线对应。

## 前提一：ogkm 头文件要用 **610.57.04**，不是内核那套 620.73.04

- `src/nouveau/vulkan/nvkmd/nvrm/`（渲染器里的用户态 ioctl 层）包含 `class/cla197.h`，该头只在 610 树里
- 用 620.73.04 编会连着报 `cla197.h not found` + `NV_FLAG_CONTROL undeclared` 等 7 个错
- 内核 kext（NVRM/NVRMFB…）那侧才用 620.73.04；两侧底座不是同一个，别混
- 已装发行版的渲染器就是 610 头编出来的（341 构建树里 `ogkm/src/common/sdk/nvidia/inc/class/cla197.h` 在）

## 前提二：工具链路径必须走 ASCII

`nvk-toolchain` 实际放在 `…/01-NV工作区/` 下（含中文）。venv 里的 `pkg-config` 输出该路径时编码非法，
meson 的 `dependency()` 直接崩：

```
Dependency lookup for LLVMSPIRVLib with method 'pkg-config' failed:
'utf-8' codec can't decode byte 0xe5 in position 45
```

再做 clc 检查时会伪装成另一个错（`SPIRV-Tools doesn't contain PR 5534`），因为 `.pc` 里的 prefix 指向旧路径。

处置（已做，持久）：`~/nvk-toolchain` → 实际目录的软链，`.pc` 里的 prefix 回写为
`/Users/skyone/nvk-toolchain/...`。之后 `source /Users/skyone/nvk-toolchain/nvk-env.sh`，
`TC` 即为 ASCII 路径。输出目录也放 ASCII（如 `/Users/skyone/nvk-work/...`）。

## 前提三：clc 那步要能配起来

`mesa_clc` / `vtn_bindgen2` 必须由**同一棵 mesa 树**编出，跨版本复用会得到能跑但反序列化成垃圾的 NIR。
脚本靠 `$OUT/host/bin` 里有没有这两个工具决定是否重配 clc，所以别手工塞别的版本进去。

## 产物位置与验证

- 产物：`<输出目录>/mesa/build/src/nouveau/vulkan/libvulkan_nouveau.dylib`
- 不动发行包验证：`CUDA_VK_ICD_LIBRARY=<新 dylib> <测试程序>`
- 发版前要过的门槛：警告数不超 `nvk/WARNINGS`、`licenses/nvk-rust-crates.txt` 与构建一致（脚本自身会拦）

## 已知构建产物对照

| 输出目录 | 说明 |
|---|---|
| `nvk-out-341` | 3.1 线已发版渲染器（LC_UUID 831977F0…，610 头） |
| `/Users/skyone/nvk-work/winfix` | sm_75 generic 寻址窗口修复（0x18/0x20 写 0xfe/0xff，75–89 生效） |
