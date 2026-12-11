## LAPQC71 NVIDIA 3.4.2

基线仍是上游（nullmoth/nvidia-macos-driver）**v3.4.1 全量**。3.4.2 相对 3.4.1 只多一件事，但这件事此前从未进过任何产物：**NVK 按完整 `REL=3.1` 补丁链重编**。

### 为什么必须重编 NVK

上一轮 3.4.1 沿用了 3.1.3 的那份 `libvulkan_nouveau.dylib`（sha `f270f20a`，11-24 编）。查构建记录 `08-nvk-bisect-20261125/STATE.md` 第十六节，它当时是用 `REL=3.0` + `NVK_EXTRA_PATCHES=nvk-nak-late-split` 编出来的。而 `nvk-boost-apps` 是后来才补进 `build_nvk.sh` 的 3.1 默认链，**从未被编译过**。

铁证是两份构建输出：`nvk-out-7304-312/BUILD.txt` 标 `release 3.1`、`nvk-out-7304-313` 标 `release 3.0`，两者 sha 都是 `138b7c9f`——同一个二进制，说明当时的 3.1 链里还没有这条补丁。

补丁内容不是一个开关摆设，是 #685 的功耗修复：`NVRM_610_BOOST=apps` 时，WindowServer 每帧提交会让租约永不过期，GPU 常驻 P3、面板常亮、空闲约 12 W。旧二进制里 `apps` 会落进 BURST 分支，等于没修。

### 新 NVK 产物

| 项 | 旧（沿用 3.1.3） | 新（本次重编） |
|---|---|---|
| sha256 | `f270f20a` | `361a4ef1` |
| LC_UUID | `D16D8012` | `831977F0` |
| 大小 | 19,459,472 B | 19,459,648 B |
| exports | 2326 | 2326 |
| 构建链 | `REL=3.0` + EXTRA | **完整 `REL=3.1`** |

- Mesa 基线 `fec8830e`（**mesa-26.3.1**，本 fork 自己的升级，上游 3.4.1 还在 `90a959eb`/26.3.0-rc3），OGKM 头 `610.57.04`
- 22 个补丁全部 `--fuzz=0` 干净应用在 26.3.1 树上，含 `nvk-boost-apps`
- warnings 0，构建期 adhoc 签名（`Identifier=libvulkan_nouveau-UUID831977F0...`），`codesign --verify --strict` 通过
- **补丁进二进制的实测确认**：`"WindowServer"` 字面量引用 1 → 2 处，`_getprogname` 调用 3 → 4 次

另外两条补丁与 LAPQC71D 无关，未编：`nvk-legacy-rm`（Maxwell/Pascal 老卡路径，本机是 Turing）、`nvk-nouveau-macos`（开源 nouveau 后端，本机跑 NVRM 专有驱动）。

### 3.4.1 已含（本次原样保留）

上游 3.3/3.4 落在本 fork 六个核心文件里的修复，逐块补齐，不做三方合并（`git merge-file` / `git apply --3way` 会把本 fork 独有功能当成"上游已删除"而删掉）：

**NVRMFB**
- DDC/I2C 总线的 `kIOI2CInterfaceIDKey`（没有它 IOGraphics 不肯起接口，#594）
- 连接通知欠账（`fConnectOwed`）：开机后插的屏在 IOFramebuffer 注册 connect 回调之前会丢通知，记账到 `registerForInterruptType` 再偿付
- VRAM 洞记账（`nvrm-vram-holes.h`）与 `gCntRefused{Budget,Frag,Rm}` 三个 sysctl
- 旋转 180° 改用 `kIOScaleRotateFlags`；scanout 预留 `nvrmfb_scanout_reserve_for()`
- `enableController` / `applyMode` 重排：占位与丢屏必须返回 true，否则 WindowServer 判定 framebuffer 死了
- boot-args 解析前移到 `kapiInit` 之前；phantom 分支抽成 `startPlaceholder()`；`selectInitialMode` 重写
- 热插拔 `hotplugFire` 的 surround 顺序

**NVRM**
- `releaseBootHold` 诊断行；`sEsc` 输出加固（清零堆块、`readBytes` 长度不符返回 `kIOReturnUnderrun`、`writeBytes` 短写同）
- card info 的 `reg_address`/`fb_address` 只对特权 uid 暴露；BAR 映射加 `nv_pm_bar_map_admit` 准入
- 混合显卡 head 等待预算；`nvrm_power_stop()` 移到 `NVRM::stop` 第一行；rtd3 客户端计数拆开

**Metal 插件**：`nvmtl_nvdec_register()` / `nvmtl_nvdec_hevc_register()` 回到 decode service 构造里（保留本 fork 主队列延后注册的 QQLive 崩溃修复）

**翻译层**（`libnvmtl_translate.dylib`，sha `1ed1421b`）：从 HEAD 重编，无构建路径泄漏、无 `NVMTL_DUMP_FAILED_DIR` 调试钩子、`guarded!` + `panic = "unwind"`

### 自检与产物

`tools/run_all_tests.py`：**299 passed / 0 failed / 1 skipped / 9 not run，共 309**（跳过与未跑均为环境门控）。

| 产物 | 大小 | cdhash |
|---|---|---|
| NVRM.kext | 17,417,408 B | `af0b7534b18ff0df5f29ff0944098cb4c528de78` |
| NVRMFB.kext | 460,816 B | `0e5f061878f1a065bdc6c1d006a9b439e8eb7079` |
| NVAccel.kext（macOS 15） | 350,928 B | `13adbc92f6c218ebf9b5340b0b0e3bc733448287` |
| NVAccel.kext（macOS 26） | 353,488 B | `1f324c74200a644005ff518a4fade88f68ae959d` |
| NVRMAGDC.kext | 74,464 B | `f7e23d9b39db5202f956cb35c6d963a007ad3fb1` |
| NVMTLDriver | 2,442,912 B | `0b35906fb27b5bc37020f7f3b01b5887a091bb82` |
| libnvmtl_translate.dylib | 15,812,688 B | 0 路径泄漏 |

组件版本：NVIDIA 620.73.04 / Mesa 26.3.1 / NVK `361a4ef1`（完整 3.1 链）。四个 kext、两处 NVAccel、插件与 `VERSION` 全部标 `3.4.2`；改版本后已重签并 `--verify --strict` 通过。

> kext 二进制比重签前大约 153 KB，是 `codesign --force` 重写 `__LINKEDIT` 的对齐填充。剥掉签名后与 3.4.1 逐字节相同（`abc419ed050f03b61909ff88fbdf214b6ee3f5d8fd0b49b7b1f6902c635d36d5`），代码本体没有任何改动。

### 安装

双击 `install.command`，或终端 `sudo bash install.command`。从 3.4.1 / 3.2.1 直接覆盖安装无需卸载；安装器自带 SHA256SUMS 校验、备份与回滚，重启生效。**一键安装覆盖本目录全部产物**：驱动 kext（原版，kext 层无改动）+ NVK CUDA sm_75 用户态（装到 `~/nvk-cuda/sm75`，`source ~/nvk-cuda/sm75/env.sh` 即用）+ `rmmsgctl`（装到 /Library/NullMoth，fault 诊断开关，默认静默）。`Hackintosh-cuda-v3.3.0.zip` 是同一份 CUDA 用户态的独立发行件，供单独分发。

上机建议（沿用 `STATE.md` 第七节的教训）：**先不插 HDMI 启动**，确认 WindowServer 无 `-9` 退出再插屏。

### 附带：Hackintosh-cuda-v3.3.0.zip（用户态 CUDA on NVK，sm_75）

Turing（RTX 20 系）用户态 CUDA 兼容层本地构建：libcuda / libcudart / libcublas / libcublasLt / **libcudnn / libcufft / libcurand / libcusolver / libcusparse / libcupti / libnvrtc / libnvvm / libnvJitLink** 共 13 库 + **94 个 sm_75 设备内核** + 冒烟工具，布局 `sm75/{env.sh,lib,bin,share/nvk-cuda/kernels}`。

- 用法：解压后 `source sm75/env.sh`，`sm75/verify.sh` 一键冒烟。
- 本版相对此前构建的关键修复：5 GB GGUF mmap 数值落入 GPU VA 窗口导致的指针误分类（H2D 全量上传曾报 INVALID_VALUE）、大上传 8 MiB staging 复用（模型加载 ~11 MB/s → 秒级）、`ggml_cuda_unroll` 外联 lambda 逃逸 local 指针引发的 FA kernel 挂死（llama.cpp 侧 `__forceinline__` 补丁）。
- 本版新增（fault 诊断 + llama 兼容）：完成等待超时改为可调（`NVK_CUDA_WAIT_NS=<秒>`，默认 30 s，故障排障可缩到秒级），context 隔离后的报错明确指向 GPU fault；`env.sh` 预设 `GGML_CUDA_PDL=0`（sm_75 上 PDL 探测必报错）与 `LLAMA_ARG_DEVICE=CUDA0`（多后端注册时默认设备选择会把权重留在 CPU）。
- **本版新增（全库 sm_75 化，2026-12-11）**：全部构建脚本/Makefile/测试按 `KERNEL_SM` 参数化；cuDNN 44、cuSOLVER 17、cuSPARSE 13、cuFFT/cuRAND 内核补齐 sm_75 cubin；修复 cublasLt tiled ptrarray 与 cufft permute3d 两处 `.local` 溢出挂死（内核改用 shared 内存 staging）；NVVM/NVRTC 兼容层获得 clang codegen 兜底（llvm19 的 llc 损坏时自动切换）。GPU 实测：cuSOLVER 全套 270 PASS、cuFFT rank-3 R2C/C2R + FP64 全 PASS、cuSPARSE bsrsv2/bsrsm2/bsrmm PASS、cuDNN norm/sdpa/batchnorm/pooling/conv 主体 PASS、冒烟 vector_add/cublaslt/gemm_ex/batched 全 PASS。
- llama.cpp b12921 实测（RTX 2070 Super Max-Q）：Qwen3-8B Q4_K_M `-ngl 99 -fa on -dev CUDA0` 全部层上 GPU，提示 213.7 t/s / 生成 36.2 t/s（llama-bench pp256=694.77 / tg32=36.81）；0.6B perplexity 与 CPU 基线数值一致。
- 已知限制（本版带诊断工具）：NVRM kext 不由硬件 fault 路径上报 GPU fault（内核日志无 Xid），fault 只能通过用户态等待超时 + context 隔离发现。本版附带 **`rmmsgctl`**（装到 /Library/NullMoth）：走上游 RM 标准控制命令 `NV0000_CTRL_CMD_SYSTEM_DEBUG_RMMSG_CTRL (0x121)` 运行时设置 RM core 的调试打印过滤（RmMsg），**立即生效、不用重启、不动 kext**。`sudo rmmsgctl SET kgmmu@1,kernelgmmu@1,faultbuf@1,intr@1` 打开 fault 诊断，`sudo rmmsgctl SET ""` 关闭；GET 无需 root。默认静默，开销为零。内核侧另有一条硬约束：内核不能用 `.local` 内存、也不能经 generic 寻址访问 shared（运行时不映射）。
- SHA256 见 `Hackintosh-cuda-v3.3.0.zip.sha256`（本版 142 文件，sha256 `7149f056…`）。


### 附带：Hackintosh-cuda-v3.4.2-sm75.zip（本版自组：全库 CUDA + llama.cpp，sm_75）

自版 AI 推理包（替代 sm_86 时代的 v3.3.0，面向 Turing sm_75）：

- **CUDA 层**：13 库 + 94 个 sm_75 内核（cudnn/cufft/curand/cusolver/cusparse/nvrtc/nvvm 全量），冒烟 4/12/62/6 PASS。
- **llama.cpp**：llama-completion/bench/server/cli + libggml-cuda（sm_75 构建），`llama-infer` 一键启动（PDL 关闭、CUDA0、VA guard 预设）。
- 实测 Qwen3-8B Q4_K_M `-ngl 99`（llama-bench）：pp512 **810.1** t/s / tg128 **33.3** t/s，CUDA graph 全程复用。同法对比 Vulkan 后端（NVK，KHR_coopmat）：pp512 509.0 / tg128 26.5——CUDA 全面占优（pp +59%、tg +25%），AI 场景首选 CUDA 后端。
  > 注：早先记录的 pp 55.9 为 llama-cli 无预热计时，不代表真实吞吐，以 llama-bench 为准。
- 安装自校验：`install.sh` 先 SHA256SUMS 核验再装机 + GPU 冒烟；装到 `~/nvk-cuda/hackintosh-cuda-sm75`。
- zip 178 文件 / 65 MB，sha256 `fb30f39d…`，另见 `.sha256` 附文件。
