# Changelog

## 3.4.8 (LAPQC71 fork)

### New
- Turing（sm_75）硬件光追补齐间接构建与主机侧命令：公开 `accelerationStructureIndirectBuild` 与 `accelerationStructureHostCommands`，新增 `vkCmdBuildAccelerationStructuresIndirectKHR`（按 `ppMaxPrimitiveCounts` 上界构建、叶着色器按实际 range 跳过空槽）以及 BLAS 的 host 侧 build/copy/write-properties 封装；实卡探针 indirect、host 均通过。
- Turing（sm_75）硬件光追支持三角形与 AABB 混合场景：AABB BLAS 不分配硬件 part，TLAS 扫描发现实例缺少硬件 part 时走软件 BVH 遍历；补齐软件 AABB 叶节点的 slab 求交与候选计数，`mixed` 场景软硬件两条路径实卡通过。
- Turing（sm_75）硬件光追支持增量更新与叶子压缩：`MODE_UPDATE` 通过新增 `bvh/update.comp` 原地 refit 已有三角形/AABB 叶子、快速构建块与完成树，不再重建拓扑，更新后保留硬件遍历；三角形叶子移除未使用的 padding，48 B 缩至 44 B（97 三角形 24320 B 分配 / 24208 B 压缩），压缩尺寸查询与更新探针实卡通过。
- Turing（sm_75）硬件光追补齐同距离多命中与硬件超限回退：多候选查询按 tie 容差扫描并跳过硬件已返回的 primitive，避免第二个同距三角形丢失；单个 geometry 子 geometry 数超过 65536 或完成树节点超过 2048 时自动回退软件 BVH。
- Turing（sm_75）硬件光追实现 `PREFER_FAST_BUILD`（flags `0x8`）厂商布局：叶子按 128 B 三三角形块 + 20 B 尾部编码，10 槽位 completion 树（内部节点 mode `0x60`，子节点相对偏移沿用 completion 树规则），`build_flags` 通过 push constant 传入；确认槽位 meta 计数与 3 三角形块对齐的推进规则，并修复多叶/多层场景子节点偏移。RTX 2070 Super Max-Q 实卡 A/big/layers/n8/n20/n50/n70/n71/n90/n96/n512/n4096/n8192/gbig 在 `--build-flags 8` 下全部通过，默认 flags 回归同样全部通过。
- Turing（sm_75）硬件光追支持单个 geometry 超过 4096 个三角形：按 `ceil(n / 4096)` 拆分为硬件子 geometry，使用 12 字节 geometry 表项保存逻辑 geometry 与 `primitive_base` 以还原完整 primitive 索引；同时把完成树工作数组从 1024 扩到 2048（8192 三角形需要 1111 个节点，原数组会溢出并触发 TTU fault）。RTX 2070 Super Max-Q 实卡探针 n4095/n4096/n4097/n5000/n7000/n8191/n8192、big 与多 geometry gbig 均通过。
- Turing（sm_75）硬件光追复核 Windows 全量厂商 dump（AABB、OMM、压缩/更新、fast-build 与 1..512 三角形/TLAS 扫描）：确认头部 0x58 为完成树节点数，AABB 完成节点 mode 0x00/叶槽 meta 0x41 与量化框可还原全部输入包围盒，OMM 0x18 描述符/0x20 根/0x180 primitive 表布局，compact/update 头部标志位（0x00110003/0x00120003）与尺寸变化，fast-build 根/几何段偏移和尺寸；新增 `nvk/hwrt/turing_full_dump_check.py` 校验 44 个二进制全部通过，并更新 `docs/HWRT.md` 布局表 R01/R04/R07/R08/R11/R30..R35；`encode_ttu.comp` 把三角形 BLAS 头部 `0x58` 改为完成树节点数，重建后 A/n96/n512/n4096/n8192/big/gbig/layers 实卡探针全部通过。
- Turing（sm_75）硬件光追解码厂商 fast-build 三角形块：`PREFER_FAST_BUILD` 的几何段按 128 B 块存储，每块 3 个 36 B 原始 fp32 三角形加 20 B 尾部，尾部 word1..3 逆序保存带 `0x80000000` 标记的 primitive id，word4 为 `(valid - 1) << 20`，头部 `0x68/0x6c` 记录块数（96 三角形 32 块，fast-trace 为 36 块）；`turing_full_dump_check.py` 新增逐槽对照 `*_geom0_verts.bin` 与 primitive 覆盖校验。
- Turing（sm_75）硬件光追 AABB 候选探针：新增 `nvk/hwrt/probe/turing/fake_aabb_probe.c/.comp`，把厂商 AABB dump 直接放入假 BLAS 经 TLAS 查询；同套探针对 `blas_1tri` 可命中（t=1、重心 0.2/0.2），而 1/16-AABB 根节点 mode 0x00 全部未命中（强制 mode 0x40 时会在厂商叶指针上 fault，证明 TLAS→BLAS 路径可达）。结合 mode/flag/请求字扫描，确认 SM75 TTU 不返回 mode-0x00 AABB 完成树候选，AABB 继续走现有软件包围盒遍历；同时让 TLAS 编码器从 BLAS 头部 `0x20` 读取完成树根偏移，兼容非固定 `+0x80` 的厂商结构。
- Turing（sm_75）硬件光追补齐 candidate/any-hit 与 flags 组合探针：`hwrt_probe` 新增双层 `layers` 场景、instance/geometry/ray flags 选项和候选计数，覆盖 geometry opaque、instance force flags、面向翻转/裁剪、SkipTriangles、TerminateOnFirstHit、CullOpaque/CullNoOpaque 与 confirm/reject 候选枚举；同时修复 `encode_ttu.comp` 把 instance flags 写入原始 Turing instance leaf 字导致 `TRIANGLE_FLIP_FACING` 触发 TTU fault 的问题。RTX 2070 Super Max-Q 上软件/硬件两路径的 80 组组合矩阵全部通过。
- Turing（sm_75）硬件光追探针补齐 tmin/tmax 边界、镜像实例变换、BLAS 原址拷贝和构建标志测试：实测精确等于 tmin/tmax 不命中（内侧 1 ulp 命中）、镜像实例按物体空间绕序判定正面且 instance flip 再翻转、TTU 遍历不读取头部 0xd0 自地址，偏好快速构建/追踪等构建标志均可用；另用已有 Windows Turing dump 修正布局表 R02/R07/R08/R11 的读数说明（多 geometry 头部 0x58 并非 geometry 数）。
- Metal 路径性能与稳定性更新：链接器/降低器返回的 AIR 文本复用预计算哈希，避免重复 dispatch 重哈希整模块；WindowServer 的小尺寸 optimal 图像默认共享 VRAM 块，并保持其他进程的显式开关；release 构建跳过 MPS 卷积回退路径的诊断格式化。
- Metal 元数据与绑定路径继续优化：AIR 缓存键按模块复用，IOSurface 包装缓存改用无碰撞字节键，资源集合增加直接映射缓存，稀疏 descriptor mask 只遍历已绑定项，纹理地址表仅更新变化的槽位，并跳过 release 下不需要的诊断格式化。
- 控制面板 3D 覆盖项：`NVMTL_VSYNC`（app/on/off，设置 `CAMetalDrawable.layer.displaySyncEnabled`）、`NVMTL_ANISOTROPY`（app/off/2x/4x/8x/16x，按设备上限裁剪）、`NVMTL_TEXTURE_FILTER`（app/nearest/bilinear/trilinear，nearest 同时关闭各向异性过滤）、`NVMTL_AA`（app/off，把 MSAA 纹理与管线降为单采样，并在 pass 结束后把颜色/深度解析附件拷贝到应用指定的 resolve 纹理）。四项已加入 `tools/nullmoth_settings.py` 目录与 per-app 配置键，新增 `tools/test_3d_overrides.c` 主机测试。
- Vulkan for apps 的通用路径可用：发行包内置 Khronos Vulkan-Loader 1.4.367，`vulkan-for-apps.sh --install --with-loader` 默认安装包内 loader 并生成 API 1.4 的 NVK ICD manifest；`VK_EXT_metal_surface` 经 Khronos loader → NVK ICD 的窗口创建、swapchain 与 5 帧呈现探针已在 RTX 2070 SUPER 上通过。
- NVEncVT 支持 macOS 26 的 VBR/VBV 码率控制属性：`VariableBitRate`、`VBVMaxBitRate`、`VBVBufferDuration`、`VBVInitialDelayPercentage`；VBR 峰值与 VBV 缓冲时长可配置，初始 CPB 填充按百分比生效，并按 VideoToolbox 规则拒绝与 `AverageBitRate`/`ConstantBitRate`/`DataRateLimits`/`EnableLowLatencyRateControl` 的冲突组合。
- NVEncVT 的 HEVC 编码默认提供 HEVC Main 4:4:4 与 Main 4:4:4 10，可响应 Screen Sharing 高性能模式对 `HEVC_Main444_AutoLevel` 的请求；显式设置 `NVMTL_NVENC_HEVC_444=0`（或配置文件中 `NVENCVT_HEVC_444=0`）可关闭。4:4:4 码流缓冲扩大到每宏块 768 字节，避免 1080p 高码率帧溢出。
- 混合显示内屏支持多刷新率：Gen9 eDP 在保持面板原生 1920x1080 光栅和同步位置的前提下，通过链路 M/N 与转码器时序编程提供 60 Hz、120 Hz 及面板原生刷新率，5 个分辨率（1920x1080 及 4 档缩放桌面）均可分别选择，扫描光栅和刷新时序始终保持原生 1920x1080。
- 混合显示内屏的每帧提交改为按 head 运行的异步事务：GPU 完成等待、DMA/零拷贝 import 与 present 不再占用 WindowServer 线程，新帧覆盖尚未处理的旧帧，并保留同步回退和 `debug.nmhybrid_async=0` 对照开关。
- 256 MiB 小 BAR1 混合显示表面路径优化：WindowServer 表面改为 GPU-only 显存，BAR1 仅作临时映射；图像池、缓冲驻留与空闲缓存按小 BAR1 收紧，加入低水位回收和显存分类统计；第四档 DMA page-off 改为异步 copy-engine 提交，等待释放加速器锁并按等待耗时自适应轮询间隔。
- NVMTL 提交与表面发布热路径优化：缓存 IOSurface 属性键、采样器表与像素状态签名，复用描述符集，表面写跟踪改用独立锁与原子空路径，发布拷贝并入提交命令缓冲；NMIntelFB 仅在地块变化时重写平面寄存器，接管后暂留固件启动画面直到首帧有像素，并把 present 的 SURFLIVE 守卫收紧到 250 us。

### Fixed
- 缓冲区驻留回收增加定时清扫：驻留缓冲区不再只等后续分配触发老化检查，而是挂起 1 秒定时器持续回收到期缓冲，避免软件全部关闭后显存长时间停留在高位不返还。
- OBS 等采集/录制应用等待 GPU surface 完成标记时，capture pageoff 与 WindowServer 的 surface escape 可能互相等待并卡住。WindowServer 的 GPU mark 现走无客户端 gate 的快速路径，同时 Managed / sRGB IOSurface 保留线性发布图像并通过 optimal 图像做 GPU 拷贝，避免回退到私有图像和系统内存往返。
- 256 MiB 小 BAR1 孔径下为 H.264 编码器多预留显存余量（孔径的四分之一，最低 16 MiB），避免桌面 surface 占满后录制报 RM 0x51；VRAM 图像池新建块在清零完成前不再发布到共享链表，消除并发首分配时写入被清零覆盖的竞态。
- 内屏 PWM 亮度不再强制保留 5% 下限：亮度滑到最低档时 PWM duty 归零并关闭背光，屏幕完全熄灭，调高后恢复。
- 只读 host-import 缓冲在 OS46 映射路径中使用只读访问标志完成零拷贝，失败缓冲不再重复探测；无显示启动后再接入显示器时可重建 NVKMS 显示设备并保留已分配的 WindowServer 表面。
- 混合显示内屏切换缩放分辨率时释放旧 import 槽位占用的 GGTT 表项，避免回切到原生分辨率后找不到连续空闲区而让零拷贝与 DMA 全部回退到 CPU 拷贝。
- NVRM 620 底座在自动颜色格式下会优先选择硬件 YUV 4:2:0，导致 HDMI 采集卡等按 RGB 表面扫描的接收端把画面纵向压缩/重复成条。现在模式设置先显式验证 RGB（保留 HDR/指定位深请求，其次 RGB 8bpc），只有 RGB 8bpc 也无法成立时才回退硬件 YUV 4:2:0；显式 `nvfbformat=0` 仍严格按 RGB 处理。
- 混合显示模式零拷贝 import 在上一帧翻转尚未完成时把忙状态按“import 槽位耗尽”回退为 CPU 拷贝；现在待定翻转改为最新帧覆盖，并同步识别已落地的槽位，连续 40 ms 未落地才判定卡死并回退。
- 混合显示内屏原生刷新率改用面板 EDID 首选时序的像素时钟计算，不再被 250 ms VBL 计数单次量化成 143/147 Hz；模式切换前先回收常态待定的 owned flip，仅在仍有写者或隔离缓冲时返回忙。
- 内屏 60/120 Hz 模式改用固件实际的原生水平时序与垂直同步位置（1090/1100），修复此前硬编码 1098 导致模式校验失败、系统设置切换刷新率后自动回到 144 Hz 的问题。
- 切换颜色描述文件等导致 IOSurface 描述符重建时，混合显示零拷贝 import 会重新准备并映射槽位，只对已 prepare 的描述符执行缓存 flush，避免对未 wire 的 IOMemoryDescriptor 调用 performOperation 触发内核 panic。
- 内屏刷新率可行性检查改为按 `DPLL_CTRL2` 中 eDP 端口选择的 DPLL 解码链路时钟，不再固定读取 DPLL0；修复固件把 eDP 交给其他 DPLL 时 120/60 Hz 被误判为带宽不足的问题。


## 3.4.7 (LAPQC71 fork)

### New
- LAPQC71 混合输出面板驱动 `NMIntelFB.kext` 新增 PWM 背光切换：通过 eDP AUX 控制内屏背光，并新增 5 档缩放分辨率与硬件 VBL 中断。
- 驱动包集成显卡遥测工具套件：`nvmtl-smi`、`nvidia-smi`、只读 `libnvidia-ml` 兼容库与 `nvmtl-hud.app`。
- 混合显示模式支持 Gen9 零拷贝导入，并回收残留 GGTT 映射。
- Turing（sm_75）硬件光追新增多级 BLAS 编码与完整命中返回字段（默认关闭，剩余功能继续补齐）。

### Fixed
- 混合显示模式开机等待约 60 秒：GFX0 改为无连接 IOFramebuffer 占位，GPUWrangler 不再等待 iGPU 发布。
- RTD3 电源资源不再要求手工指定路径：自动读取 GPU 的 `_PR3`，读不到时使用同节点 PowerResource。
- 混合显示模式的内屏输出画面与合成异常：完善 DMA 扫描输出、表面共享与 AGDC 初始化。
- 更新驱动时 per-app 图形配置键可能丢失：保留带点号和连字符的应用键。

### Changed
- 安装与卸载流程纳入遥测工具，并在回滚时恢复旧工具与配置。
- `NMIntelFB.kext` 纳入安装器 KEXTS、备份/回滚、AuxKC 校验和签名授权流程（同时放入 `Library/Extensions` 与可选 kext 缓存），不再遗漏或停留在旧版。
- `NMIntelFB.kext`、遥测工具、3.4.7 版本号与 NVK 布局校验同步进包；全部版本化组件与 `VERSION` 统一为 3.4.7。


## 3.4.6 (LAPQC71 fork)

### New
- Turing VP8 hardware decode in `libnvencvt` on TU10x/TU116 and TU117 (NVDEC class 0xc4b0, GTX 16 / RTX 20).
- Turing VC-1 hardware decode in `libnvencvt` on TU10x/TU116 and TU117 (NVDEC class 0xc4b0): WVC1 / VC-1 Advanced and WMV3 / VC-1 Simple-Main register as VideoToolbox decoders, with field-picture and skipped-frame handling and per-session access-unit buffering.

### Fixed
- Telemetry no longer stops for the rest of the boot when one utilization firmware read exceeds 500 ms: the utilization and telemetry stop latches are separate, and telemetry slow reads back off 30 s (up to 300 s) then retry instead of latching. RUSD re-arm now keys on the shared-block core fields rather than `out->valid`, which the PCIe/VRAM/sensor fallbacks kept non-zero, so the polled-data mask retry actually fires.
- NVK on macOS hides optional entrypoint stubs (`.private_extern`), removing 2,965 `<weak-def-coalesce>` dyld binds and cutting process load time (#682).
- Turing video-memory CPU mappings (NVENC/NVDEC `userd`) keep write-combining under 620.85.02, while the usermode doorbell page stays default/non-WC.
- VP8 frame payload length is checked against the allocated bitstream buffer before copying.
- HEVC and H.264 parameter-set/slice-header parsers no longer share one process-global bit reader (`static Br`): concurrent VideoToolbox sessions in one process (e.g. Electron/Douyin preloading and switching videos, multiple browser tabs) could overwrite each other's reader state and decode wrong slice headers, producing transient black blocks/bars. Each parse now uses a fresh stack reader (upstream #741 applied to HEVC, extended to H.264).
- Remaining per-session decoder scratch buffers are no longer function-local statics: VP8 probability-debug snapshot moved into `Vp8Dec`, AV1 film-grain and tile-group scratch moved into `Av1Dec`, VC-1 Simple/Main framing reuses the session access-unit buffer, and `rm_class`'s class-list query is stack-local. Concurrent VideoToolbox sessions in one process no longer corrupt each other's VP8/AV1/VC-1/class probe state.
- WindowServer page-off waits for GPU completion without holding the accelerator lock by default (`debug.nvaccel_pageoff_unlocked_wait=1`, upstream #791): field testing on RTX 3070 showed desktop-switch freezes of 100-300 ms disappear and remain stable; `=0` still restores the old locked wait.
- MTLTextureUsageUnknown private textures that can be storage images now request native storage support up front, for direct, heap-sized and placed allocations and their mip/slice views, so array writes (e.g. Blender EEVEE lighting LUTs) are no longer dropped on the single-level storage twin (upstream PR #782).
- WindowServer's `nvmtl.execution` dispatch queue now runs at `QOS_CLASS_USER_INTERACTIVE`, so compositor work is not deprioritized behind background queues (upstream PR #739).
- Pooled P010 VideoToolbox outputs are validated (surface plane count/format/size and row spans) before the untile writes, and carry an IOSurface id+seed marker so a delayed consumer drops a recycled frame instead of decoding into stale pixels (upstream PR #733).
- The bindless/BDA descriptor-set fast path invalidates cached buffer-slot presence bits before clearing the change mask, so rebound or unbound buffer slots are rewritten instead of reusing stale descriptor state (upstream PR #662).
- The binding-640 address table now substitutes the dummy buffer for any buffer slot whose device address is 0, and logs it, preventing a shader read through the address table from faulting at 0 (mitigation for #790 ANGLE `fixIndexBuffer` `FAULT_PDE`).

- NVRM stubs 620.85.02's TDISP hooks (`os_is_tdisp_tdi_run_state`, `os_map_device_paddr_range_protected`); without them `kmutil` refuses to link NVRM on macOS 26.7.3, and TDISP remains disabled on macOS.
- Turing dynamic shared memory above 48 KB (up to 64 KB) no longer hangs with `VK_TIMEOUT` / Xid 13.
- Turing inter-kernel synchronization uses GDQ and 64-bit sync2 storage barriers instead of the previous serializing path.

### Changed
- Kernel and display base upgraded to NVIDIA open GPU kernel modules 620.85.02; GSP firmware and microcode pinned to 620.85.02.
- Graphics stack upgraded to Mesa/NVK 26.3.2; NVK rebuilt against the 620.85.02 header tree.
- Metal plugin, `libnvencvt`, `nvmtl-boost` and the DLSS/NGX and firmware fetch scripts updated to 620.85.02.
- All four kexts, both NVAccel slices, the plugin, the NVK renderer and `VERSION` carry 3.4.6.

## 3.4.2 (LAPQC71 fork)

### New
- Full Turing (sm_75) CUDA userland: 13 CUDA libraries and all 94 device kernels rebuilt with `KERNEL_SM` parameterization. Ships inside the one-click installer (installed to `~/nvk-cuda/sm75`) and as the `Hackintosh-cuda-v3.4.2-sm75.zip` add-on (llama.cpp b12921 + sm_75 backend). Qwen3-8B Q4_K_M `-ngl 99` on the LAPQC71D: 810 tokens/s prompt processing, 33 tokens/s generation.
- `rmmsgctl`: runtime RM debug-print filter over the standard control command `NV0000_CTRL_CMD_SYSTEM_DEBUG_RMMSG_CTRL (0x121)`. Takes effect immediately, no restart, no kext change; installed to /Library/NullMoth, silent by default.
- VP9 hardware decoding and H.264/HEVC encoding on Turing: `libnvencvt` now registers automatically on Turing cards, not just Ada/Ampere. On-machine measured on TU104 (LAPQC71D): VP9 1080p decode (NVDEC class 0xc4b0) and H.264/HEVC 1080p encode (NVENC class 0xc4b7, 30 noise frames at incompressible bitrates, no RM fault). AV1 encode stays Ada-only (Turing's NVENC has none); `NVMTL_NVENCVT=1` still forces, `0` or `nvrm610.conf` disables.

### Fixed
- NVK is rebuilt with the complete `REL=3.1` patch chain on Mesa 26.3.1, so `NVRM_610_BOOST=apps` now really reaches the #685 fix branch: the GPU no longer sits at P3 with the panel always on at roughly 12 W idle.
- Ports of the upstream 3.3/3.4 display-stack fixes into the fork's six core files: DDC/I2C interface ID, owed connect notifications, VRAM hole accounting, 180° rotation via `kIOScaleRotateFlags`, `enableController`/`applyMode` reordering, hotplug surround order.
- cublasLt tiled ptrarray and cufft permute3d kernels no longer spill `.local` and hang (shared-memory staging); NVVM/NVRTC falls back to clang codegen when the llvm19 `llc` output is broken.

### Changed
- Performance ports from the same-TU104 fork line (see `docs/FORK-PERF-MERGE.md`): AIR hash reuse (+22.6% Geekbench Metal), WindowServer image pool with its concurrency fix, convolution diagnostics skip, small-BAR encoder headroom (fixes OBS recording failing with RM 0x51), Metal metadata/binding overhead reduction.
- NVRM telemetry layer (`nvrm_telemetry_rusd`), single-writer log blocks, late-arm reordering (`nvrmArmDisplayStack` split), `NvrmMoveQuiet`, rtd3 client accounting.
- Components are versioned uniformly as 3.4.2 (four kexts, both NVAccel builds, plugin, VERSION) and re-signed; `tools/run_all_tests.py` 299 passed / 0 failed.

## 3.4.1

### Fixed
- The 1401 Mac app adds a missing experimental GPU driver to the EFI itself, and puts AMFIPass.kext after Lilu.kext, instead of stopping. The driver itself is unchanged from 3.4.

## 3.4

### Fixed
- Metal plugin: Messages and other apps that load many Objective-C classes no longer crash at launch. The plugin no longer lists every class in the process, and its class check reads the class pointer safely (#708).
- A Kepler or Maxwell/Pascal card refused by the installer is told which 1401 kit fits it.
- The uninstaller logs whether the app or the boot-menu tool started the removal.
- The video encoder library is named @rpath/libnvencvt.dylib; the 3.3 build carried a build folder in it.
- Legacy kits are archived as root:wheel.
- Navi 22/24 kit: firmware comes from NullMoth's mirror first, checked by SHA-256, with GitLab as the fallback.
- AMD's firmware licence ships with the driver (licenses/AMD-amdgpu-firmware-LICENSE.txt) for the kits that download amdgpu firmware.

## 3.3

### New
- Local AI: the driver bundles Hackintosh-cuda by GeekAudio (https://github.com/GeekAudio/Hackintosh-cuda, https://github.com/GeekAudio), llama.cpp on the GPU through CUDA over NVK, with his permission and credit. RTX 5060, Qwen3-8B Q4_K_M: about 75 tokens/s, about 140 with a speculative drafter, over 400 when editing code.
- AMD RDNA 2 integrated graphics (Ryzen 6000 / 7000 / 9000 APUs), EXPERIMENTAL bring-up: package/rdna2igpu builds RDNA2iGPU, a Lilu plug-in for Apple's own RDNA 2 driver; off unless started with -nmrdna2igpu, with its own SMU 13 power layer (ported from AMD's MIT-licensed amdgpu) since Apple's driver has none (docs/RDNA2-IGPU.md).
- AMD Vega integrated graphics (Ryzen 2000-5000 APUs), EXPERIMENTAL: package/vegaapu builds NMVegaAPU, a Lilu plug-in that lets Apple's own Vega driver run the APU for Metal (display stays on the firmware framebuffer for now); off unless started with -nmvegaapu (docs/VEGA-APU.md). Testers wanted.
- AMD RDNA 3 cards (RX 7000 / Pro W7000), EXPERIMENTAL bring-up: package/rdna3 builds the RX4Darwin driver (BSD-3) with an RDNA 3 port applied (per-IP firmware, GC 11 register map, DCN 3.2 boot display); it stays read-only unless started with rdna3-bringup (docs/RDNA3.md). Testers with an RX 7000 card wanted.
- AMD Navi 22 / 24 cards on macOS 26 (RX 6700 / 6750, RX 6400 / 6500), EXPERIMENTAL: package/navi2x builds Navi2xEnabler, a Lilu plug-in that lets Apple's own RDNA 2 driver run these chips with their own Linux firmware (docs/NAVI22-24.md). Not yet run on a card; testers wanted.
- AMD GCN 1-3 cards on macOS 26 (Radeon HD 7000, R7 / R9 200 and 300, FirePro of those chips), EXPERIMENTAL: package/amdgcn rebuilds Apple's own macOS 12 GCN drivers from Apple's installer on your Mac and installs them under /Library beside macOS 26's own AMD drivers (docs/AMD-GCN.md). Testers with a GCN card wanted.
- Kepler cards on macOS 26 (GTX 600 / 700, GT 710 / 730), EXPERIMENTAL: package/kepler rebuilds Apple's own macOS 11 Kepler drivers and the Metal 3802 compiler from Apple's installers on your Mac and installs them under /Library (docs/KEPLER.md). Testers with a Kepler card wanted.

- macOS 26 can keep code signing switched on. NMTrust, a small Lilu plug-in, lets only the driver's own files, in the
  driver's own folders, through macOS's library check; every other file is checked as on any Mac. The installer lists
  the driver's files by their code-directory hash in NMTrustList, built into the auxiliary kernel collection. The 1401
  app switches code signing on only after NMTrust has shown it works on that Mac (SECURITY.md).
- Maxwell and Pascal cards (GTX 900 / 1000), EXPERIMENTAL: NVIDIA's resource manager from its web driver with the
  NVRMLegacy bridge, an NVK path for Kepler, Maxwell and Pascal, and an optional accelerator and Metal plugin
  (docs/MAXWELL-PASCAL.md). Testers wanted.
- Intel HD 4000, Haswell and Broadwell graphics on macOS 26, EXPERIMENTAL: package/inteligpu rebuilds Apple's macOS 12
  drivers from Apple's installer on your Mac. Sandy Bridge (HD 2000 / 3000): package/snb, from Apple's 10.13.6 drivers.
- Rocket Lake (UHD 730 / 750), EXPERIMENTAL: a WhateverXe 0.8.7 port, opt-in with -wex-rkl.
- The older-card kits take only the files they need from Apple's installers and need no developer tools on the Mac.
- NVK: a nouveau back end for cards NVIDIA's resource manager does not drive (Volta and others), off by default.
- Each NVIDIA card records what the driver decided about it (accepted, started, refused, off), for the first-login report.

### Fixes
- CUDA modules with more than 4,096 ELF sections (llama.cpp's sm_120 backend has 5,193) load.
- A CUDA launch using 64 KiB or more of shared memory no longer wraps to a tiny size; a request above the largest SM configuration is refused instead of stopping the application.
- Static CUDA kernels in nvcc-built modules are found.
- Back-to-back CUDA kernels chain on the GPU instead of waiting for idle between them (small kernels 3.1 µs to about 1.7 µs). NVK_CUBIN_GDQ=0 restores the old path.
- The installer stops with a plain message when System Integrity Protection protects the driver's folders, instead of
  failing part-way.
- A driver install or removal no longer drops another driver's kexts from the auxiliary kernel collection (an older-card
  kit's drivers carry Apple identifiers, which a folder-only build left out); removal no longer stops on other NullMoth
  kexts.
- The package's helper scripts come from this release: 3.2 shipped an earlier fw_fetch.sh without the download progress,
  resume and offline lookup of #598.
- Local AI is staged during the install and set up for your account after the restart, so a slow GPU test can no longer
  hold the install.
- Older-card kits undo a placement that fails part-way, report a removal macOS refused, and keep what they replaced
  outside /Library/Extensions.
- HDMI / DisplayPort audio with one external display and no ELD takes the codec pin that reports a display.
- NVRM takes its own match category, so another display driver can no longer win the card and leave NVRM unprobed.
- Security: an ordinary process can pin only a bounded number of pages; the escape buffer is capped at NVIDIA's 16 KiB;
  a surface share may name only an RM client the caller allocated; the whole-BAR VRAM range, the AGDC object pointers and
  accelerator completion marks are only for root and the window server; NVRMLegacy opens GPU channels only for root and
  the window server; surface import cookies are random; release logs refuse hard links and files another account owns;
  vulkan-for-apps.sh stages in a root-only folder.

## 3.2

### Fixes
- World of Warcraft's fragment shaders were refused whole (#593): center interpolation now lowers to a plain read of the input.
- Photoshop crashing in the shader pipeline (#687): libraries go through the in-process LLVM reader one at a time.
- 10-bit and HDR10 output: the timing range offers 10 bits per channel when 30-bit scanout or HDR10 is on (it said 8 only), and is published again when the display's EDID arrives (#30, #609).
- A host-memory import that is refused now names the error, the alignment it needed and the page offset (#667).
- Hardware encoding on RTX 40 cards that could not open the first encoder engine now opens the other one (#550).
- A display that stayed dark after sleep: a wake the display stack refuses while it is still resuming is tried again (250 ms up to 2 s apart, at most 8 times).
- A display connected after a start that found none now brings the display stack up (#288).
- The 180-degree rotation setting works (#584, from community PR #681).
- A scaled (HiDPI) desktop is offered on the panel's own full raster, not on whatever mode the firmware started it in (#535).
- Cards with a small BAR1 (256 MB or 64 MB) keep room for surfaces: the scanout reserve follows the BAR1 size and the number of connected displays (#602, #364, #462, #489).
- The GPU going idle (RTD3): only clients that really use the GPU keep it powered (#672), and the log says what keeps it on.
- Programs that use stencil export no longer fail to compile when the stencil lowering cannot handle a shader (#193).
- Remote-desktop clients missing keyframes (#388): a keyframe no longer carries the "not sync" mark, as Apple's encoders write it.
- The accelerator can no longer flood the kernel log: 200 lines a second at most, with a count of what was dropped (`-nvaccelverbose` lifts it, #382).
- A display with modes above 60 Hz starts at its preferred rate; `nvfbhz=N` picks another start rate (#93).
- Starting a PC with a card whose BAR1 moves could freeze with the verbose screen on: the console is switched off and the card's other functions are let finish before the move, and everything is restored on every way out.
- The display driver could crash at start on some machines (a large stack frame on the start-up thread); its rate tables moved off the stack.
- WindowServer could be stopped by its watchdog while shaders warmed up: queued sets are translated by two workers, and a program that needs a set nobody started translates it at once.
- High-refresh displays (165 and 240 Hz) lost half a frame waiting for the flip latch: the wait is deferred from 143 Hz up (#424, #603, #300); `debug.nvrmfb_flip_latch_auto=0` restores the old wait.
- DDC (monitor brightness and input control) works: the I2C bus carries the interface id macOS needs (#594, from community PR #596).
- The uninstaller removes the guard logs and the remaining helper files after a successful removal.
- The documentation no longer tells you to force ResizeGpuBars 13 / ResizeAppleGpuBars -1, which froze machines whose firmware gives a 32 GB BAR1 (#93).

### New, opt-in
- `nvrmbar1grow=1`: lets an MXM card whose BAR1 must grow use the fallback range (#489).
- `nvfbderived=1`: high-refresh panels also offer half and quarter rates of their high modes (#478).
- `NVRM_610_BOOST=apps`: applications keep the GPU boost, the compositor does not, so a laptop panel idles at a low power state (#685).
- `NVENCVT_BLACKWELL_AV1DEC=1`: hardware AV1 and VP9 decoding on RTX 50 cards, with correct edge padding (#630).
- `package/install.sh --audio-only`: installs only the HDMI/DisplayPort and HD Audio driver, on a PC with no NVIDIA card or no wish for the GPU driver.

### Security
- Programs that are not root or WindowServer can no longer map the GPU's register space (`nvrmbarmap=0` logs and allows).
- Pinned-memory requests are capped and logged, buffers passed through the escape interface are checked, and card details are given only to privileged callers.
- The release shader translator runs no external program and refuses raw bitcode; a translation that fails returns an error instead of stopping the caller.
- A development build of the Metal plugin cannot be installed: the package and the installer refuse it, and release builds hold none of the debug request files.

### Diagnostics
- BAR1 refusals are counted by kind (budget, fragmentation, resource manager), surface grant ranges are recorded, and the boot hold logs its uptime.

## 3.1

3.1 is the 3.0 patch set rebased onto the upgraded bases: the kernel-side ogkm moves from 620.70.06 to **620.73.04**, the
Vulkan side moves from Mesa 26.3.0-rc3 to the **mesa-26.3.1** tag, and the GSP/ucodes firmware is aligned to the NVIDIA
620.73.04 release (the kext's firmware directory and its SHA-1 pin set move with it; `fw_fetch.sh` carries the new pins).

### Changes
- ogkm/NVRM base 620.70.06 → 620.73.04: the kapi gains PM lock helpers (`nvkms_lock/unlock_pm_from_kapi`); the xnu side
  answers them with no-ops (the PM window is already serialized on the xnu side), plus TDISP BAR1 semantics, FP16 FMT
  bypass and a per-layer CSC override come with the upstream diff.
- GSP firmware (`gsp_ga10x.bin`, `gsp_tu10x.bin`) and microcodes (`ucodes_ga10x.bin`, `ucodes_tu10x.bin`) move to the
  620.73.04 files. Loading a 620.70.06 firmware under a 620.73.04 RM left the GPU reported to userland with SM version 0
  and failed ESC commands — Vulkan enumerated no device until the firmware matched.
- Mesa/NVK base 26.3.0-rc3 (90a959eb) → mesa-26.3.1 (fec8830e); the NVK patch chain applies unchanged.
- `build_nvk.sh` grows a `3.1` release branch (same chain as 3.0).
- The DLSS/NGX stack moves to the 620.73.04 package with the RM: `dlss_fetch.sh` pins the 620.73.04 .run and its
  `libnvidia-ngx.so.620.73.04` core, the NVML stand-ins (`dlss_fg.c`, `dlss_rr.c`, `nvmtl_dlss.c`) report 620.73.04,
  and the build defaults (`build_rm620.sh`, `build_kms620.sh`, `build_release_inputs.sh`) follow the 620.73.04 tree.
  Upstream's 3.1 also merges in: the VFX translator fixes, the NAK late memory-access split (the `nvk-nak-late-split`
  chain entry, verified against the mesa-26.3.1 base), and the boot-guard one-answer-per-boot fix.

### Fixes (from upstream 3.1)
- The lock screen and login window crashing in a loop (SecurityAgent or loginwindow, "Floating point exception" in VFX, #624 #569): the user picture is drawn by VFX, and nine of its ray-tracing kernels could not be built, so VFX divided by the thread count of a pipeline that did not exist. The shader translator now follows a value a shader keeps in a local structure and reads back in a helper (VFX keeps its acceleration structure that way), and returns of textures and pointers from helpers. Every compute kernel in VFX now builds (312 of 312; 3.0 built 249 and refused 27), and eight VFX fragment shaders that were refused build too.
- The shader compiler stopped with "Internal compiler error in NAK" on some large kernels: a memory read wider than its alignment reached the last compiler stage. It is split into reads the hardware accepts.
- The accelerator and the display driver refused to start, without a word, on the second start after a failed one, while the GPU itself was up (#633). Every driver now gets the same answer from the boot guard for the whole start.
- Installing with no internet: the installer finds NVIDIA's driver package (the GPU firmware's source) in Downloads, on the Desktop, in /Users/Shared, or on a USB stick such as the 1401 stick, and a download that stops is continued instead of restarted (#644 #639).
- The 1401 Mac app sitting on "installing" with nothing moving (#598): the 550 MB NVIDIA package download now prints its progress.
- The Ryzen laptop power profile never applied (#590 #631): its helper was linked without the identifier macOS 26 requires and was refused at every start.

### Carried from the 3.0 line (local patch set, all on the new base)
- Video apps (VideoToolbox reentrancy) crashing at launch: the five VideoToolbox component registrations run on the next
  main-queue turn, so Metal's device enumeration only ever sees a complete device; every NVMTLDevice is pinned for the
  life of the process.
- Headless boot keeps a placeholder framebuffer and answers its VRAM range so WindowServer holds on; the device is rebuilt
  with a fresh display enumeration when EDID is not ready yet.
- Telemetry v3: framebuffer occupancy (VRAM used/total), PCIe link, fan, ECC, row remap, engine utilization, instant power,
  clock table — published under the names the monitoring tools read; head hardware-state and kapi event counters as debug
  sysctls.

## 3.0

### Fixes
- Processes that lost the GPU right after login on 2.9 (transparent Dock, icons that went missing, a lock screen that crashed in a loop, apps that crashed at launch): the GPU could read a small command before the driver's write of it was visible to it and stopped the process's channel. The memory those commands are written to is no longer cached by the GPU.
- System Settings > Displays hanging for seconds when it opens (#567): a search of the shader text ran on every call; its answer is kept.
- Apps built with an old SDK that crashed at launch on the NVIDIA device (Canon CaptureOnTouch #571, OpenCore Configurator #545): the system version they are told ("10.16") is read correctly, and a refused device no longer crashes the app.
- Camera previews that stayed black (Photo Booth #568): 4:2:2 video textures are on by default, as on Apple's drivers (`NVMTL_YUV422=0` turns them off), and a per-frame shader scan is kept instead of repeated.
- WindowServer spending time in the kernel while a video plays (#566): a surface is marked once per commit instead of once per texture per pass.
- A shutdown or restart that hung: a GPU usage reading that does not come back stops the once-a-second sampler.
- A buffer is never copied into a multisample image; the request is refused and named in the log.
- A monitor that came up as a 1920x1080 television after some restarts, with its own resolutions missing until a cold start: the memory a display scans out of no longer depends on the first identification the monitor sends.
- The uninstaller also removes the hybrid laptop panel drivers.

### Experimental: older macOS releases
- Driver kits for macOS 14 Sonoma down to Mac OS X 10.7 Lion, one per release, each compiled for that release and linked with that release's own kernel linker. None has been run on a card.
- `install-legacy.sh` in each kit checks the kit, test-links it against the running system and prepares the GPU firmware before it changes anything. The display driver starts on `nvfb=1`; the accelerator stays off until `nvaccel=1` is added.

## 2.9

2.9 is the last 2.x release for macOS 15 Sequoia and macOS 26 Tahoe. It carries every fix we had for both systems, on GTX 16 and RTX 20, 30, 40, and 50 cards, plus a large set of new features. New features that have not been proven on enough hardware are **off by default** and listed under "Experimental" below: you switch them on one at a time from the 1401 Mac app.

Update from the 1401 Mac app, or download the package below. Restart after installing.

### Fixes

#### Login, desktop, and stability
- Login window on macOS 26 that showed a black screen with only a cursor: the login window's 10-bit frames now reach the panel.
- WindowServer hang after display sleep: a frame with nowhere to go is dropped instead of switching the asynchronous swap off (#470, #353).
- After a GPU loss, apps get a proper "device removed" error instead of a nil command buffer that made WindowServer abort. The log names the cause.
- Login hangs while shaders translate: Core Animation shader variants translate about three times faster (1.6 s to 0.48 s each), new libraries translate in the background once, and recorded variants are warmed into the cache before they are asked for.
- WindowServer keeps its shader cache across restarts (the cache folder is now chosen by a real write, so a sandboxed WindowServer no longer loses it). Settings panes open faster.
- Shader cache entries prove they are whole before they are used.
- Boot guard: the start counter is saved on every change, so a start that panics still counts (#529), and a WindowServer that keeps dying no longer counts as a good desktop.
- A failed mode set at boot no longer kills the framebuffer.
- A stuck GSP fails its call at the first timeout instead of holding the system.
- A texture that owns a view of its image is never moved between memory homes.
- Static samplers are created on the shader's own device (PR #530).

#### Boot, BAR1, and shutdown
- **Shutdown and restart**: the GPU is quiesced and the BAR layout is handed back to firmware at power-off and restart. This is aimed at the boards that would not POST after a macOS shutdown (#488) and at shutdowns that hung on the last frame.
- BAR1 placement is clipped to the limit macOS can map (Legion and other laptops whose BAR1 landed above it), and apertures are staged before any PCI write.
- A BAR missing from the device's memory list is recovered from assigned-addresses or the BAR register (boards without Above 4G / Resizable BAR, #344, #346).
- A firmware BAR1 above 8 GB is resized to 8 GB (16 GB BAR1 stalls, #23, #105, #155). A BAR1 that must grow past 4 GB is placed from the fallback range when other devices already sit above 4 GB.
- The headless deadline starts after the settle delay, and the boot hold is released when no connector has a display (hybrid laptops with the panel on the integrated GPU waited 40 s, #516).
- Bus mastering that firmware leaves on is switched off until the card is started.
- A card the model table lacks is named from its GPU profile instead of showing only a PCI id.
- A40 and L40 added to the device table. The table is checked against NVIDIA's 620.70.06 list.
- Small BAR1 windows: surface requests are rounded to size classes to reduce fragmentation.
- One user-client connection can carry many CPU mappings, which removes a per-mapping connection cost.

#### Displays
- 240 Hz, 300 Hz, and faster internal panels that were black above 60 Hz: the timing range now reaches 2.7 GHz pixel clock and 540 Hz (#429).
- HiDPI at high refresh: the highest refresh rates are kept when macOS lists more timings than fit (180 Hz HiDPI modes, #359), and the head-scaler limit is learned instead of assumed (#360).
- Derived half and quarter refresh rates for 240 Hz and faster panels (#478).
- 4K over DisplayPort-to-HDMI adapters: hardware YUV 4:2:0 for modes RGB cannot carry (general port of PR #459).
- DSC decisions follow the connector's own limit (DisplayPort versus HDMI), which fixes dual-screen flicker on some cards (#77).
- Two identical monitors each get their own registry location, so their colour profiles and identities no longer merge (#509).
- Login-window gamma is applied before login (#413).
- Hot-plug after a boot with no display attached now reaches the idle display ports (#288). A boot that finds no display looks again, 6 times, 3 s apart (#88).
- Mode changes wait a bounded time for the display gate instead of hanging in the kernel.
- Laptop brightness: a start-up request for full brightness no longer overwrites your saved level (#525). Internal panels with no registered backlight get eDP backlight control over DPCD.
- Rotated displays can offer other resolutions (`nvfbrotscale=1`, #138).
- EDID override files and smaller boot rasters are supported (idea from PR #468).

#### Video
- Hardware video encode on RTX 40 (Ada) and RTX 30 (Ampere): NVENC registers on those cards, and in the system decode service. VP9 and AV1 decode added (vendored mickys/nvenc 0.9.5, MIT).
- FFmpeg and other clients that ask for low-latency rate control are accepted (#275).
- Screen Sharing high-performance mode: the encoders and decoders answer the pixel-rate questions the Screen Sharing host and viewer ask.
- HEVC Main 4:4:4 profiles are named for clients that request them (opt-in).
- Hostile-stream fixes in the HEVC, H.264, and AV1 parsers, found by fuzzing.

#### Audio
- HDMI and DisplayPort volume and mute for display audio (opt-in `nmhdavol=1`, #501).
- The audio driver is built from the repository's own sources at release, with its pin table.

#### Apps and shaders
- Roblox and Photoshop compute shaders built with the newest Metal toolchain were refused: the translator now accepts the extra operand AIR 2.9 adds to atomics.
- Apps that build render shaders at start-up and then opened no document (#511): program-scope sampler tables are lowered.
- WebGL terminals that drew no text: texture and sampler reads are kept.
- DaVinci Resolve viewer shader: vectors loaded from struct-wrapped scalar arrays.
- Samplers chosen by a condition or an index are sampled per candidate instead of refused.
- Compute pipelines honour the stage-input descriptor (strides, offsets, formats).
- Pull-model interpolation (`interpolant<T>`), nested argument encoders, threadgroup vector arrays indexed as scalars, pointer-select comparisons.
- OpenGL: binding a texture or sampler no longer formats a string on every draw (#531).
- Compute kernels that write through unaligned buffer offsets get their bytes back (#498, opt-in).
- The accelerator publishes the revision and renderer id fields Apple's accelerators publish (#384, #379).
- Device capability answers (vertex amplification count, 32-bit float filtering, MSAA, texture LOD and others) are decided from what the Vulkan device really reports.

#### Power
- The GPU is boosted per burst of work instead of for the whole life of every app, so it can drop to its idle state between bursts (#522, #500, #314).
- Kernel logging is quieter: per-frame, per-query, and per-client lines appear only when asked for.

### New features
- **NVIDIA 620.70.06 base with a reproducible patch chain**: the kernel parts are built from NVIDIA's pristine open source release with every patch applied by the build, and the build refuses any other tree.
- **NVK on Mesa 26.3.0-rc3.**
- **Frame-rate limiter** per application (`NVMTL_FPS_LIMIT`), and your per-application list survives updates.
- **Driver settings** window in the 1401 Mac app: one catalogue of display and performance settings, with your card's PCIe link and BAR facts. Every change is confirmed.
- **Game Mode** (NullMoth's own): a full-screen game in front raises its own GPU priority and lowers background GPU work; everything is restored when you leave. Off by default, with a menu-bar indicator.
- **Colour controls**: output depth, format, range, and vibrance.
- **Metal features**: Metal 4 counter heaps, GPU-written indirect command buffer ranges, nested argument encoders, GBGR422/BGRG422 textures, framebuffer-fetch emulation for colour-reading pipelines.
- **Vulkan for apps** (opt-in): a Khronos loader built from pinned source, so applications can use the driver's Vulkan directly, including windows through `VK_EXT_metal_surface`.
- **Tools**: `nvmtl-smi` (read-only GPU report), `nvmtl_gpus` (cards, link speed, driver state), `nullmoth_settings` (safe settings editor), `nvmtl-boost` (run-time boost switch).
- **Fan speeds on every desktop**: 1401 gives AMD desktops SMCSuperIO too, with VirtualSMC and its sensor plugins built from source.
- **Ryzen laptops**: an optional power-limit profile (pinned, verified RyzenAdj build with a root-only kernel helper).
- **iPhone and iPad apps**: the Mac app's ARM apps page can take an unencrypted `.ipa` and turn it into a Mac app.

### Experimental (off by default)
The 1401 Mac app has a new pane, **Experimental drivers and features**, with a switch per item and Select all / Deselect all. The 1401 builder now places NullMoth's own EFI drivers that fit your PC into the EFI switched off, and this pane turns each one on or off. Please report what works.

- HDR10 and 30-bit output (`nvfbhdr=1`, `nvfb10bit=1`), variable refresh rate (`nvfbvrr=1`).
- Hardware ray tracing on the RT cores (`NVK_HWRT_QUERY=1`), including an 8-wide encoder and curve geometry.
- Hybrid laptops: render on NVIDIA and present on the integrated GPU's panel (Intel and AMD panel drivers, `nmhybrid`), per-app GPU policy.
- Idle GPU deep sleep on laptops (`nvrtd3=1`) and idle PCIe link power saving (`nvrmaspm=1`).
- Notebook power budget (`nvrmtgp=1`), power cap.
- Keyboard backlight for ASUS, Lenovo, Dell, and MSI laptops (`nmkbl=1`).
- Display audio volume (`nmhdavol=1`).
- DDC/CI monitor control (`nvrmfbddc=1`), surround (several displays as one, `nvfbsurround`), hot-plug polling for cards that send no display-change event (`nvfbhotplugpoll`), keep the frame on screen across mode changes (`nvfbkeepfront=1`).
- Multi-GPU: one card per process (`nvmultigpu=1`).
- Sparse textures, tile shading, vertex amplification, GPU-encoded indirect command buffers, 4:2:2 video textures, one-module function constants.
- Full shutdown of the resource manager at power-off (`nvrmshutdown=full`).
- Driver off on a Resizable BAR card with the firmware screen kept (`nvoffbar=1`).
- H.264 hardware decode in the system decode service on RTX 50 (green video in Safari; opt-in while we test it).

### Security
- A user client's token table grows as needed instead of pinning about 1.8 GB of kernel memory on first use.
- A use-after-free window in the accelerator's page-off wait is closed.
- DisplayPort AUX and EDID writes from user space are range-checked.
- Every file the driver writes under a fixed name is created without following links. Diagnostic switch files in `/tmp` count only when root made them.
- The GPU policy file and the experimental-driver source folder are honoured only when root owns them and nobody else can write them.
- The 1401 Mac app's root actions resolve their package against the app's own pinned list, never from the page.
- Firmware calls added in 2.9 check their own opt-in where they are made.

### Package and licensing
- NVIDIA's GSP firmware is no longer shipped. The installer fetches it from NVIDIA's own driver package (pinned SHA-256), and a 1401 stick carries that package for offline installs.
- The package no longer contains any third-party closed compiler components. Shader decoding uses NullMoth's own out-of-process decoder built from upstream LLVM.
- Every file in the package is listed in `SHA256SUMS`; the installer and the release gate refuse an unlisted file. Every program and library is signed.
- Licence texts and NOTICE credits added for every component and every community idea used. `docs/PROVENANCE.md` says what ships, from where, and under which licence.
- All compiler warnings fixed across kexts, plugin, translator, NVK, and apps, and every build stops if warnings rise.

### 1401 (Mac and Windows apps)
- Arrow Lake: a corrected MADT when firmware lists only x2APIC processors (#252, #64); extra processor devices hidden on HX laptops (#141, #110).
- AMD laptops: ALIB fix built per machine, 0xFF000000 MMIO whitelist, SSDT-PLUG tables off, relocation block when the installer needs it.
- DSDT repair: each deferred Scope is guarded, so macOS no longer drops the whole DSDT on some Lenovo and Dell laptops.
- Coffee Lake-H laptops: the firmware page every reported panic named is reserved (#328, #451).
- Resizable BAR: an installed EFI never resizes the GPU window above 8 GB, and the BIOS guide no longer contradicts itself.
- VMD and unusable internal drives are planned for (BIOS path per maker, reversible Windows preparation, external-drive option) instead of stopping the build.
- Full macOS installer option (verified, resumable download) for PCs where the online Recovery install fails. Finish a new macOS 26 install from Recovery when setup cannot draw (#86).
- Apple ID: every PCI Ethernet controller is marked built-in so it is en0.
- USB map import (your own UTBMap.kext), new serial, own recovery image, and own config.plist options.
- After a macOS update that left the driver parked, the Mac app says so (#484), retries the kernel collection build, and turns the driver back on.
- Updates keep your hidden auxiliary boot entries (#371). Vault is set to Optional (#153).
- Send logs: no more hang on "Waiting for your Mac password" (#369, #373, #525); flicker samples, display traces, WindowServer watchdog samples, and failed shaders are included; a per-frame log line can no longer fill the kernel log (#16).
- Clearer stops in the writer: antivirus removing built files, Windows "Access is denied" on the stick, Apple download failures, installer download errors.
- Stick logs name the board and CPU. The first-login report says whether the accelerator offered its Metal plugin.
- Intel Xe support updated (WhateverXe 0.8.0, 60 GPU ids). Community drivers reviewed against their licences.
- AMD/Intel side: H.264 and HEVC decode through Vulkan video where macOS has no hardware decoder, Mesa 26.3.0-rc3.

### Known limits
- Pre-GTX 16 cards (Maxwell, Pascal, Volta, Kepler) are not supported; the installer says so.
- Experimental items are unproven across cards. Turn on one at a time.
- Cyberpunk 2077 interior lighting on first launch is unchanged from 2.8.

Thanks to WatchAndyTW (DaVinci Resolve viewer shader), backdash756 (YUV 4:2:0 over DisplayPort-to-HDMI, PR #459), GeekAudio (BAR1 placement, EDID overrides), and steve12311 (static samplers, PR #530), and to everyone who sent logs, issues, and pull requests. Donations help keep this going.

## 2.8.1

- Updates no longer fail when GitHub's downloads are down. The Mac app now falls back to a copy of each release on nullmothsystems.com when a GitHub download fails, for both driver updates and its own updates. 1401 for Windows does the same for the driver package it puts on the stick. Every file is checked against the release's SHA-256 list and the NullMoth release signature, wherever it came from, and a file that differs by one byte is refused.
- The driver itself is unchanged from 2.8 (same kernel extensions, Metal plugin and Vulkan driver); only its version number moves so the app and the driver keep the same version.

## 2.8

- NVIDIA 620: the kernel driver now runs NVIDIA's 620.70.06 open kernel modules (was 615.78.08) with their GPU firmware. Two new cards come with it: RTX PRO 5500 Blackwell and RTX Spark N1X (249 device ids in all).
- NVIDIA 620: the CPU mapping hardening from 2.7.2 is carried over to 620's new mapping model. A system-memory mapping is now limited to the length the driver validated, tied to that mapping and its list, and a re-bind or close can no longer leave a mapping behind.
- NVIDIA 620: the display driver leaves the colour format to NVIDIA's modesetting, so a display mode that offers only YCbCr no longer comes up black.
- If /Library is not mounted yet when the driver starts, it loads its GPU firmware from a fallback copy.
- DLSS 4 / 4.5 (optional, RTX 20 series and newer): DLSS Super Resolution runs behind the MetalFX temporal upscaler, so a Mac game that uses MetalFX upscaling gets DLSS on an NVIDIA card. DLSS Frame Generation runs behind the MetalFX frame interpolator and takes its sizes and the game's real motion vectors from the upscaler the game attached. DLSS Ray Reconstruction runs behind the MetalFX denoised upscaler on macOS 26.
- DLSS files: the package carries no NVIDIA DLSS code. With the optional step on, the installer downloads NVIDIA's own files on your Mac, refuses any file whose SHA-256 differs from the pinned one, and compiles the DLSS GPU kernels for your card (about two minutes). Run it with `sudo env NULLMOTH_DLSS=1 ./install.sh`. RTX 20, 30, 40 and 50 series cards are covered. DLSS never runs inside WindowServer, and its data stays in a private per-user folder.
- Metal 4: command queues, command buffers, encoders, argument tables and the Metal 4 compiler work over the driver's Metal 3 objects, and the device reports the Metal 4 GPU family. MetalFX's Metal 4 upscaler and frame interpolator are served by DLSS.
- Games with ray tracing and frame generation no longer run out of video memory and crash: large automatic heaps (256 MB and up) get memory in 64 MB pieces as they are used instead of all at once. A 2 GB heap the game had made held 22 KB of data.
- Freezes in long game sessions are gone: freeing or reusing an image no longer scans every image the app ever made (hash index).
- A texture copy between two size-compatible formats is performed, as Metal allows, instead of being refused.
- Drawing into an attachment whose channel order differs from the pipeline's (BGRA into RGBA) works the way it does on Apple GPUs.
- Resources in a heap stay alive until the GPU work that uses them has finished.
- Less CPU time per draw: parallel render encoders record strided vertex buffers and heaps directly, and a buffer's GPU address is returned without a lock when it is already known.
- Fewer stalls: the Vulkan layer carves command memory from shared 1 MB slabs and reuses it across command pools instead of opening a kernel connection per pool.
- Ray tracing in Cyberpunk 2077: the game offers ray tracing only when the reported working set is above 6145 MB. On a card with at least 7.2 GB of memory the driver answers 6200 MB while ray tracing is available; a smaller card keeps its own answer, so it is never told it holds more than it has.
- Cyberpunk 2077 (ARM apps translation) is told macOS 27 so it offers MetalFX frame generation, which the driver provides on macOS 15 and 26. Measured on an RTX 5060 at 1080p, all ray tracing on, DLSS upscaling and frame generation: 85.84 fps average, 68.18 fps minimum (was a crash, or about 47 fps without ray tracing in 2.7.2). Geekbench 7 Metal on the same card: 116,053.
- Shaders: an atomic on an unindexed local array works, and translation is faster (each shader is parsed once).
- Managed no-copy buffers of every size get a copy in video memory.
- OpenGL: the uniform buffer reads its slot through the handle check.
- If Cyberpunk 2077 had ray tracing or frame generation greyed out or off before, turn Ray Tracing and Frame Generation back on once in its graphics settings: the game remembers its own earlier answer.
- Known issue: some interiors in Cyberpunk 2077 can render too bright on the first launch after a restart. Quit and launch again. A fix is planned for 2.8.1.

## 2.7.2

- Apps built for macOS 26 that read a pipeline's required threadgroup size no longer quit with an "unrecognized selector" error. Compute pipelines report the size they were created with, and a required size also sets the pipeline's maximum threads per threadgroup.
- The depth bounds test works. Before, setting depth bounds on a render encoder did nothing, so pixels that should have been skipped were drawn. Pixels are now skipped when the depth already stored in the depth attachment is outside the bounds, as on Apple GPUs.
- Texture views can be made from a texture view descriptor (macOS 26), with a pixel format, mip levels, slices, and a swizzle.
- Setting a colour attachment map on a Metal 3 render encoder no longer stops the app. As on Apple GPUs, the map has no effect on a Metal 3 pipeline.
- Fragment barycentrics are reported only on GPUs whose Vulkan driver provides them, so an app never builds a pipeline the GPU cannot run. On AMD GCN 3 and 4 the Vulkan driver now uses half-precision arithmetic where the hardware has it.
- The 2.x driver is built for macOS 15 and macOS 26. On any other macOS version it creates no Metal device.
- AMD and Intel GPU driver (test program, opt-in): AMD GPUs no longer stop at start-up after "register mmio size" (a PCI bridge lookup could loop forever). Safe start-up for RDNA 2, 3 and 3.5, GCN 1 to 3, Polaris cards macOS has no driver for, and Vega APUs. AMD GPUs that Apple's own drivers already run are left alone.
- Security: fixed races in the NVIDIA kernel driver that let a logged-in user crash the Mac or corrupt kernel memory by binding, mapping, and closing GPU connections at the same time.
- Security: the display driver no longer publishes kernel addresses where any app can read them.
- Security: GPU profiling and channel priority now need an administrator. They were open to every user.
- Security: a setuid or root process ignores the driver's environment settings, and a release build only loads a library named by one from a root-only folder.

## 2.7.1

- OpenGL apps: setting the same render pipeline again inside an open render pass is skipped, so draw-heavy OpenGL apps spend less CPU per draw.
- ARM apps: the installer keeps /Library/NullMoth readable, so the ARM translator can be reached without the `sudo chmod 711 /Library/NullMoth` workaround.
- Known issue: Cyberpunk 2077 can still render interiors too bright on some launches. Quit and launch the game again.

## 2.7

- ARM apps (opt-in, experimental): an optional translator for Mac apps built only for Apple silicon. It compiles an app's ARM code into Intel (x86-64) code ahead of time, so the app can run on Intel and AMD hackintoshes. Turn it on in 1401 › ARM apps (opt-in); on Windows, tick Also set up ARM apps (opt-in) on a fresh install. Your original app is never changed, and Turn off removes the translator and every translated copy.
- ARM apps works today for command-line tools (lz4, xxhsum, cmake and z3 give byte-identical output to Apple silicon). Apps with windows are experimental; Go, Flutter, Java/Electron and SVE video codecs do not work yet, and games are not supported in 2.7. It needs a CPU with AES instructions and the Xcode Command Line Tools.
- macOS 26 Tahoe has sound. Tahoe ships no HD Audio driver, so PCs on it had no output device at all. The driver package now carries NullMoth's own HD Audio driver and installs it on Tahoe when your PC has an HD Audio controller: onboard Realtek and other codecs (rear and front analog) and NVIDIA HDMI/DisplayPort audio. macOS 15 keeps Apple's own driver and is not touched.
- If Logic Pro, GarageBand, or MainStage says "Selected Driver not found" after updating, open its Settings › Audio and pick your output again. The old device was Apple's, and it no longer exists.
- Kernel panics fixed. The driver kept a saved interrupt state inside a shared lock object, which macOS reported as "element modified after free" and which could end in a panic. The state now stays with the caller, as NVIDIA's code expects.
- Games that run several compute passes at once no longer hit random GPU faults (FAULT_PTE / FAULT_PDE) or show garbage lighting. Concurrent compute work and render passes are now ordered correctly.
- Resources declared with useHeap: and residency sets stay alive until the GPU is done with them. Before, a heap could be freed under work that still used it.
- Freed buffers, images, and views keep their GPU address until the work that was in flight when they died has finished.
- Long sessions no longer run out of GPU connections: the command-pool cache is bounded.
- The memory a game is told it may use leaves a reserve on the card, so big games run out of VRAM less often.
- A shader that uses a heap binding its heap was not created with is refused instead of running into a GPU fault.
- Metal ray tracing: acceleration structures build on the GPU, instance transforms honour the matrix layout the app declares (before, every column-major transform was wrong), builds are thread-safe, and VRAM is checked before a build.
- Bindless argument-buffer heaps carry storage images and texel buffers, so a shader can write a texture it found through a heap.
- 10-bit BGR10A2 textures can be written by compute shaders (HDR and 10-bit output render correctly).
- sRGB images keep their storage use through a compatible UNORM view, so writes to them land.
- A render pipeline that does not match the open render pass restarts the pass with its attachments kept, instead of the draw being dropped.
- Indirect compute dispatches prepare the textures declared with useResource:usage: first.
- Shader translation: make_filled_simdgroup_matrix, barrier scopes, byte-addressed threadgroup memory, pointer phis, device-address arithmetic, and pixel-coordinate sampling now translate correctly.
- Functions that call visible functions translate once their callees are known.
- Application profiles: the driver applies per-application settings and shader fixes for one named application, in that process only, with its own shader cache. Cyberpunk 2077's light clustering now renders correctly at about 40 fps on an RTX 5060.
- GPU compute: convolution kernels use the tensor cores, with a speed gate that keeps Apple's MPS kernel wherever ours is not clearly faster.
- Shader compiler: small per-thread arrays stay in registers, plus better scheduling, conversion, and load handling.
- Compute pipelines skip buffer bounds checks (graphics keep them), and small private buffers and images share VRAM blocks.
- Less CPU per draw and dispatch: binding tables in fixed arrays, fresh system memory is not zeroed twice, and buffers are parked for reuse.
- Diagnostics that cost speed are compiled out of the release build.
- Known issue: Cyberpunk 2077's first launch after a restart can render interiors too bright while the game streams its files in. Quit and launch the game again.

## 2.6.6

- Launchpad and Chrome icons are no longer black. 2.6.5 changed how textures made from an IOSurface with no stated use were set up, and shader writes to them went nowhere (PR #461, thanks Geek).
- Logic Pro no longer crashes when it opens the Dolby Atmos mixer. A texture upload reached the GPU with no image behind it; the copy is now refused, and the log names the texture so the cause can be found.
- QQ: avatars keep their colour (a clear that finished late could wipe a new upload, PR #458, thanks Geek) and SVG toolbar icons draw (the shader translator refused ANGLE shaders with an empty inline-assembly statement, PR #457, thanks GeekAudio).
- Hades menu text draws: the shader translator kept a pointer read through a branch merge (PR #466, thanks mickys).
- Games that ask for rasterization-rate-map coordinates, such as Darkest Dungeon II, get their shaders: the driver reports that it has no rate maps and the translator passes those coordinates through unchanged (PR #469, thanks mickys and Geek).
- A failed buffer-to-texture copy names its format, sizes and region in the log (PR #465, thanks mickys).
- The installer notes when the boot-args have no AMFI argument. Without one, WindowServer refuses the Metal driver and the desktop comes up with no Metal device.
- Tahoe PCs whose integrated GPU drives a screen no longer stop at a black screen with a cursor: a GPU macOS no longer accelerates does not count as the one showing the desktop, so WindowServer starts.
- macOS Sequoia 15.0 to 15.4 can install the driver again. The Vulkan library in 2.6.2 to 2.6.5 was marked as needing 15.5 though nothing in it does.
- Security: the driver package is signed, and the Mac app installs a driver update only with a valid NullMoth signature. An installer rollback no longer reuses a firmware folder another account could have placed in /Users/Shared.

## 2.6.5

- WebGL pages with shadow-casting lights draw their shadows: when a page's shadow helper read its sampler through ANGLE's texture table, the shader translator refused the shader, and a second light's shadow map was read as empty (#449, thanks Luminous418).
- WindowServer does less work per frame: compositor draws no longer rewrite descriptors for the framebuffer-fetch set (PR #439), and command buffers whose completion slot was reused are recognised instead of shutting down the pool (PR #446). Drawables are presented on their own queue, which ends a white-window hang with the Metal HUD on (PR #445). Screen recordings keep their frames in order (PR #438). Thanks GeekAudio (mickys).
- Photo Booth's preview is no longer black (PR #433, thanks daggersinmybackk).
- Vivaldi, Opera and Arc get Metal through ANGLE, found by the libraries the process loads (PR #450, thanks SameerAlSahab).
- Shader translator: depth gather-compare (Civ VI shadows, PR #447), sampler choices across compare chains (PR #448), cube samples through 2D-array views (Stellaris, PR #434), Apple's GL helpers inlined (PR #435). Thanks GeekAudio (mickys).
- Plugin: Apple's ARGB8 texture format for sampling and uploads (Homeworld, PR #440), depth texture types and sizes reported correctly (Northgard, Dome Keeper, PRs #441 and #432), array lengths kept in struct reflection and encoders return their command buffer (Hades, PRs #437 and #436), block-aligned compressed mip copies (Cult of the Lamb, PR #444), uploads ordered after GPU reads (PR #442), and a trace-ID lock conflict removed (Soulstone Survivors, PR #443). Thanks GeekAudio (mickys).

## 2.6.4

- three.js scenes with two or more shadow-casting lights no longer lose their WebGL2 context in Chrome, Brave and other browsers: the shader translator refused a shader's array of samplers (#426, patch by Luminous418). Each sampler in the array now reaches the shader with its own state. Known: WebGL shadow maps still draw the whole shadowed surface dark, with one light or several (it did in 2.6.3 too); that is the next fix.
- Arrays of textures read the right texture: every element past the first read the first one, whether the index was fixed or computed in the shader. Shadow maps, texture atlases and material arrays in games and WebGL pages were affected.
- Machinarium, and other apps whose shaders were built with older Metal tools, draw their scenes: the translator did not recognise a sampler written directly into the shader code, and refused the shader (patch by daggersinmybackk).

## 2.6.3

- Infuse and other players that scale video with Apple's Lanczos filter play again: the shader that filter uses was refused, and the app stopped with "Unable to get MPS kernel lanczosVerticalScale" (#405). Its output now matches a real Mac's pixel for pixel.
- Geekbench's GPU benchmark runs every test, including the machine-learning ones that use depthwise convolution (#377, PR #385, thanks GeekAudio and Geek).
- Unity WebGL games and other web pages whose shaders pass a buffer to a helper function render again (#406). Chrome no longer loses its WebGL2 context on pages that write only to textures (#419, patch by eisda).
- DaVinci Resolve no longer stops at startup on a GTX 1660 Ti: the shader translator read debug notes in Apple's shader code as part of the instructions (PR #418, thanks fayzetwin1).
- llama.cpp gets correct results instead of zeros (#401).
- Dragging windows and copying between apps no longer stalls on cards with a small 256 MB BAR1 window: surfaces keep the memory they were given between copies and are read back directly (#368, #399, patch by mrtzygt). A setting you put in your own block of nvrm610.conf now wins over the shipped value.
- Window dragging no longer stutters, and a crash when a window closed during a copy is fixed (#251, #340, #412). The Dock and Control Center blur is smooth instead of blocky (#363). HiDPI "looks like" sizes appear in Displays (#354). Scrolling in Chromium apps is smoother, and System Settings panes open faster. These come from watchthelight's NvGfx (thanks watchthelight).
- Display rotation in System Settings (#230, #307, #350, #355, PR #398, thanks razvanccr).
- HDMI and DisplayPort audio follows the right display when several are connected, and comes back after a mode change (PR #366, thanks Ersiter).
- A laptop's built-in screen keeps the brightness you set across restarts and power changes (PR #312, thanks Ersiter).
- Activity Monitor shows how busy the NVIDIA GPU is (PR #380, thanks GeekAudio).
- Boards whose firmware gives the GPU no 64-bit window keep BAR1 where the firmware put it, and a BAR1 of 512 MB or more that was not moved can flip (PRs #408 and #409, thanks mischa85).
- Microsoft Edge and other Chromium browsers get Metal through ANGLE by name (PR #404, thanks DoveKi).
- Minecraft shader packs BSL and Complementary work, and OpenGL apps use uniform buffers (PR #343, thanks Dat 'Del4y' Nguyen).
- The shader translator is faster (PR #187, thanks modest-tao).

## 2.6.2

- The same driver as 2.6.0, released with fixes to the 1401 apps for Mac and Windows.

## 2.6.1

- The same driver as 2.6.0, released with the redesigned 1401 apps for Mac and Windows.

## 2.6.0

- An update of the driver takes one restart. macOS shows a notice that the extensions were updated while the installer replaces them, and the installer used to answer it with "allow the extensions, then reboot once more"; the new driver already loads on the first restart (measured: every extension approved, none held back), so on an update it now says one restart is enough. A first install still asks you to allow the extensions once.

## 2.5.5

- Discord videos play again. 2.5.4 stopped registering the hardware video decoder in every sandboxed process, and Discord decodes inside its own sandboxed GPU process, so its videos did not play at all. Only Apple's sandboxed apps (Safari, QuickTime, Preview) now hand decoding to macOS's video decoding service; Chromium and Electron apps decode in their own process as in 2.5.3.
- Remote-desktop apps such as UU Remote show the picture: the hardware H.264 and HEVC encoders marked every keyframe "not a sync frame: false" where Apple's encoders leave the mark out, and apps that look for the mark's absence never found a keyframe on every card generation (#388, #358, thanks a1461750564 and sherves for measuring it). The encoders for the newest cards also load on macOS 15.0 to 15.4 now; they asked for 15.5.
- Screen Sharing and other screen-capture apps show the screen instead of black: a texture made from a buffer could only be viewed as its own format and its sRGB twin, and screen capture views a BGRA surface as RGBA when it scales or converts.
- Brave and Microsoft Edge get Metal through ANGLE the way Chrome does (PR #381, thanks SameerAlSahab; Edge tested by sherves).
- On a card with a small BAR1 window, NVAccel no longer logs every refused allocation: a third of all log lines on an idle desktop (#387, thanks wwwljxw). It logs the first eight and then every 256th with the running count, as the framebuffer does; `debug.nvaccel_vm_refused` keeps the exact total.

## 2.5.4

- Desktops whose only graphics card is the NVIDIA card no longer loop on a black screen when the card's display does not come up: WindowServer used to stop at start with "Failed to create MetalDevice" every ten seconds until the startup guard switched the driver off. It now starts on the firmware's framebuffer, the desktop appears without acceleration, and the first-login report sends the logs that show why the display did not come up.
- Discord gets Metal through ANGLE the way Chrome does (PR #348, thanks lukeitsback).
- Safari, QuickTime, Preview and other sandboxed apps decode H.264 and HEVC through macOS's video decoding service instead of failing inside their sandbox (PR #349, thanks lukeitsback).
- The installer accepts a /Library folder whose access-control list only takes access away, and names any entry that would let another account write there.
- When a kext you added to /Library/Extensions stops macOS from building its kernel collection, the installer names that kext and says how to move it, instead of only "test kernel collection build failed".
- The package carries the licence texts of everything in it (NVIDIA's firmware licence, the open kernel modules' licence and Mesa's), installed to /Library/NullMoth/licenses; the uninstaller removes them.

## 2.5.3

- NVIDIA's driver options given as `nvregdwords=` no longer stop the startup. From 2.5.0 to 2.5.2 any option set this way ended the boot with a kernel panic in the driver; the options now reach NVIDIA's registry, as the 2.5.0 notes describe.
- HDMI and DisplayPort audio, stated precisely: on macOS 15 the driver gives AppleHDA the display's audio link, and the display shows up under Sound > Output. macOS 26 removed AppleHDA, so on macOS 26 this package does not provide display audio by itself.

## 2.5.2

- HDMI and DisplayPort audio: a connected display shows up under Sound > Output with no setup. The driver publishes the display-to-codec link AppleHDA needs, keeps it current through hot-plug and monitor swaps, and lets a machine whose display audio is on another codec pin name it (PR #284, thanks Hi-Jiajun; PR #313, thanks Ersiter).
- Laptops whose NVIDIA bring-up takes longer than 40 seconds keep their desktop: the startup hold waits while the GPU is still coming up, up to 120 seconds (`nvrmholdcap=<seconds>` sets it) (PR #317, thanks watchthelight).
- Machines with several NVIDIA cards can pin the desktop to the card that drives the boot screen, and the choice survives updates (opt-in, see docs/AUTO-PRIMARY-GPU.md; PR #247, thanks is-pan).
- High-refresh displays: `sudo sysctl debug.nvrmfb_flip_latch=2` checks each flip at the next present instead of waiting for it, giving back about half a refresh period per frame (opt-in; #300, thanks xiaoming-crypto).
- The system log is quiet again: the driver logs failed GPU allocations, not every successful one (#242).
- Apps using Vision barcode detection (QQ and others) and Geekbench's Background Blur no longer sit at full CPU for minutes compiling one MPS kernel (#334, #111). That kernel still does not run on the GPU yet.


## 2.5.1

- Apple TV plays video again, and dragging windows no longer kills apps like Telegram: CoreAnimation's extended-range video formats (BGRA10_XR / PBGRAXb and BGR10_XR) are supported; the driver refused them, so video and some window pipelines failed (#309, #280).
- Shader writes to sRGB textures land, encoded as on a real Mac; they were silently dropped, which broke Blender's edit-mode viewport (#321).
- Scaled and HiDPI desktop modes work: a desktop size different from the display's timings is scaled by the GPU's head scaler instead of being refused (PR #273, thanks Leaf-lsgtky and lsCoding666, #221).
- Faster window updates: CPU-drawn surfaces upload from their own pages through the copy engine (PR #296, thanks mickys).
- GPU temperature in iStat and other monitors on cards whose sensor register answers (tested on Ampere; PR #323, thanks GeekAudio).

## 2.5.0

- Built on NVIDIA's 615.78.08 driver (from 610.57.04): NVIDIA's own kernel driver, display code and GSP firmware for every card, with all of NVIDIA's fixes since 610, including the blocky corruption in The Last of Us Part II.
- New cards: NVIDIA T400, T500, T550, T600, T1000 and T1200 (desktop and laptop), and the second RTX 5070 device ID.
- The GPU's identity now comes from the PDI NVIDIA stores in the card's PCIe configuration space, the way NVIDIA's driver reads it; older boards fall back to the previous method.
- NVIDIA's driver options work on macOS: the boot-arg `nvregdwords=Key=Value;Key=Value` is NVIDIA's `NVreg_RegistryDwords`, read by NVIDIA's own parser. `nvregdwords=RmDisableDisplayGlitchPerfLimit=1` is NVIDIA's new lower idle power with several monitors (it can glitch the display briefly when clocks change).
- 12-bit HDMI deep colour: the boot-arg `nvmaxbpc=12` allows it on displays that report it. The default stays at 10 bits, as NVIDIA ships it.

## 2.4.4

- Hardware H.264 and HEVC encode on every GTX 16 card: GTX 1650, 1650 SUPER, 1660, 1660 SUPER and 1660 Ti use the same encoders as RTX 20.
- HEVC encode on GTX 16 and RTX 20 cards keeps going past the second frame; it stopped with an error from frame 2 on.
- Laptops whose screen is on the Intel or AMD GPU offer the NVIDIA Metal device about 8 seconds after startup instead of 60, so apps opened at login see it too.
- WindowServer no longer crashes in the Vulkan driver when a binding holds a handle that cannot be a live object: the slot gets a placeholder and the log names it. Two RTX 3060 machines restarted WindowServer a few seconds after each login on this.
- An app no longer freezes for good when one finished GPU job is missing its completion mark (#322): Terminal and iTerm2 printing fast stopped redrawing and taking input until force-quit.
- Shaders that call functions through a visible or intersection function table load again; they returned nothing since 2.3.6 (PR #318, thanks watchthelight).
- World of Warcraft starts again: since 2.3.6 it showed a black screen and "unable to start up 3D acceleration", and once past that the terrain lighting shader faulted (PR #304, thanks razvanccr).
- Apps built on wgpu (Tern and others) start again: a fragment shader that clears the padding of a local struct failed to translate and the app stopped at launch (#330).

## 2.4.3

- Fix a desktop freeze followed by a kernel panic ("thread_call group 'high' reached max thread cap") a few seconds to a few minutes after logging in (#295). The display driver started a new kernel thread for every vblank and every cursor move while an earlier one was still waiting; each of its callbacks now runs one at a time.
- Metal apps translate a shader they have already seen without hashing it again: the digest kept on the translated text was never reused (PR #294, thanks watchthelight).

## 2.4.2

- Fix the black screen and the startup that stops on the verbose text after updating to 2.4 or 2.4.1. The display driver checks for a part of the display interface that the 2.4 and 2.4.1 core driver was built without, so it refused to start and the screen never moved off the startup text. 2.4.2 builds the core driver with it again; nothing else changes.

## 2.4.1

- Fix a black screen after updating to 2.4. The 2.4 package carried a framebuffer kext built from an outdated copy of its source, missing the display code the earlier releases had; 2.4.1 ships the complete framebuffer with the 2.4 changes.

## 2.4

- Hardware H.264 and HEVC video encode on RTX 20 (Turing) and RTX 30 (Ampere) cards, selected automatically per card; earlier builds used the hardware encoder on RTX 50 only.
- Security hardening: caller values are bounded, each client is serialised, and kernel addresses, registers and firmware stay private.
- macOS 26: the system icons and the glass menus and panels draw correctly again.
- Install from a root-owned copy of the package, with the previous driver kept as an automatic fallback.
- The kernel driver reads the power source (battery or mains) and reports it to the GPU firmware.
- Clear a stale shader cache left by an earlier build, which could show a black screen at login after an update.
- A boot counts as good once the desktop is up.

## 2.3.6

Desktop and windows
- Dragging and scrolling windows: a surface whose video memory had been set aside is put back before its update is
  recorded, so the driver no longer copies the whole window back to system memory on every frame (PR #245, thanks
  HighDelay; #253 measured the same readback on an RTX 5070 Ti at 4K)
- Moving the mouse no longer stalls the compositor: the cursor position is applied on its own thread instead of under
  the system's cursor lock, and OpenGL apps wait for the display's real refresh rate instead of 60 Hz on faster
  panels (thanks pengubow)
- Core Animation passes that read the colour attachment with framebuffer fetch off now read a defined image instead of an
  unbound descriptor, which could put garbage on screen inside WindowServer (PR #270, thanks watchthelight)
- Text and badge masks drawn into A8 targets land in the right lane, and Dock badges show their numbers again (PRs #271
  and #274, thanks watchthelight)

Apps and games
- OpenGL: Minecraft's vertex shaders translate, the draw path no longer allocates per draw, texel-buffer descriptors and
  unchanged bindings are reused, depth bias and per-instance step rates take effect, samplers work inside argument buffers
  (thanks HighDelay)
- Chrome and Chromium use Metal through ANGLE by default, so their GPU process starts; Electron apps stay opt-in with
  NVMTL_ANGLE_METAL=1, and NVMTL_ANGLE_METAL=0 turns it off everywhere (PR #263, thanks Hi-Jiajun)
- Shaders with `[[visible]]` function references that function constants turn off are no longer refused, which lost
  pipelines in the login window, Spotlight, icon services and the Dock
- Metal reports the card's whole video memory as its working set, as a Mac does (8 GB cards said 5.9 GB, 12 GB cards 8.9 GB)

## 2.3.5

Stability
- The login screen no longer stays black for a minute after the display comes up. The driver waited 60 seconds before
  letting the compositor's frames reach the panel, on the assumption that the screen was already showing them another
  way; on macOS 26 it was not, so every boot sat on a black login screen for exactly that minute

## 2.3.4

Pre-release for the early-updates testers; it becomes the general release only after every GPU generation passes the
field gate.

Stability
- Window dragging, Launchpad and games stutter less: each screen update waits at most one refresh period for the
  previous one, instead of a fixed tenth of a second; the wait wakes on the display's own event
- macOS Sequoia screenshots and window captures: the capture ordering fix from 2.3.2 returns, and it now follows what the
  installed kernel driver supports, so a Metal driver and a kernel driver from different versions never mismatch again
- Turing (GTX 16 and RTX 20): the login screen no longer stays black with a cursor when the first frame has not been
  drawn yet; the driver only shows video memory the Metal driver has written
- Turing: the ten-second start wait the installer used to add is now the driver's own default, so a laptop card or a Mac
  whose boot arguments were rewritten gets it too (a value you set yourself still wins)
- Laptops with a hybrid display: the driver no longer copies the boot screen from another card's memory, which could
  stop the Mac during startup. When WhateverGreen is present next to the driver, the installer notes the gfxrst setting it needs
- A Mac reset during the driver's own start-up wait (the ten-second Turing settle, the 100-second wait when the card's
  memory window cannot be moved) no longer counts toward switching the driver off. Two such resets used to leave a
  working Mac on the fallback driver, reported at the next login as "driver loaded: no"
- A GPU that is busy is not a GPU that is gone: the Metal driver keeps waiting for a late frame instead of disabling
  itself for the rest of the process. In WindowServer that disablement meant every later command buffer was refused
  and the session restarted ("Failed to get a MTLCommandBuffer")
- Every kernel driver now carries the package version. A Mac that still runs an older kernel driver after an update
  (the kernel collection was not rebuilt) is named in Send logs and in the "reached the desktop" report instead of
  counting as the new version

Logging (so a report says what happened)
- The kernel driver logs its own version at start
- A full video-memory window logs the first refusals and then every 256th, with one line saying who holds the window
- Spare framebuffer instances (more instances than displays) say so instead of reporting a failure
- A display that stops flipping logs how long the frame had been pending and the flip counters
- Every ten seconds of screen activity, one line per display records the flip rate against the panel rate, missed
  refreshes and skipped frames
- A refused mode set or flip in the kernel names the stage that refused it
- The Metal driver says why it could not begin a command buffer (a lost GPU, a failed allocation), the line
  WindowServer crashes without

## 2.3.3

Stability
- 2.3.2 made some Macs worse: blank or torn windows and a Dock missing its apps on macOS Sequoia, WindowServer
  crashes on some Tahoe desktops. Its display changes (screenshots and the lock screen, the brightness and video-memory
  logging, the Turing flip change) are withdrawn from the package until they pass a staged test with the testers.
  2.3.3 ships the 2.3.1 driver, which has the longest clean record in the field, on both macOS 15 and macOS 26
- macOS Sequoia: installing and updating works again (the 2.3.2 fix is kept: the Metal driver is built for macOS 15)
- After a rollback, the installed version record follows the files that are really installed (kept from 2.3.2)

## 2.3.2

Fixes
- macOS Sequoia: installing or updating to 2.3.0 or 2.3.1 stopped with "runtime payload requires macOS 26.0.0". The
  Metal driver in those packages was built for macOS 26 only; it is built for macOS 15 again, and a release can no
  longer ship anything that needs a newer macOS than 15
- Screenshots, window captures and the lock screen showed a blurred or empty window. macOS reads a window right
  after drawing it, and the driver now finishes the drawing first, as Apple's drivers do
- Send logs now includes how much of the card's video memory window is in use, so a black screen with only a
  cursor can be told apart from a leak
- After an update was rolled back, Send logs still named the new version. The installed version now follows the files
  that are actually installed, so reports say what your Mac is really running
- The Metal driver never hands the GPU a missing texture or sampler; it uses an empty one and logs it (a cause of
  Safari crashes in older versions)
- Laptops with the screen on the NVIDIA GPU: every step of the brightness setup is logged, so brightness that stays
  greyed out can be traced from Send logs

AMD / Intel test program
- A test driver that fails to start no longer panics the Mac: memory still mapped when the start gave up is kept
  until it is unmapped, instead of being freed under the mapping
- Intel 11th and 12th gen graphics (Tiger Lake, Rocket Lake, Alder Lake-S) and DG1 now reach the Intel driver. Two
  drivers list these chips and the device was offered to the wrong one, so neither took it
- When a start fails, its first error lines are kept and reported on the next start, even if the Mac stopped
- The test driver's log names AMD and Intel devices correctly

## 2.3.1

Safer updates
- If an update cannot bring your display up, your Mac no longer stays on a black screen. After two starts in a row
  that never reached the display, the driver turns itself off so macOS still starts, and the driver you had before the
  update is put back automatically with one restart. Nothing stays running once an update has worked
- Releases now also have to pass app checks on the new Metal driver (Terminal text, window capture) and may not do
  worse than the release before

## 2.3.0

Fixes
- Plugging a different monitor into the same port: macOS sees the new monitor (its name, size and modes) instead
  of keeping the one it replaced
- Terminal and other apps that draw text with programmable blending: text no longer comes out missing or garbled
  (GTX 16 and others). Draws that read colour from a pass without every attachment were skipped; they are now drawn,
  and overlapping triangles in one draw read each other's colour in order (thanks pengubow)
- Above 60 Hz: the display and the accelerator woke up once per millisecond to check for a finished flip, which
  users' flicker recordings showed as about 56 flips a second on a 143 Hz panel while windows moved. They now wake on
  the flip itself (the display on macOS 15 and 26, the accelerator on macOS 26)
- When a display's mode set is refused, the driver now tries the mode the firmware is already running before giving
  up, and the log says why the mode was refused (reports of a black screen at login on some RTX 3060 boards)
- Draws the Metal driver had to drop are now in the logs that Send logs collects

AMD / Intel test program
- 1401 can join the AMD and Intel GPU test program (AMD/Intel panel, Join). Testers get the newest signed test build
  of the AMD/Intel driver, and after every restart 1401 sends what the driver did, so a start that hangs or panics
  still reaches us. Leave the program from the same panel at any time

## 2.2.0

This release makes the driver do one thing: drive NVIDIA GPUs. Everything else it used to carry is now its own
product or is gone, which makes the package smaller, leaves less running on your Mac, and leaves less to go wrong.

Leaner
- The package carries the NVIDIA driver only: the AMD/Intel GPU driver, the NPU driver and the audio driver are
  separate products with their own packages and installers (the package drops from about 1 GB)
- The boot logo is gone: the OpenCore logo driver, the boot progress screen and the display driver's code that kept
  the logo on screen. Installing, updating or removing the driver takes an existing logo out of OpenCore
- Three background jobs are gone: a display tracker that streamed the driver's log all the time, a WindowServer
  restart at every boot (a flicker workaround from before the flicker fix in 2.1.0), and a crash-check login item.
  Logs are collected only when you press Send logs. Installing or removing the driver takes out what an earlier
  version left
- The 1401 Mac app moved to the 1401 project; it installs this driver with the package's own installer

Fixes
- A display whose firmware boot timing NVIDIA's display code does not accept (seen on an RTX 3060 at 1920x1080) now
  switches to the validated timing for the same resolution instead of crashing WindowServer at login
- Checksum lists are checked strictly: a malformed line in SHA256SUMS used to be skipped while the check still passed
- install.sh fixes PATH before running anything as root, like uninstall.sh
- Crash reports sent with Send logs keep the library identifiers needed to read them (machine identifiers are still
  removed)

## 2.1.0

Driver
- Each GPU generation (GTX 16, RTX 20, 30, 40 and 50) is now described by the card itself: the driver reads the
  architecture and the newest engine classes from the GPU and publishes them, and the Metal driver picks the video
  decoder and the scan-out model from that instead of a table of device IDs
- Cards with a small BAR1 (Resizable BAR off, or a board that does not offer it): the driver moves BAR1 away from the
  boot screen at its own size, so GTX 16 / Turing cards get the same zero-copy display path as the others. A BAR1 that
  macOS left unassigned is reported instead of failing with no reason
- The desktop no longer waits for the GPU on every frame (#196): each window the compositor draws is marked when the
  GPU finishes it, and the display waits only for that mark
- A BAR1 the firmware already placed large is left as it is, and the old setup comes back if a resize fails
- Gamma tables are applied; HiDPI desktop modes can be turned on with nvfbhidpi
- The installer keeps your own settings block in nvrm610.conf

Metal
- Blender: Eevee renders lit scenes. NVIDIA GPUs cannot write the stencil value from a shader, which Blender's Metal
  backend relies on to sort its lighting; the driver now rebuilds that value by drawing once per stencil bit. Also
  fixed: a light loop that hung the GPU (the first active SIMD lane, and loop values lost when helpers were inlined),
  render passes with no attachments, layered 3D colour targets, framebuffer fetch, samplers held in argument buffers,
  and image atomics in helper functions. Blender's shadow pages no longer crash it
- Indirect compute dispatches read their grid size on the GPU instead of stopping to read it on the CPU
- Hardware video decoders are registered with macOS's decode service (#175)

AMD / Intel test driver
- The log now says which driver started, which PCI drivers registered and which device each one matched, so a GPU
  no driver took can be traced from a user's log

Mac app
- Map my GPU (experimental, opt-in)

## 2.0.4

Mac app
- Prepare this Mac for Tahoe is back: on macOS 15 one button installs or updates the driver (it carries the Tahoe
  driver too), parks it and sets the installer's GPU settings, then opens Software Update. After the update the
  first start sets the driver up for Tahoe and restarts once by itself. Cancel puts everything back, also with a 1401
  stick plugged in next to the internal disk (it changes back the config the preparation changed)
- Intel and AMD laptops and PCs whose own GPU OpenCore switches off (disable-gpu, or -wegnoigpu on Intel) can try the
  AMD / Intel test driver: the app no longer says "no GPU" and stops; turning the test driver on turns that GPU back
  on (also on Core Ultra, where the NPU used to hide it), and turning it off switches it off again exactly as it was

1401 for Windows
- When the stick's disk number is gone at write time, the log now lists the USB disks Windows shows instead

## 2.0.3

Driver
- System sleep and wake (PR #182, thanks danlt150): the GPU's memory is kept across sleep, the PCI setup and
  Resizable BAR are restored on wake, and the display driver does the wake steps macOS expects. Before, the GPU
  lost its state in sleep and the desktop could freeze on wake
- The Metal driver finds a submission's copy buffers once instead of on every check (PR #223, thanks HighDelay)
- The display driver no longer fills the log with the same "hdcs" line many times a second (#216)
- Security (#214): diagnostic sysctls that let any user read physical addresses and memory are gone from normal
  builds (they exist only with the nvrmdiag=1 boot argument, and only root can read them); starting the GPU by
  hand is root-only; the kernel addresses used for debugging are left out of shipped builds

Mac app
- AMD boards (AM4 and AM5) whose OpenCore config rewrites the firmware memory map get DisableVariableWrite, so
  macOS cannot write NVRAM through that map (boards that stopped starting after an install)
- When no NVIDIA card is visible, the app says why: -wegnoegpu or -wegonogpu in boot-args, a disable-gpu property,
  or a laptop BIOS set to integrated graphics only
- Macs with only an AMD or Intel GPU can turn on the experimental AMD / Intel GPU driver; it installs from the
  downloaded driver package, without the NVIDIA driver
- Laptops whose built-in screen is wired to the NVIDIA GPU get an opt-in switch for brightness control

1401 for Windows
- Intel PCs (12th gen and newer) that stop at EB.MM.AKM because no kernel slide fit: rebuilding with the stick
  plugged in reads its startup log and turns on DevirtualiseMmio for the next start
- AMD PCs get the same NVRAM write guard as the Mac app (DisableVariableWrite when the memory map is rewritten)
- A stick whose disk number changes during the write is found again instead of stopping the build; a volume that
  disappears is skipped
- When Apple's download server resets the connection, the stop message says what to try on the network
- When Windows cannot format the stick, its own error is now in the log before the fallback

## 2.0.2

1401 for Windows
- A PC with no network adapter that works in the macOS installer gets its stick written, with a note to connect a
  supported Ethernet or Wi-Fi adapter before installing
- A stick that Windows gives a new disk number just before the erase is found again and written

No changes to the driver or the Mac app since 2.0.0.

## 2.0.1

1401 for Windows
- PCs with an NVIDIA card can build for macOS 26 Tahoe. 2.0.0 offered only macOS 15 for them, so picking
  Tahoe stopped the build

No changes to the driver or the Mac app since 2.0.0.

## 2.0.0

macOS 15 Sequoia and macOS 26 Tahoe.

Security
- Fixes for every finding in the security report by @Mahasvan (#214). Thank you for reporting them to us first.
- The driver's administrator check now reads the caller's real user id; it used to answer yes for everyone
- Copies between NVKMS and a process can no longer reach kernel memory, and the NVKMS entry point is root-only
- First-time GPU bring-up requires root
- A process cannot map memory that belongs to another process
- Unknown client types are refused, the bind call checks its range and always drops a stale mapping, waits on GPU
  events are capped, and one process can no longer fill the client table (slots are kept for the system)
- The kernel-address check refuses to arm on any macOS build it was not made for
- The Mac app verifies a signature on its own updates before unpacking them, runs with the hardened runtime, and
  refuses to run its root scripts from a folder other users can write to

Driver
- GeForce RTX 50 series: compute kernels compiled by NVIDIA's own compiler now run on the card
- Fix the black screen with only a cursor after updating to 1.15 (video memory reserved over the boot screen was handed
  out again), including displays larger than the boot screen's reserved memory, such as 3840x2560 on cards with a
  256 MB memory window
- Fix flicker caused by a reused buffer showing an old frame
- A second monitor keeps its high refresh rates, and panels faster than 240 Hz are paced correctly
- Ultrawide, 4K and HiDPI modes are no longer capped at twice the boot resolution
- Cards with a small memory window: the display's own share is counted, so the desktop stops running out of space;
  a Turing card left at 64 MB is resized to the largest size it offers
- A display connected after startup comes up without a restart (#142, thanks @lsCoding666)
- macOS learns the panel's physical size, so scaling is right instead of assuming 72 dpi (#199, thanks @GeekAudio)
- Laptops with the screen on the Intel GPU: the driver no longer takes the Intel GPU's display slot (#131, #119, thanks
  @TararaDotJoshua), and muxless Turing GPUs get the startup settle they need
- Tahoe: ship the macOS 26 accelerator built from this release (1.15 carried an older one: black screen on Tahoe)
- Fix crashes in Photos and media analysis, in apps that split a command buffer at an event, in Chess, and in apps
  that free Vulkan memory (thanks @Exop63)
- Fix memory running out during Super Resolution and other long machine-learning work
- A texture copied for display stays in step on every submission (thanks @KolliasG7); work is reported as scheduled
  only after IOSurface writes finish (#147, thanks @imyago9); a surface keeps its video memory across page-off (#200,
  thanks @imbrahiam)
- World of Warcraft Classic and other Metal games: cube-map arrays, bounds-checked buffer reads and several shader fixes
  (#171, thanks @razvanccr); Firefox WebRender shaders translate (thanks @advokat11); MSAA sample positions on cards
  without programmable 1x positions (#136, thanks @eisda)
- Faster pipeline builds: built in parallel, one hash per shader module, planner results reused, and one private image
  per IOSurface (#173, #177, #181, #188, #189, thanks @modesttao)
- Chrome, Edge and Electron apps draw on the CPU again by default, which ends the artifacts, stutter and voice-call
  crashes in Discord on several cards; `NVMTL_ANGLE_METAL=1` turns their GPU path on
- Optional asynchronous texture uploads, off by default (`NVMTL_ASYNC_TEX_UPLOAD=1`)
- Multi-GPU display selection workaround documented in docs/MULTI-GPU.md (#197, thanks @is-pan)

Experimental, off unless you turn it on
- AMD and Intel GPU support (NMXGPU) and the NPU driver, for macOS 15 and 26: Setup > "AMD / Intel GPU driver (test)"

Mac app
- Finish a macOS update the update helper never finished, and keep this Mac's own BAR settings afterwards
- "Remove NVIDIA driver" stops with an explanation, instead of failing half-way, when System Integrity Protection is on
- The Remove NVIDIA driver startup entry is always visible, and removing the driver keeps the screen on
- Warn when the Mac starts OpenCore only from the USB stick and the internal disk has none
- Explain a failed config backup on a read-only OpenCore partition, and say which step comes first when Install is
  greyed out
- Send logs copies files before running log queries and includes crash reports under any name

1401 for Windows
- Pick macOS 15 Sequoia or macOS 26 Tahoe before the build; see the 1401 changelog for the full list

Known issues
- Preview not showing pictures and lost window transparency on some macOS 15 setups
- Chrome decodes video on the CPU while its GPU sandbox is on (#175)
- Thunderbolt eGPUs: no display
- Laptops with the screen on the Intel GPU: the built-in screen is not accelerated
- HDMI/DisplayPort audio: the display now reports its audio formats to macOS, but sound over HDMI/DisplayPort is not
  working yet

## 1.15.0

The last release for macOS 15 Sequoia.

Driver
- Fix black screen with only a cursor on GTX 16 and other cards without Resizable BAR (regression in 1.14)
- Fix Unity 6 games hanging on the first frame
- Fix windows and web pages showing old content after a redraw
- Fix high WindowServer CPU and low frame rate at 4K after a few minutes
- Fix slow scrolling (window copies up to 35x faster)
- Fix monitors shown as a 30-inch TV in About This Mac
- Fix 165 Hz mode missing on some monitors (since 1.14.2)
- Retry a display that stays dark after sleep on the next wake
- Fix Chrome, Edge and Electron apps drawing everything on the CPU (no WebGL, slow scrolling); their GPU path is on
  by default again and `NVMTL_ANGLE_METAL=0` turns it off
- Allow Chrome, Edge and Electron apps to use the GPU with their sandbox on
- Fix 5120x1440 and other ultrawide modes missing when the firmware started at a smaller resolution
- Fix green lines in Photos and other VideoToolbox scaling (#179, #180, thanks @modesttao)
- Add T400, T600, T1000 and T-series laptop GPUs (#132, thanks @TararaDotJoshua)

Mac app
- Show download progress in Update driver, which looked stuck at "Downloading the newest driver..."
- Ask for access to USB sticks instead of failing with "no OpenCore config"
- Say when the boot stick is unplugged
- Recover from an interrupted install instead of stopping at "installer guard already exists"
- Download from the NullMoth mirror when GitHub is blocked
- Send logs: always finish, keep the start of each boot, stop re-sending old logs

1401 for Windows
- Fix the build stopping on ACPI tables that declare a method twice (BIOSTAR B650 and similar)

Other
- Grammar fixes in the release notes (#128, #129, thanks @lunar-me)
- Translator test fix (#172, thanks @modesttao)
- Release notes moved into this file; add CONTRIBUTING.md and a pull request template

Known issues
- If Chrome pages show corrupted areas on your card, start it with `NVMTL_ANGLE_METAL=0` and send logs
- Ghost or black areas after windows overlap with a BAR of 4 GB or more (#127)
- Chrome decodes video on the CPU while its GPU sandbox is on: VideoToolbox picks a decoder before the driver loads (#175)
- Thunderbolt eGPUs: no display
- Laptops with the screen on the Intel GPU: the built-in screen is not accelerated
- No HDMI/DisplayPort audio

## 1.14.7
- Stop driver updates from turning the EFI boot logo back on
- Keep the existing OpenCore BAR settings when installing
- Show install, cancel and failure in the updater after the download finishes

## 1.14.6
- Fix Firefox WebGL inside the GPU sandbox
- Turn off the Chromium ANGLE Metal path by default after corruption reports on RTX 30 and 50
- Retry Apple recovery downloads that return HTTP 403

## 1.14.5
- Fix Unity 6 games hanging on the first frame
- Keep Chromium WebGL on the GPU when the sandbox blocks a memory query
- Send logs: give each log query its own time limit

## 1.14.4
- Fix full-screen flicker on machines that copy frames to the screen
- Send logs includes the AMD/Intel test driver

## 1.14.3
- Stop macOS writing to firmware memory on Ryzen 7000/8000/9000 (AM5)

## 1.14.2
- Fix black login window on high refresh rate monitors
- Fix SecurityAgent and Installer crashes on some RTX 40 PCs
- Fix apps quitting on a GPU check (Safari, photo analysis)
- Fix the AMD/Intel test driver firmware download

## 1.14.1
- Fix PCs that stopped starting after 1.14.0
- Fix the boot logo and test driver switches doing nothing

## 1.14.0
- Fix black screen with a cursor about a minute after start-up (#16, #26)
- Fix 4K at 120 Hz and other DSC modes going black (#77)
- Turn the monitor off when the display sleeps (#90)
- Bring a display back after switching inputs (#110)
- Fix black screen after 100 seconds on older Intel boards without Resizable BAR

## 1.13.0
- Fix Turing cards stuck at start-up after updating
- Fix "Remove NVIDIA driver" not removing the driver, or hanging
- Crash reports no longer show crashes from before the update

## 1.12.0
- Use the NVIDIA GPU on laptops whose screen is on the Intel GPU (as a second Metal device)
- Record display state from the first second of each boot for flicker reports
- Fix Live Text crashing in the Vulkan driver

## 1.11.0
- Download Lilu and AMFIPass when they are missing from the EFI
- Fix Firefox crashing at launch (`ipc_control_port_options=0`)
- Fix "STOP back up nvmtl"
- Add USBToolBox when it is missing

## 1.10.0
- Fix AM5 Ryzen PCs stuck at `EB.MM.AKM`
- Drop the DMAR table on Intel Core Ultra
- Reach Apple's recovery server directly when DNS fails

## 1.9.0
- Try one more memory setting on AM5 boards
- Erase stubborn USB sticks with diskpart

## 1.8.0
- Use known-good settings for boards that have booted before
- Fix "Format-Volume: Invalid property" and "WinError 2" when erasing

## 1.7.0
- Pass the board's DSDT to macOS again (was dropped on about 1 in 5 PCs)
- Send logs delivers the flicker capture and OpenCore config

## 1.6.0
- Fix the driver removing itself after login on some boards
- Fix `RmInitAdapter failed` on Ryzen with a custom EFI
- Send logs includes the OpenCore config (serials removed)

## 1.5.0
- Finish the macOS download on networks that cut connections

## 1.4.0
- Clear flicker at login with a compositor restart
- Build on PCs whose ACPI tables crash the disassembler

## 1.3.0
- Fix Send logs freezing the app
- Fix the crash loop on 16 GB RTX 50 cards
- Light up a monitor plugged in after login

## 1.2.0
- Fix "Remove NVIDIA driver" so the driver stays off until removed
- Show the picture with macOS's display driver while ours is off

## 1.1.0
- Fix recycled allocations reaching queued GPU work
- Fail a rejected display request on its own instead of stopping the display

## 1.0.x
First public releases: installer, updater, removal and USB map fixes.
