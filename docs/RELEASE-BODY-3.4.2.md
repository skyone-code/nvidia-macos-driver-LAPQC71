v3.4.2 · 2026-12-11

LAPQC71 NVIDIA Driver
新增
- Turing（RTX 20 系）视频硬解硬编补齐：VP9 解码与 H.264/HEVC 编码，编解码库在 Turing 上自动启用，TU104 实测出流
- 一键安装首次自带 CUDA 用户态：13 个库装到 ~/nvk-cuda/sm75，装完即可编译运行 CUDA 程序（3.2.1 不含 CUDA）
- rmmsgctl 故障诊断开关：运行时开或关 GPU fault 日志，立即生效不用重启
- NMTrust：系统代码签名保持开启也能加载驱动，不再要求全局关 AMFI
- 上游 3.2-3.4 老卡实验套件并入：AMD RDNA2/3 独显、RDNA2/Vega 集显、GCN、Kepler、Intel HD 4000 等
修复
- boost 模式为 apps 时 GPU 空闲不降档：面板常亮约 12 W，现已正常降档
- 信息等加载大量 ObjC 类的应用启动即崩（Metal 插件类检查方式修正）
- OBS 录制报 RM 0x51 失败（编码器显存余量）；Geekbench Metal 提升 22.6%
- 显示栈修复移植：180° 旋转、热插拔顺序、VRAM 记账、DDC/I2C 接口 ID
更新
- 安装器 boot-args 直写 OpenCore config.plist 并校验；NMTrust 路由时主动摘除 AMFI 参数，卸载对称还原
- 全部组件统一版本 3.4.2 并重新签名
- AI 加装与驱动解耦：驱动包不再内嵌 llama，改由单独的 Hackintosh-cuda 包提供

Hackintosh-cuda
新增
- 本包首次独立发布：13 个 CUDA 库的 Turing 全量用户态，94 个内核按 sm_75 全部补齐，本机 GPU 实跑测试全过
- llama.cpp 全套随包：四件工具加 CUDA 后端一键安装，Qwen3-8B 全部层上 GPU，提示处理 810 t/s、生成 33 t/s
修复
- cublasLt 批量矩阵乘与 cufft 三维变换卡死（共享内存中转，不再溢出 .local）
- NVVM/NVRTC 编译输出异常时回退 clang 代码生成
更新
- 包内补齐 LICENSE、NOTICE 与 SHA256SUMS 校验清单
- llama 侧修复 sm_75 上 flash-attention 挂死内核的问题

安装驱动需管理员权限，装完重建内核缓存并重启；AI 包在 release 页单独下载安装
