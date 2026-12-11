v3.4.2 · 2026-12-11

LAPQC71 NVIDIA Driver
新增
- Turing（RTX 20 系）VP9 硬解补齐，浏览器看 VP9 视频走 GPU
- 一键安装自带 CUDA 用户态，装完即可用，无需单独下载
- 可选 AI 加装包（Hackintosh-cuda-v3.4.2-sm75.zip，release 页单独下载）：llama.cpp 四件工具加 CUDA 后端
- rmmsgctl 故障诊断开关：运行时开或关 GPU fault 日志，立即生效不用重启

修复
- boost 模式为 apps 时 GPU 空闲不降档：GPU 常驻高功耗、屏幕不自动熄灭

更新
- NVK 按完整 3.1 补丁链重编，Mesa 升至 26.3.1

Hackintosh-cuda
新增
- Turing 全量 CUDA 用户态：cuSOLVER / cuDNN / cuSPARSE / cuFFT / cuRAND 等全部库内核补齐，本机 GPU 实跑测试全过

修复
- 加载约 5 GB 以上大模型时文件映射数值误判导致上传失败
- cublasLt 批量矩阵乘与 cufft 三维变换在部分配置下卡死

更新
- CUDA 用户态全部按 sm_75 重新生成，全部冒烟测试通过

安装需管理员权限，装完重建内核缓存并重启；重启后先确认桌面正常再接外接屏
