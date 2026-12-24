# CUDA 用户态 GESVDJ 收敛与 full_matrices 修复（2026-12-24）

## 问题

PyTorch 2.16 的 `torch.linalg.svd` 在 SM75/NVK 上对 64x64 与 256x128 的 gesvdj
用例出现 GPU 30 秒等待超时（`VK_TIMEOUT (2)`），随后 Vulkan context 被隔离。
原 2.8 基线也能复现。驱动自带 `cusolver_gesvdj_gpu` 只覆盖 3x2 小矩阵，未暴露该问题。

## 根因

1. **停止阈值低于 float 舍入噪声**：PyTorch 对 float32 传入
   `tolerance = FLT_EPSILON`（1.19e-7），`gesvdj.cu` 直接用它除以 `sqrt(k-1)`
   作为每个 column pair 的遍历提前退出条件。48x48 起 pair 相对残差已无法降到
   该阈值，导致 `sweep_changed` 每轮都为真，400 个 sweep 全部跑满；64x64 与
   256x128 因此超过 30s 等待上限。
2. **full_matrices 补正交基扫描过慢**：`gesvdj_seed_column` 每个补列都从 `e_0`
   重新尝试，前面已经验证过会被已有基表示的坐标反复重算，在 256x128 full
   场景退化为 tid0 单线程的近似 O(rows^3 * cols) 工作，也会拖过 30s。

## 修改

文件：`cuda/kernels/cusolver/gesvdj.cu`

- 停止 tolerance 加 8 ulp 精度下限：`max(p.tolerance, 8 * eps)`（float 约
  9.54e-7；double 约 1.78e-15）。`info` 仍由真实 residual 是否
  `<= tolerance * norm` 决定，但这里的 tolerance 是加下限后的值：float 调用方
  请求比 8 ulp 更紧的阈值时，实际收敛判据就是 8 ulp。
- `gesvdj_seed_column` 从与目标列对应的坐标 `(column + offset) % rows` 开始
  尝试，冲突时再顺序回退；保持任意矩阵下的正确性，但典型 full_matrices 补齐
  只需每个补列一次投影。
- 重新生成 `gesvdj.sm_75.{ptx,cubin}` 与 `gesvdj.sm_86.cubin`，重编
  `cuda/build-sm75/libcusolver_nvk.dylib`，ad-hoc 签名后同步到
  `targets/sm_75/lib/libcusolver_nvk.dylib` 与
  `targets/sm_75/share/nvk-cuda/kernels/cusolver/gesvdj.sm_75.cubin`。

## 产物 SHA256

- `targets/sm_75/lib/libcusolver_nvk.dylib`:
  `d6b08605b110643aaf7c6dcbf17dc7d207b2c65828c5b804cc1a463145c2a537`
- `targets/sm_75/share/nvk-cuda/kernels/cusolver/gesvdj.sm_75.cubin`:
  `3b01ed16e0382903831fa262e4cff5d28be0d2f3bbe25b00bfe4504e59572aae`

## 验证

- `make OUT=build-sm75 KERNEL_SM=75 test-cusolver-gesvdj`：S/D/C/Z 与 batched
  共 16 项全 PASS，residual 分别为 3.230e-08 / 2.120e-16 / 2.620e-07 / 1.781e-16。
- PyTorch 2.16：`svd_gesvdj_64x64_reduced` PASS（`|ds|=1.05e-05 |dA|=5.30e-06`），
  `svd_gesvdj_256x128_full` PASS（`|ds|=2.10e-05 |dA|=8.82e-06`），耗时约 3.5s / 5.1s（含进程启动）。
- `targets/sm_75/verify.sh`：通过。
- 未修改 CUDA/驱动发行版本号。
