# f16 张量核 GEMM：访存不重叠的实测与边界（2026-12-15）

> 承接 `NOTES-fp32-ceiling.md`。那份记录的是 fp32 SIMT 版（三段串行、上限 4.61 TF）；
> 本篇记录 f16 `mma.sync.m16n8k8` 版在同一硬件（TU104 / 40 SM / 115 W 墙 ~900 MHz）上的同构现象与可用边界。

## 1. 现象

`void nvk_cublaslt_gemm`（128×128 瓦片 / 512 线程 / 16 warp / 每 warp 32×32 / 32 累加器 /
KTILE 32 / PITCH 40 / 20 KiB 共享）在 `m=1536, n=96120, k=384` 上：

```
kernel 13.19 ms = 计算 6.61 ms + 全局加载 6.66 ms      （8.60 TF）
```

两段**严格相加，零重叠**。同一 kernel 去掉全局加载后 6.61 ms（17.16 TF），
去掉「加载→`st.shared`」这条依赖（加载仍真实执行）后 6.20 ms（18.28 TF）。
即：带宽不是问题，**依赖是问题**；而把依赖的等待窗口从 1 个 k 切片拉长到 2 个切片（双寄存器 bank），
耗时一点没变——说明这段延迟不是「还没到」，而是 warp 在这条链上被整体挡住。

## 2. 为什么不再往 kernel 里投

| 手段 | 结果 |
|---|---|
| 去全场屏障（每切片两次 `bar.sync`） | 13.27 ms，无变化 |
| 占用率 2→1 CTA/SM（`launch_bounds(512,1)`，寄存器放到 128） | 13.10 ms，无变化 |
| 预取深度 1→2 切片（双 bank，独立寄存器） | 13.35 ms，无变化 |
| 缓存修饰 `.cg / .nc / .lu` | 12.74 / 12.90 / 13.48 ms |
| 双缓冲 smem（KTILE 32 × 2 = 40 KiB） | 不可行：静态共享上限约 32 KiB，36.9 KiB 直接 GPU fault，`NVK_CUDA_SHARED_OPTIN=49152` 无效 |
| `cp.async` 异步拷贝 | sm_75 不存在（sm_80 起） |
| KTILE 64 | 36.9 KiB 崩；小共享版 2.58 TF（bank 冲突） |
| 128×64 / 256 线程几何 | 须与宿主 `CUBLASLT_GEMM_HMMA_BLOCK` 同步，否则启动失败；且 3 CTA/SM 无收益 |

结论：**能做的结构性流水都被平台封死**，kernel 侧只剩「减少每 FLOP 的字节数」。

## 3. 减字节的实测账

每 FLOP 的加载字节 = (tile_m + tile_n) × k × 2 / (2 × tile_m × tile_n × k) = (tile_m+tile_n)/(tile_m×tile_n)

| 瓦片 | B/FLOP | 头形状实测 | 备注 |
|---|---|---|---|
| 128×128 / 512 线程 | 0.0156 | 13.19 ms / 8.60 TF | 现行基线 |
| 256×128 / 1024 线程（B 只由一半线程搬） | 0.0117 | **12.15 ms / 9.33 TF** | 大 n +9%；`1536×1602×1536` 反而 13.29→9.68 TF（−27%，波次尾部变差） |
| 256×256 / 1024 线程 | 0.0078 | 未做 | 64 累加器/线程，寄存器超限 |

因此正确用法是**按 n 分派**：n 很大走 256×128，其余保持 128×128。

## 4. 复现方式

```sh
cd ~/nvidia-macos/02-CUDA用户态包/driver-repo/cuda/kernels/cublaslt

# 基线
HMMA_VARIANT=wide python3 gen_hmma_reg.py
SM=75 ./build_ptx.sh && SM=75 ./build_cubin.sh \
  "$HOME/nvidia-macos/cuda-userland/sdk/bin/ptxjit" \
  "$HOME/Library/Caches/GeekAudio/NVK-CUDA/nvJitLink-12.9.86/libnvJitLink.so.12" \
  gemm.sm_75.cubin gemm.sm_75.ptx

# 对照版本（诊断开关，数值不可信只看耗时）
HMMA_VARIANT=sc0  HMMA_SC0=1     python3 gen_hmma_reg.py   # 加载保活、不喂 st.shared
HMMA_VARIANT=pf2  HMMA_PF2=1     python3 gen_hmma_reg.py   # 预取距离 2
HMMA_VARIANT=big                 python3 gen_hmma_reg.py   # 256×128（需同步改宿主常量）
HMMA_VARIANT=wide HMMA_LOADOP=.cg python3 gen_hmma_reg.py

# 部署（四处同轮）+ 微基准
cp gemm.sm_75.cubin ../../targets/sm_75/share/nvk-cuda/kernels/cublaslt/
cd ~/Desktop/MSST-GUI-1.3.0-macOS && ./MSST-Python -u \
  ~/nvidia-macos/02-CUDA用户态包/driver-repo/cuda/kernels/probes/bench_lt_f16.py
```

## 5. 判定标准（沿用用户口径）

微基准只作过程指标：`bench_lt_f16.py` 六个形状里 `1536×96120×384` 贴近线上主力；
**验收一律看 MSST 端到端**（`Elapsed time: X seconds.` + `[mon] peak VRAM`），
每改一版必须给「改前/改后：总时长、是否 30 s 到顶速、有无衰减、显存峰值」四项对比。