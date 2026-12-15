# fp32 GEMM 调优记录与天花板结论（2026-12-14）

## 已测数据（1101x1024x1024 addmm，TU104 sm_75 40SM @1130MHz）

| 版本 | 时间 | TFLOPS | 备注 |
|---|---|---|---|
| v0 64x64/4x4 | 1.857 ms | 1.24 | 原始，ld.shared 未向量化 |
| v2 128x128/8x8/v4 | 1.043 ms | 2.21 | 当前基线（best 1.001/2.31） |
| v3 staging 外提 | 崩溃 | — | GPU fault，非法寻址，已回滚 |
| v2 + 编译器 fence | 1.044 ms | 2.21 | 无变化 → 加载未被下沉 |
| v2 + ld.global.nc | 1.100 ms | 2.11 | 变慢，已撤回 |
| 纯 FFMA（无 smem/无 global） | 0.501 ms | 4.61 | **FMA 独占上限，78% 峰值** |
| no_global（保 smem 读写） | 0.779 ms | — | smem 侧 ≈ 0.28ms |
| no_smem_read（保 global+staging） | 0.855 ms | — | global 侧 ≈ 0.26ms |

## 结论

1. 完整 kernel 1.043 = 0.501 FMA + 0.264 global + 0.278 smem，三段完全串行，没有重叠。
2. 纯 FFMA 4.61 TFLOPS 是这张卡在这个 kernel 形态下的绝对上限。要打 4.0–4.6 TFLOPS（Linux cuBLAS 0.5ms 水平），等于要求「访存开销为 0，且 FMA 达 90–100% 的 FMA-only 上限」——本 kernel 家族做不到，tuning 也到不了。
3. v3 外提、编译器 fence、read-only 加载三条路均已实测无效或有害，不再重试。
4. sm_75 无 cp.async（sm_80+），多级软流水只能靠寄存器预取，寄存器预算已满（64 acc + 16 staging + 双缓冲），fp32 SIMT 这条路到此为止。

## 下一步（待确认）

转 fp16 张量核心 `mma.sync.aligned.m16n8k8` + fp32 累加，目标 15–20 TFLOPS、单帧 400–600ms。
前置风险：NVK/Vulkan 后端 + ptxjit 是否真正支持 sm_75 的 mma.sync 尚未验证，先做 30 分钟 smoke test（一个最小 mma kernel 跑通并核对数值）再动大改。

## 回滚

`versions/v2-128x128-8x8/` 为可用基线，回滚=`cp` 回 gen_tiled.py + `./build_variant.sh`（自动同步两个 runtime）。
