# fp32 GEMM：这轮把「为什么到不了 Linux 水平」钉死了（2026-12-14 第三轮）

基线：128×128 / 8×8 / v4，1101×1024×1024 = **1.017ms / 2.27 TFLOPS**，数值 1.57e-06 通过。

## 本轮六组对照实验（全部实测）

| 实验 | 改了什么 | 时间 | 结论 |
|---|---|---|---|
| `smem_bcast` | 整 warp 读同一 16B，事务降 4 倍 | 0.871 | LDS 事务成本 = **0.143ms** |
| `smem_scalar` | 4 条 v4 → 16 条标量 LDS | 1.558 | v4 是真单指令，且**必须保留** |
| `indep` | 保留全部 LDS，FMA 改用常量，断依赖 | 1.009 | **与 1.017 无差 → 不是停顿/延迟，是纯发射成本** |
| `softfma` | FMA 去掉 volatile 改普通 C 表达式 | 1.017 | **cubin 与 v2 字节相同（sha e872aa5f）** |
| 128×256 / 8×16 / 1 block·SM | 累加器 64→128 | 1.597 | 占用率损失压倒访存收益，**否** |

## 成本拆分（1101 形状，全部串行、零重叠）

```
0.501  FMA          = 78% 峰值，恰好等于 Linux cuBLAS 的 0.50ms
0.190  LDS（32 条 v4 / stage / thread）
0.235  LDG（8 条 / stage / thread；其中仅 0.086 是 DRAM 流量）
0.050  STS
≈ 1.02
```

**每 stage 每线程 48 条访存指令配 512 条 FMA。** 折算单指令代价：FMA 约 7.6ns，访存约 83ns，即**一条访存指令 ≈ 11 条 FMA**；原生驱动上这个比值是 1–2。

## 三条硬结论

1. **不是延迟问题。** `indep` 把 FMA 与 LDS 解耦，时间不变；`dram_bcast`（DRAM 流量归零）只省 0.086。说明既不是等数据，也不是等内存，而是**指令发射本身**贵。
2. **不是我们的 PTX 调度问题。** `softfma` 产出的 cubin 与基线逐字节相同。clang 这一侧已经没有可调空间。
3. **不是分块方案问题。** 8×8 / 128×128 / 2 block·SM 就是 cuBLAS SGEMM 在 Turing 上的标准配置；加大到 8×16 反而因为掉到 1 block/SM 而慢 57%。

## 天花板推演

- 把 LDG 全换成 128 位全局加载（当前 `ld.global.v4.f32` 在这条栈上直接崩，即使放开到 255 寄存器）→ 省约 0.15ms
- 8×16 省下的 LDS（0.05ms）拿不到，因为占用率代价更大
- 二者都成立的乐观值：**0.81ms / 2.85 TFLOPS**

**要 4.6 TFLOPS，必须让 0.5ms 访存完全藏到 0.5ms FMA 之下。这个后端的每个访存指令贵 11 倍且不可重叠，所以 fp32 在本栈的上限是 ~2.8–3.0 TFLOPS，不是 4.6。**

## 真正能拿到 Linux 水平的两条路

1. **修后端的访存 lowering**（我们自己的代码，`nvidia-macos/cuda-userland` 那一侧）。目标是把 ld.global.v4 修好 + 把访存单指令成本从 11× 压到 2×。这一项做到，4.6 就自然出现，不需要改 kernel。
2. **换维度到 fp16 tensor core**（15–20 TF，是 Linux fp32 的 3–4 倍）。用户当前要求先专注 fp32，故暂缓。

## 已排除（勿重试）

v3 地址外提（崩）、编译器 fence（被丢弃，cubin 相同）、ld.global.nc（更慢）、去 barrier（无收益）、smem kk+1 预读（无收益）、1 block/SM（更慢）、非满 sector 映射（慢 70%）、标量 LDS（慢 54%）、128×256/8×16（慢 57%）。

## 回滚

`versions/v2-128x128-8x8/`；回滚 = cp 回 gen_tiled.py + `./build_variant.sh` + host tile 常量 128/128 + 重编 dylib。
---

# 第四轮（2026-12-14 晚）：先证伪三条假设，再定位真正的墙

## 0. 先纠正一处架构认知错误

之前 NOTES 把「访存单指令贵」归因于 `nvidia-macos/cuda-userland` 那侧的
「PTX -> SPIR-V 文本 lowering」。实际链路查清了：

    clang -emit-llvm -> llc(nvptx) -> PTX
      -> ptxjit --link（真 libnvJitLink 12.9.86，ptxas 出的是**真 SASS**）
      -> ELF cubin（.text.nvk_cublaslt_gemm_tiled 里是 .nv.merc SASS）
      -> backend.c: `vkCreateCuModuleNVX`（VK_NVX_binary_import）
      -> nvk fork 的 cubin linker 直接吃 SASS 跑在真 TU104 上

证据：`cubin_entries.c` 注释 "NVK imports SASS"，以及 `cuda_vk_module_create`
里 `VkCuModuleCreateInfoNVX{dataSize,pData=cubin}`。所以**没有**一个「把
ld.global 翻译成很多条指令」的文本层可改；`ld.global.v4` 崩在**装载/执行**，
不是在翻译。

## 1. 三条假设全部实测证伪（今天做的）

| 假设 | 实验 | 结果 |
|---|---|---|
| 类型分发（f32/f16/bf16）把循环体复制三份，代码膨胀 | `NVK_TILED_F32=1` 把 `params.a_type` 烤成字面量 | `.text` 只从 159488B 降到 155520B（-2.5%），**不是主因** |
| 代码太大（9968 条静态指令 / 159KB）导致 I-cache 打爆 | 按基本块统计 PTX | 热循环只有 ~270 条，9600 条是 **epilogue**（64 个输出的 64 位地址 + 边界判断 + 类型分发），每 block 只执行一次。**不是主因** |
| 每个 slot 的 64 位地址重算 + `? :` 守卫分支太贵 | v3：指针提到循环外、边界改 selp、循环内只留「加步长+LDG」 | **1.095ms，比 v2 的 1.027 慢 6%**，假设反向 |
| 预取深度不够，DRAM 延迟没藏到 FMA 底下 | `NVK_TILED_STAGES=3`（预取提前 2 个 stage，smem 25.3KB，仍 2 block/SM） | **1.039ms，无收益**，延迟假设也排除 |

v3 与 3 级流水都已留开关（`NVK_TILED_STAGES`，默认 2；v3 生成器全文在
/tmp 有备份），默认配置仍是 v2 = 1.026ms / 2.25 TFLOPS，数值误差 1.4e-06。

## 2. 成本模型收敛到一个数字：每条访存指令 ≈ 11 个 FMA 槽

每个 stage 每线程的非 FMA 访存指令数是 48（8 LDG + 8 STS + 32 LDS.v4），
对应 512 条 FFMA。实测：

- 纯 FFMA          0.501ms（= 512 条 FFMA 的时间，78% 峰值）
- no_global        0.779ms
- 完整 v2          1.017ms

差额 0.516ms 换算成 FMA 槽 = 0.516/0.501 × 512 = **527 槽**。
48 × 11 = 528。两者对上了：**在这条栈上，一条访存指令固定吃掉约 11 个
FMA 槽**，与它搬多少字节、有没有分支、预取多远都无关。

- 反过来算 DRAM：128x128 分块下 A 被读 8 次、B 被读 9 次，总搬运 72MB
  （最小 8.5MB），72MB / 0.238ms = 302 GB/s ≈ 实测峰值 360 的 84%。
  但 `dram_bcast` 把流量打掉只省 0.086ms，说明**只有 0.086 是带宽，
  其余 0.15 是纯发射成本**。
- 带宽上算下来这个 GEMM 只需要 186 GB/s（0.031 B/FLOP），远低于 360。
  所以**不是带宽墙**。

## 3. 由此得到的两条硬结论

1. **靠 kernel 分块/流水/地址优化碰不到 4.6 TFLOPS。** 在 8x8 寄存器分块
   下，每 512 条 FFMA 必然配 48 条访存（这是 64 个累加器的寄存器上限决定
   的，8 级更宽的 8x16 会因 128 个累加器掉到 1 block/SM，已实测慢 57%）。
   48 x 11 = 528 槽，正好等于 FMA 本身。所以天花板是 0.5 + 0.5 = 1.0ms。
   **当前 1.026ms 已经贴着这个模型的天花板在跑。**
2. **唯一能动的量是那个 11。** 它落在 nvk 的 SASS 导入执行路径上：同样是
   一条 warp 级访存（128B/warp、完全合并、16 warps 在飞），原生 Turing 应该
   是 1~2 个 issue 槽，这里是 11。

## 4. 下一步（按性价比排序）

1. 用微基准把「11」单独量出来：一个只做 N 条 LDG、不做任何 FMA 的 kernel，
   在同样 2 block/SM、16 warps 下量 cycles/instruction。若也是 ~11，就确证
   是栈的问题而不是我们 kernel 的问题，然后去 nvk 的 compute dispatch
   （SASS 导入那条路）查 smem/LSU 配置与每个 compute pass 的 barrier 处理。
2. 若「11」压不下去，只剩换算法：fp16 + mma.sync.m16n8k8（用户已明确
   否决，暂不做）。

## 第五轮（2026-12-14 深夜）：计时口径纠正 + 瓶颈彻底定位

### 0. 推翻上一轮的前提：bench 的 batch=20 把 sync 摊进了每次迭代
`bench_gemm.py` 每 20 次 launch 才 sync 一次，而那一次 `cudaDeviceSynchronize`
在这套驱动上极贵。把 batch 参数化（`BENCH_BATCH`）后同一形状：

| 口径 | 1101x1024x1024 | 256x256x64（近似零计算） |
|---|---|---|
| batch=20（旧口径，历史所有数字都是这个） | 1.013 ms | 0.249 ms |
| batch=200（干净） | 0.914 ms | 0.231 ms |

小 kernel 无论 batch 多少都是 ~0.23ms，说明这部分不是 sync 而是真实固定成本；
大 GEMM 的 0.1ms 差额才是 sync。**上一轮"每条 LDG 值 30ns/每条 LDS 值 5ns"的
全部推导都建立在 batch=20 的污染数据上，作废。**

主机侧本身很便宜：`acctaddmm` 纯提交 0.021ms/call，`cuMemGetAddressRange` 2µs，
裸 `cuLaunchKernel`+sync 0.025ms。所以 0.23ms 固定成本在 GPU 侧，且与 grid/k 无关
（4 block 0.249ms，64 block 0.284ms）。

### 1. 干净口径下的分解——访存全部无关
`BENCH_BATCH=200`，1101x1024x1024：

| 变体 | best | 相对 baseline |
|---|---|---|
| baseline | 0.948 ms | — |
| `DIAG=no_global`（去掉全部 8 条 LDG） | 0.926 ms | **-0.022** |
| `DIAG=no_smem_read`（去掉全部 32 条 LDS） | 0.939 ms | **-0.009** |
| `DIAG=no_barrier` | 0.940 ms | -0.008 |
| `DIAG=smem_bcast`（LDS 变广播） | 0.856 ms | -0.092 |
| `DIAG=dram_bcast` | 1.006 ms | +0.058（更慢） |

**去掉全部访存只省 2%。** 上一轮 48×11≈527 槽的成本模型彻底错误。

### 2. 各部件单独隔离测量（本轮新增探针）
| 探针 | 结果 | 说明 |
|---|---|---|
| `probe_fma2` / `pf_acc`（纯 FFMA，8/32/64 个活跃累加器） | **9.26 / 9.32 / 9.50 TFLOPS** | 64 累加器只用 68 regs，累加器数量完全不影响吞吐 |
| `pf_smem`（只做 LDS.v4，GEMM 同款 stride-8 模式） | **3827 GB/s = 0.17 warp-LDS/cycle/SM** | 理想 0.25，约 66% |
| `probe_width` v1/v2/v4（64MB 流式读） | **403 / 406 / 410 GB/s** | 三种宽度一致，**`ld.global.v4` 合法，不 fault** |
| 同上，1/2/4/8/64 MB 缓冲 | 672 / 690 / 701 / 541 / 403 GB/s | L2 只比 DRAM 快 1.7 倍（真 Turing 应 3-5 倍） |
| `pf_attrs` 读 kernel 属性 | regs=128, local=0 B, smem=16896 B | 正好顶到 launch_bounds(256,2) 上限，无 spill |

### 3. 加性模型（本轮结论）
1.21G FMA / 9.5 TF = 0.46ms；1.21GB smem / 3827 GB/s = 0.32ms；72MB / 405 GB/s = 0.18ms。
**0.46 + 0.32 + 0.18 ≈ 0.96ms ≈ 实测 0.95ms。** 三者在这套栈上完全不重叠，
是相加关系而不是取最大值。这是平台性质，不是本 kernel 的写法问题。

### 4. 旁证：PyTorch 自带的 fp32 GEMM 也一样
`torch.mm`（tinyblas，与自研 cublasLt 完全无关的实现）：
1101x1024x1024 **1.204ms / 1.92 TF**；1024³ 1.105ms / 1.94 TF；2048³ 8.322ms / 2.06 TF。
自研 tiled 2.30-2.44 TF，**已经比平台自带 fp32 GEMM 快约 20%**。

### 5. 本轮被实测否决的方案
- **128 位全局读（`NVK_TILED_WIDE=1`）**：1.616ms，慢 58%。原因：KTILE=8 时每行只有
  8 个 float，warp 的 32 线程各取 4 个必然摊到 16 行 → 每条指令 16 个 sector、跨 16 个
  4KB 页；旧标量路径一条指令 4 个 sector 且行内连续。指令省 4 倍但 sector 一个没省、
  局部性更差。要让它成立必须先把 KTILE 提到 ≥32，而那样 smem 会超过 64KB 掉到 1 block/SM。
- **LDS 去掉 `volatile`**：生成的 PTX/cubin **逐字节相同**（`1247cfe8…`），零收益。
- **寄存器级双缓冲预读（`NVK_TILED_LDSPIPE=1`）**：0.976 vs 1.002，重复 3 次两者都在
  0.868-1.010 之间抖动，属噪声，不部署。
- **`NVK_CMDMEM_RECYCLE=1` / 大 slab**：对固定成本无影响。

### 6. 两条硬结论
1. **fp32 在这套栈上的天花板约 2.6-2.7 TFLOPS（0.88-0.95ms）**，因为
   "FMA + smem + DRAM 三者相加"这一平台性质，而 8x8 分块下每 FMA 固定要 1 字节 smem。
   要再降只能降字节/FMA，但 8x16 需要 128 个累加器 → 掉到 1 block/SM（实测 1.597ms）。
2. **Linux 的 4.0-4.6 TFLOPS 在本栈上靠 fp32 不可达**，不是 tiling/指令选择问题：
   PyTorch 自带 GEMM 同样只能到 1.9-2.1，纯 FFMA 却能到 9.5。差距 100% 来自
   smem/FMA/DRAM 不重叠 + L2 只有 DRAM 1.7 倍带宽。

### 7. 下一步（待拍板）
- A. 想真正到 Linux 水平：只能走 tensor core（`mma.sync.m16n8k8` + fp32 累加），
  这正是交接文档第二步，代价是 GEMM 输入降 fp16、相对误差 ~1e-3。用户此前明确要求
  先榨 fp32，故本轮未动。
- B. 继续 fp32 的剩余空间：把 RT/CT 形状做完整扫描（改形状要同步改主机侧 tiled 分支
  硬编码的 256 线程，每次需重编 dylib），预计最多再拿 5-10%，到 0.85ms 左右。
- C. 端到端验收（`~/Desktop/MSST-GUI-1.3.0-macOS/input` 里的 mp3，30 秒内到顶速且
  it/s 不回落）本轮仍未做。

## 第六轮（2026-12-14 傍晚）：真正的常数成本是「代码体积」，epilogue 重写 −17%

### 0. 上一轮"每次 launch 有 0.23ms GPU 固定成本"是错的，但错得有价值
空 kernel：grid=1/4/64/640 都是 **4.0–5.5 µs**；加 16896B smem 7.5 µs；
加 192B 参数块 5.9 µs。**启动本身几乎免费。**

真正的常数成本：**这套栈上每次 dispatch 都要把整个 kernel 的 .text 重抓一遍。**
证据（执行路径完全相同、只改代码体积的人造探针）：

| cubin .text | 每次 dispatch |
|---|---|
| 5 KB | 8.1 µs |
| 41 KB | 13.7 µs |
| 156 KB | 57.8 µs |
| 617 KB | 213.6 µs |

同一 cubin 内对照更干净：`.text.nvk_cublaslt_gemm` 5.4 KB → 10.1 µs；
`.text.nvk_cublaslt_gemm_tiled` 155.8 KB → 195 µs。
折算约 0.34–1.3 µs/KB（≈1 GB/s 量级）——真卡上代码在 VRAM+L2 里，这步是零成本。

### 1. 我们的 tiled kernel 为什么有 155 KB
159,488 B = 9,968 条 SASS，其中只有 512 条 FFMA，却有 1130 条 setp / 1645 条 bra。
**epilogue 的宏被展开 64 次**，每次带：边界判断、alpha、beta 分支、
bias 三分支、relu/gelu 分支、64 位地址重算。epilogue ≈ 8,776 条 = 全 kernel 的 88%。

量级验证（把 epilogue 换成只存一个元素，数值故意错，只量代码体积）：
text 19 KB / 1192 条 → 单 block 每次 **11 µs**（原 194 µs）；
1101×1024×1024 **0.815 ms**（原 0.979 ms）。
这 164 µs 是纯常数，与计算完全不重叠——所以第五轮那些访存优化当然只有 2%。

### 2. 改法：epilogue 直筒化（`emit_epilogue()`）
均匀决策在元素循环外做一次（`e_want_c` / `e_has_bias` / `e_want_relu`），
越界元素用「地址钳到 0 + 值 select」处理，只有 store 带谓词：

- 列向 8 个 `e_col{j}` / `e_colok{j}` / `e_coff{j}` / `e_doff{j}` 只算一次
- 行向 8 个 `e_row{i}` / `e_rowok{i}` / `e_crow{i}` / `e_drow{i}` / `e_bias{i}` 只算一次
- 元素体只剩：1 次 C 读、1 次乘、1 次 fma、1 次加、1 次 max、1 次 store，**无分支**
- `beta==0` 时 c 指针可能为 0，改指向 d 拿合法地址；`has_bias==0` 时 bias 同理

配套 host gate（`cublaslt_matmul.c` tiled 分支）：只有
`d_type==F32`、读 C 时 `c_type==F32`、读 bias 时 `bias_type==F32`、
epilogue ∈ {DEFAULT, RELU, BIAS, RELU_BIAS} 才走 tiled；否则落回逐元素 kernel
（那个 kernel 支持全部类型和 GELU）。`DIAG=epi_old` 可复现旧 epilogue，
已核对与拆分前输出**逐字节一致**。

### 3. 结果
| | text | 单 block dispatch | 1101×1024×1024 |
|---|---|---|---|
| 旧 | 159,488 B / 9968 条 | 194 µs | 0.979 ms / 2.36 TF |
| 新 | **43,520 B / 2720 条** | **31 µs** | **0.79–0.89 ms / 2.6–2.9 TF** |

其它形状：1024³ 0.786 ms / 2.73 TF；876×1024×1024 0.751 ms / 2.45 TF；
**2048³ 4.423 ms / 3.88 TF**；256×256×16 从 0.209 → 0.043 ms。
数值：`--check` 相对误差 6.3e-07（256³）、1.33e-06（1101×1024×1024），与旧版同量级。

部署态：cubin `5b87a3d9…`（仓库 + 两个 runtime 三处一致），
dylib `4f16a5bb…`（build-sm75 + 两个 runtime 一致）。未 commit。

### 4. 这条改变了第五轮的结论
第五轮"FMA 0.46 + smem 0.32 + DRAM 0.18 = 0.96 ≈ 实测"之所以合得那么准，
是因为 0.19 的取指税被平摊进了三项。**扣掉税之后，真实 body 是 0.79 ms，
而三者理论上限是 max(0.46, 0.32, 0.18) = 0.46 ms。** 也就是说
FMA/smem/DRAM 现在**是有重叠的**，fp32 的天花板不再是 2.6–2.7 TF：
按 FMA 独占算 0.46 ms = 5.0 TF，已经高于 Linux 的 4.0–4.6。
下一步该盯的是 smem 这一项（8×8 分块下每 FMA 固定 1 字节 smem，
5 TB/s 才够 5 TF，而实测上限 3.8 TB/s）——所以真正的抓手是
「每 FMA 的 smem 字节数」或「smem 的有效带宽」，不是访存指令条数。

### 5. 本轮遗留：端到端验收没跑通（与 kernel 无关）
连跑 4 次 MSST 都停在第一个 chunk。`NVK_CUDA_SUBMIT_TRACE=1` 抓到：
`vkAllocateMemory failed: VK_ERROR_OUT_OF_DEVICE_MEMORY`，
当时 `mem_get_info` 只剩 4.86 GiB / 8.25 GiB。
三次被 kill 的推理进程处于不可中断态（`ps stat=?`），
退出后显存也没有归还（4.86 GiB 一直不涨）。
→ 需要重启机器（按用户的规矩：先清 magic hook、退出 Photo Booth）才能继续验证。
**待查**：是 MSST 本身要 >5 GiB，还是这几次卡死另有原因
（用 `NVK_CUBLASLT_GEMM_CUBIN` 指回旧 cubin 也卡，所以先怀疑环境/显存，不是本轮的 kernel 改动）。

## 第七轮（2026-12-14 夜）：显存"泄漏"机理 + MSST 其实是 f16

### 1. 泄漏机理（已实验定性）
- 正常退出：分配 1 GiB（4.53→3.63）后退出，显存归还 4.53。**不泄漏。**
- `kill -9` 一个健康进程（只分配 + sleep）：归还 4.53。**也不泄漏。**
- 只有进程卡在驱动里（`ps stat=?`，不可中断态）时：`kill -9` 杀不动（`pkill` 直接报 "Cannot get process list"），VRAM 永不归还 → 只能重启。
- **结论：泄漏是"卡死"的后果，不是原因。** 恢复不了是因为进程在内核态等一个永远不完成的 fence，信号无法送达，析构路径（含 `cuMemFree`/vkFreeMemory）根本没机会执行。

### 2. 这次卡住的直接原因（已修）
- `NVK_CUBLASLT_ROUTE_TRACE=1` + `ROUTE_PANIC=1` 抓到第一个 GEMM：
  `m=384 n=1602 k=28 a=1 b=1 c=1 d=1 bias=1 epi=4` → **类型码 1 = F16，MSST 整套在跑 fp16**。
- 我上一轮加的 f32-only 闸门把这些 f16 GEMM 全踢回逐元素 `nvk_cublaslt_gemm`（0.05 TF，1,153,440 blocks）→ 看起来"卡死"，其实在慢慢爬。
- 修法：epilogue 改成类型无关（`e_cbase`/`e_bbase` + `e_ctype`/`e_btype`，走 `nvk_gemm_load/store`），host 侧 `tiled_types_ok = true`（仅保留"epilogue 不含 GELU"限制）。
- 代价：`.text` 43,520 → 77,312 B（4,832 条），因为每处 load/store 又变回 3 分支。

### 3. f16 数值是对的，但速度数字不可信
- `f16 384×1602×28`：2.087 ms，rel_err 2.44e-04（符合 f16 预期）。
- 但同一时刻 `f32` 同形状也要 1.14 ms —— **不是 dtype 问题，是当时机器已经退化**。
- 30 秒后重测同一形状：0.29 ms。**同一命令同一形状，3–4 倍波动。**

### 4. 重要教训：不可中断进程没清掉之前，任何基准都是垃圾
- 现场 3 个 `?` 态进程占 3.8 GiB，GPU 时间/IOKit 被打扰，测量方差 3–4 倍。
- 以后定规矩：`ps stat=?` 非空 → 先重启，再测。不要在被污染的机器上做参数对比。

### 5. k 扫描（退化态下，仅看趋势）
`m=1602 n=384`：k=8/28/64 都在 0.97 ms 附近，k=128 1.22、k=256 2.21、k=1024 4.15 —— 小 k 有 ~0.9 ms 常数地板（退化态数据，需重启后复核）。

## 第八轮（2026-12-14 深夜，重启后）：GEMM 只占 MSST 的 0.4%

### 0. 重启前后的关键修复
- 部署的 `libcublasLt_nvk.dylib` 是旧版（`tiled_types_ok` 还是 f32-only，sha 29aac665），MSST 所有 f16 GEMM 被踢到逐元素 kernel。重建后 sha 09b39534，路由回到 TILED。
- 重启后显存 7.00/8.25 GiB，卡死进程清零。

### 1. MSST 的 f16 GEMM 实测（干净机，pg 直连）
| 形状 | 时间 | TFLOPS |
|---|---|---|
| 1536×1602×384 | 1.84 ms | 1.03 |
| 1536×1602×1536 | 4.29 ms | 1.76 |
| 384×1602×24 | 0.45 ms | 0.07 |
f16 比 f32 慢（2.6 TF vs 1.0–1.8 TF）：f16 load 是 2 字节标量 + cvt，没有向量化。

### 2. 端到端归因（决定性）
给 `backend.c` 的 SUBMIT_TRACE 加了 `gettimeofday` 时间戳（`now_us()`），跑 5 秒片段（5995 次提交、824 次等待）：

```
span 33.52 s | CPU(入队) 32.73 s (98%) | 阻塞等待 0.79 s (2%)
```

按 kernel 归因 CPU 时间：
```
   CPU(s)     cnt      ms/次  kernel
    10.54       3   3511.94  nvk_cufft_expand_hermitian
     9.55     282     33.88  elementwise MulFunctor f32
     3.94     868      4.54  float16_copy
     3.49     180     19.40  elementwise f32
     2.77     791      3.50  (copy/alloc)
     0.14     828      0.17  nvk_cublaslt_gemm_tiled   <-- 只有 0.4%！
```
- 最大单次间隙 9.46 s、6.6 s、3.94 s、2.41 s，全部发生在两个算子之间（CPU 侧），不在 GPU 上。
- 主线程栈采样（0.5s 粒度）落在 `mel_band_roformer.forward → demix → linear/glu`，确认时间花在模型的算子流，不在单个 kernel 里。
- 平均每次提交 5.5 ms CPU（健康栈约 50 µs），这是 20 倍差距的真正来源。

### 3. 结论（推翻"GEMM 提速"这条主线）
大形状 fp32 已到 2.63–3.88 TF（接近 Linux 的 4.0–4.6），但 **MSST 的 GEMM 只占 0.4%**。
要够到 Linux 水平，必须打 **per-op 成本**（5.5 ms → 0.05 ms 量级）和 **op 数量**（5995 次/5 秒）。
下一步：在驱动里分别给 `cuMemAlloc/cuMemFree` 与 `cuLaunchKernel` 打点，把 5.5 ms 拆成"分配 / 提交 / PyTorch 侧"三块。

### 4. 附：给 SUBMIT_TRACE 加的时间戳（保留，排查用）
`backend.c` 新增 `now_us()`（gettimeofday），submit/wait 行末尾带 `t=<µs>`；分析脚本思路见本节第 2 小节。

## 第九轮（2026-12-14 深夜）：端到端拆分（干净态），GEMM 占 77%

### 0. 测量前提
- 必须先 `ps` 确认无 `stat=?` 进程、显存回到 7.0 GiB 空闲。
- **上一轮 30.8 s / 5 s 音频的数字作废**：现场有一个 29 分钟的残留 python 在跑，把 CPU 侧撑到 98%。杀掉后同一命令 8.3 s。

### 1. 新增的三类计时（backend.c，`NVK_PROFILE=1`）
- `record`：submit_recorded_command 全程
- `flush`：flush_pending_submissions（vkQueueSubmit 批）
- `alloc`：vkAllocateMemory
- `wait`：wait_for_fence（真正等 GPU）
- `rest` = span − 上面四项 = PyTorch/Python 侧

干净态 5 秒片段（5995 次提交、3842 次等待）：
```
span=9.49s record=0.00s/5995 flush=0.04s/889 alloc=0.25s/333 wait=6.68s/3842 rest=2.52s
```
即：GPU 等待 70%、PyTorch 侧 27%、显存分配 2.6%、批量提交 0.4%、记录 ≈ 0。

### 2. GPU 侧按 kernel（`NVK_CUDA_KERNEL_PROFILE=1`）
```
总 GPU kernel 7569.7 ms （56 个 kernel）
3105.5 ms  828 x 3750 us  nvk_cublaslt_gemm_tiled      <- 我们的 Lt 路径 41%
2713.2 ms   72 x 37683 us tinyblas_gemm_tiled          <- cublas 路径 36%
 513.0 ms   36 x 14250 us fmha_cutlass f16 attention    6.8%
 313.0 ms   66 x  4743 us unrolled_elementwise          4.1%
 149.5/92.6/78.2/75.2/74.3/70.3 ms ... elementwise/cat/reduce
  15.4 ms   66 x   232 us nvk_cufft_radix2_stage        FFT 可忽略
```

### 3. GEMM 形状分布（`NVK_CUBLASLT_ROUTE_TABLE=1`，828 次 / 162 种）
```
120 x TILED m=1536 n=1602 k=384      120 x TILED m=1536 n=1602 k=1536
 60 x TILED m=1536 n=801  k=384       60 x TILED m=1536 n=801  k=1536
 28 x TILED m=384  n=1602 k=24        28 x TILED m=48   n=1602 k=1536
 24 x TILED m=1536 n=96120 k=384      24 x TILED m=384 n=96120 k=1536
  8 x TILED m=384  n=1602 k=28
```
cublas（tinyblas）路径 72 次（`NVK_CUBLAS_GEMM_TRACE=1`）：
```
24 x m=384  n=96120 k=512    22 x m=1536 n=96120 k=384
12 x m=384  n=48060 k=512    11 x m=1536 n=48060 k=384
```

### 4. 单形状实测（pg 直连，20 次平均）
| 形状 | f32 | f16 |
|---|---|---|
| 1536×1602×1536 | 2.40 ms / 3.15 TF | **1.79 ms / 4.22 TF** |
| 1536×1602×384 | 0.71 ms / 2.66 TF | **0.49 ms / 3.87 TF** |
| 384×96120×1536 | 22.6 ms / 5.02 TF | 23.1 ms / 4.91 TF |
结论：**f16 不比 f32 慢**（上一轮"f16 只有 1.76 TF"是污染数据），不需要做 f16 向量化。

### 5. 下一步（按占比）
1. `tinyblas_gemm_tiled` 2.71 s / 72 次 = 37 ms/次，只有 1–3 TF，而同类形状我们的 Lt kernel 能跑 5 TF。
   它是 64x64 tile / 4x4 累加（16 输出/线程），设计就比 Lt 的 128x128 / 8x8（64 输出/线程）低一档。
2. 我们的 Lt kernel 3.06 s 里，大头是 1536×96120×384 与 384×96120×1536 两类（各 24 次，56.7 GFLOP），已接近 5 TF，边际收益小。

### 6. 事故记录（必须留档）
`cublaslt_matmul.c` 在做"形状聚合表"时被误删了 include 之后的大段代码（从 table 起点切到 ROUTE_TRACE 注释，跨了 900 行）。
恢复方式：`git checkout -- cuda/cublaslt_matmul.c`（HEAD 版本没有 tiled 派发——那段一直是未提交改动，因此随之丢失）。
重建内容：`CUBLASLT_GEMM_TILED_KERNEL_NAME/TILE_M/TILE_N/BLOCK` 宏、`ensure_kernel` 里加载 tiled 入口（含 `NVK_CUBLASLT_UNTILED=1`）、派发分支（epilogue 白名单 + batch≤65535 + m*n*k≥262144）、路由聚合表。
验证：重建后 828 次 TILED、gemm_tiled 3058.7 ms、tinyblas 2675.6 ms、总时长 8.63 s，与事故前逐项一致。

## 第十轮：tinyblas 128x64/8x4 + 整首验收（2026-12-14）

### 结论
`tinyblas_gemm_tiled` 从 64x64/4x4 升到 **128x64 / 8x4（32 累加器）**，真实方向 1.77→4.41 TF，端到端 5 秒片段 8.5 s→7.73 s；整首 232 s mp3 为 **326.16 s**。

### 关键教训：微基准必须复现真实 GEMM 方向
真实调用（`NVK_CUBLAS_GEMM_TRACE` 加 opa/opb/lda/ldb 后采样，5 秒片段 72 次全部一致）：
```
single m=384  n=96120 k=512 opa=1 opb=0 lda=512 in=1 out=1 tiled=1   x24
single m=1536 n=96120 k=384 opa=1 opb=0 lda=384 in=1 out=1 tiled=1   x24
single m=384  n=48060 k=512 opa=1 opb=0                             x12
single m=1536 n=48060 k=384 opa=1 opb=0                             x11
```
即 A 是转置态、f16 进 f16 出。torch 侧复现式：`c = b @ a.t()`，a=(m,k)、b=(n,k) 连续。
用 `torch.mm(a, b)`（opa=0 的相反方向）bench 会得到完全相反的结论（128x128/8x8 看起来 4 TF，实际负载里只有 0.65 TF）。**以后所有 GEMM 微基准一律先看 trace 的 opa/opb。**

### 变体对照（真实方向，f16）
| tile / 每线程 | 384x96120x512 | 1536x96120x384 |
|---|---|---|
| 64x64 / 4x4（原） | 21.37 ms / 1.77 TF | 59.69 ms / 1.90 TF |
| 128x128 / 8x8 | 0.65 TF 级（崩溃） | 0.65 TF 级 |
| 64x128 / 4x8 | 0.78 TF | 0.75 TF |
| **128x64 / 8x4** | **8.56 ms / 4.41 TF** | **22.38 ms / 5.07 TF** |

64 累加器（8x8）在 256 线程下崩掉，32 累加器（8x4）是甜点；方向偏好固定：m 方向 128、n 方向 64。

### 部署物
- `kernels/macuda/tinyblas_gemm_f32.cu`（由 `gen_tinyblas.py TM TN TR TC` 生成，`.head` 是文件头）
- `cublas_api.c`：`GEMM_TILED_TILE 128u`，batched 网格 127u/128u；trace 增加 opa/opb/lda/ldb/in/out
- cubin sha `40f1492f73c1…`，libcublas_nvk.dylib sha 三处一致
- 迭代脚本：`kernels/macuda/try_variant.sh TM TN TR TC`（生成→编 cubin→编 dylib→部署两份 runtime→跑 `probes/bench_app2.py`）

### 整首验收（`probes/run_mon.py` + `gpu_telemetry.py -w 1`，input/愿与愁.mp3，232 s）
- 总时长 **326.16 s**；it/s 20 s 内爬到 34.1k，全程 33.8–34.1k，无衰减
- 显存峰值 **3.61 GiB**（总 8.25 GiB）
- GPU kernel 合计 295.7 s（占 91%）：Lt 155.5 s/33948 次、tinyblas 49.7 s/2952 次、fmha 27.9 s/1476 次、unrolled add 15.8 s、elementwise 8.0+4.6 s、cat 4.2 s
- 遥测：core 54–69 °C、edge 43–55 °C、功耗 81 W 均 / 153 W 峰（上限 115 W，177 个采样里 116 个带 `sw_power_cap`）、核心频率 300–1860 MHz（均值 1035）

### Lt 内核到顶的证明
`pg` 逐形状（f16）：1536x96120x384 4.50 TF、384x96120x1536 4.84 TF、1536x1602x1536 4.25 TF、1536x1602x384 3.88 TF、1536x48060x384 4.47 TF、384x48060x1536 4.81 TF。
按运行中实测频率 ~1.0–1.1 GHz 折算，fp32 FFMA 屋顶 ≈ 4.8 TF → **Lt 路径已在 90–100% 屋顶**，fp32 侧没有剩余空间。
发射固定开销实测 0.115 ms/次（128x128x16，50 次平均），全程 ~7 万次发射只值 ~8 s，不是瓶颈。

### 下一步
唯一剩余杠杆是 **HMMA 张量核心**（输入本来就是 f16、累加 f32）：Turing 上同一频率下是 FFMA 的 2 倍，目标 8–10 TF，作用在占 Lt 时间 38% 的两个大形状上。


## 第十一轮（2026-12-14 夜）：张量核心落地 + 经典路径接入 + 端到端 193 → 176 s

**HMMA 128x64、256 线程、32 累加器**
- 崩溃根因两个：f16 元素偏移当字节地址用（漏 x2）；非 8 对齐的 a_row_stride/b_col_stride 让
  `ld.global.v4.u32` 变成非对齐访问 → GPU fault。闸门补 8 对齐后 744 次派发零崩溃。
- 单缓冲 vs 双缓冲无差别（18.84 vs 19.18 ms），sm_75 没有 cp.async，预取不重叠，留单缓冲。

**经典路径（无 bias 的 mm）接入张量核心**
- 15 标量 ABI 的 `tinyblas_gemm_hmma` 桥接入口生成在 cublasLt 那份 cubin 里；libcublas 懒加载
  `kernels/cublaslt/gemm.sm_75.cubin`。布局条件是 opA=1 && opB=0（两个操作数都 k 连续）。
- `1536x96120x384` 26.63 → 18.09 ms（4.26 → 6.27 TF），`384x96120x512` 8.73 → 5.81 ms。

**kernel 内部优化（三次无效、一次有效，记录避免重走）**
- 寄存器预取（全局→寄存器→smem）：6.35 → 6.42 TF，几乎无收益。
- compute 段软件流水（下一步碎片与当前 mma 交错）：6.52 TF，无收益。
- 碎片地址外提（步内只用常量偏移）：6.57 TF，无收益。
- **`hmma_scatter` 把 8 条 u16 store 换成 1 条 `st.shared.v4.u32`：中型形状 6.9 → 11.9 TF，
  大形状 6.4 → 7.5 TF。** 之前每片 7680 条 store 对 256 次 mma，指令数是计算的 30 倍。
  前提：PITCH=40 halves = 80 字节，行首与 k 单元都 16 字节对齐。

**坑：runtime 里有第二份 cublaslt cubin**
`share/nvk-cuda/kernels/cublaslt/gemm.sm_75.cubin` 是 12 月 11 日的旧文件，`kernels/cublaslt/` 之外
还有这一份，部署时必须一起覆盖（包内文件不许新旧混装）。

**验收（同一首 232 s mp3，同机同包）**
| 版本 | 整首 | 峰值 it/s | 60 s 后维持 | 显存峰值 |
|---|---|---|---|---|
| fp32 FFMA 128x64 | 326.16 s | 34.1k | 33.7-34.1k | 3.61 GiB |
| + HMMA 128x64（Lt 路径） | 235.33 s | 47.4k | 46.2-46.9k | 3.61 GiB |
| + 经典路径接入 | 193.38 s | 57.9k | 55.4-57.0k | 3.61 GiB |
| + v4 smem 存储 | 175.87 s | 63.7k | 61.5-62.7k | 3.61 GiB |

5 秒片段同步演进：8.5 → 7.73 → 5.15 → 4.89 → 4.47 s。

**剩余分布（5 秒片段 GPU 内核 ~3.7 s）**
Lt hmma 1238 ms/747 次、经典 hmma 588 ms/72 次、fmha 574 ms/36 次、elementwise 合计约 1100 ms、
FFT 15 ms。功耗全程贴 115 W 上限（177/177 采样带 sw_power_cap），频率均 1103 MHz。
CPU 侧 `rest` 3.24 s / 5995 次提交（540 µs/次），是下一个未动的项。

## 第十二轮（2026-12-14）：128x128 宽块 + 一个真 bug

### 做了什么
1. `gen_hmma_reg.py` 重写成按块形状参数化（`CONFIGS` 表），可同时生成多个入口；块形状 `HMMA_TILE_M/N`、线程数与 `launch_bounds` 都从配置来。
2. 新增 **128x128 / 512 线程 / 20 KiB smem** 宽块：每线程只需 1 个 A 单元 + 1 个 B 单元装载，同一份 shared 数据供出两倍 mma；`launch_bounds(512, 2)`。
3. 宿主两处 launcher 的 grid/线程数改成宏（`GEMM_HMMA_TILE_M/N`、`GEMM_HMMA_THREADS`、`CUBLASLT_GEMM_HMMA_*`），改块形状不再需要手改 grid。**上一版 grid 写死 `(n+63)/64` 是 128 宽块上线后数值全错的根因**。
4. `HMMA_ALIGN`（16 字节）：块内 staging 用 `st.shared.v4`，PITCH=40 halves=80 B，基址必须 16 字节对齐，否则非对齐写直接 fault。

### 修掉的真 bug（独立于本轮优化）
`tinyblas_gemm_tiled` 实际块是 **TB_M=128 / TB_N=64**，但宿主用单一 `GEMM_TILED_TILE 128` 算两个维度 → n 方向只跑了一半 block，**n>512 的输出上半段永远是旧值/零**。改为 `GEMM_TILED_TILE_M/N` 后修复。此前用它当 fp32 参考来校验 f16 内核，凡是 n>512 的形状结论都不可信；本轮改用 CPU(float32) 参考。

### 踩的坑
- 参考实现必须用 CPU：`b.float()@a.t().float()` 走的就是自家 fp32 路径，它坏了会把「内核正确」误判成「内核错误」（反之亦然）。
- 同一 cubin 里放第二个 hmma 入口（128x64 / 256 线程）时，**只要 block 数 ≥ 4 就 GPU fault**（1-3 个 block 正常，宽入口 9012 个 block 正常）。两种 ABI、两种对齐、调换入口顺序都复现，判定为驱动侧 CTA/shared 绑定问题，本轮不启用窄入口，`CONFIGS` 里留注释。
- 修 `cublas_api.c` 里 `cuLaunchKernel` 时要注意实际参数是 `16, 16, 1`（blockDim 以 16x16 形式给出），按 `256, 1, 1` 去替换会 assert 失败。

### 端到端（同一首 232 s mp3，同一台机器）
| 版本 | 整首 | 峰值 it/s | 60 s 后平台 | 显存峰值 |
|---|---|---|---|---|
| 上一版（128x64 单入口） | 175.87 s | 63.7k @12 s | 61.5–62.7k | 3.61 GiB |
| 本轮（128x128 宽块 + fp32 grid 修复） | **169.46 s** | **66.6k @21 s** | 64.0–65.0k | 3.61 GiB |

遥测（178 采样）：core 45–66 °C（均 61）、clock 300–1845 MHz（均 889）、功耗均 102 W 峰 141 W 限 115 W、153/178 `sw_power_cap`、2 采样 `board_limit+reliability`。

### 当前内核分布（5 s 片段，GPU 合计 3214.6 ms）
`nvk_cublaslt_gemm_hmma` 723.7 ms/747、`fmha_cutlassF_f16_aligned_64x64_rf_sm75` 631.2 ms/36、`tinyblas_gemm_hmma` 389.8 ms/72、`unrolled_elementwise add` 342.8 ms/66，其余 elementwise/copy/cat 合计约 1.1 s。

### 结论与下一步
- GEMM 1.11 s 已从第一版的 1.83 s 压到现在这个水平，**整机已经贴 115 W 功耗墙**（153/178 采样在 sw_power_cap），it/s 的 3% 衰减来自功耗预算而不是内核退步；继续提 GEMM 只能换来更少的墙内时间。
- 剩余可压的只有 elementwise（约 1.1 s / 5 s 片段，43% 的 GPU 时间）与 FMHA（0.63 s），两者都是 torch 自带 kernel，只能在驱动层做（避免额外 cast/copy、提高访存效率）。

## 第十三轮：窄入口（128x64）根因定论 + 回到宽块全派

**结论先行**：窄入口在当前驱动栈里不可用，根因不是 kernel 代码，而是
「静态 shared 大小按设备/上下文绑定，不按函数」——只要进程里还加载了
20 KiB 的宽块镜像，窄核（15 KiB）跑到 **4 个 CTA** 就越界 fault。本轮把
窄核撤出部署，端到端回到宽块全派配置，实测 **170.08 s**（上版 169.46 s，
同一首 mp3、同机同包），确认 128x128 宽块就是当前最好点。

### 实验链（每一步都是独立进程，fault 会 quarantine 上下文）
1. 单入口窄核 cubin（sha `5d04c722...`）：`128x192x8`(3 块)、`128x256x8`(4 块)、
   `640x320x32`(25 块)、`1536x96120x384` 全过 → 窄核代码本身没问题。
2. 拆成两个 cubin（宽 `gemm.sm_75.cubin`、窄 `gemm64.sm_75.cubin`），宿主分别
   `cuModuleLoad`：`128x256x8`(4 块) 仍 fault、`512x64x8`(4 块) 仍 fault →
   **「同一模块内两个 static shared 大小」不是根因**，拆模块也救不了。
3. 决定性对照：只删掉宽 cubin（留窄的），同样 `128x256x8`、`5120x64x8`(40 块)
   **全过** → 故障与「宽镜像是否在进程里」强相关。
4. 把窄核的 `launch_bounds` 占用目标从 3 改成 2（occ=2）重建 → 仍 fault，
   排除「occupancy 目标太高」。
5. 把窄核 `.nv.shared` 补到 20 KiB（加 `smem_pad`）→ 补齐会被 -O2 当死数组删掉
   （sha 不变）；即使补上，窗口仍是 20 KiB，4 CTA 照样越界，方向本身不成立。

**机理**：4 x 20480 = 81920 > 65536（sm_75 每 SM 64 KiB），3 x 20480 = 61440 刚好
不越界 —— 与「≥4 块必 fault、≤3 块正常」完全吻合，也解释了 `5120x64x8`(40 块)
为什么同样炸。

### 要做窄入口，只有两条路（都未做）
- 改 NVK/CUDA-subset 的 QMD 层，让 static shared 按 `CUfunction` 绑定，而不是
  按设备取最大；这是驱动 bug，改完所有变体都能共存。
- 或者让整个进程里**所有** hmma 内核的 static shared 都 ≤ 16 KiB（64/4），
  宽块要降到 128x96 之类，等于自废主路径。不做。

### 端到端复验（撤掉窄 cubin 后）
`run7.log` / `tele7.ndjson` / `out7`：
- `Elapsed time: 170.08 seconds.`，峰值显存 **3.61 GiB** @11.8 s
- it/s：1.5 s 到 53.8k，5 s 64.6k，22 s 见 66.5k，30 s 后均 **64.4k**，
  最低 59.5k（68 s 换块边界），末段 63.8k
- 遥测 185 采样：core 44–66 °C（均 60.7）、edge 33–52、clock 300–1845 MHz
  （均 865，含首尾空转）、功耗均 100 W 峰 148 W（限 115 W）、利用率均 82%
- 与 169.46 s 版差异在噪声内 → 窄入口对端到端**零收益**，撤销无损失

### 工作区状态
- 部署：`gemm.sm_75.cubin` = 宽块 `5e98bfa6...`；`gemm64.sm_75.cubin` 只留在源码
  目录做记录，两份 runtime 都已删除（宿主找不到就退回宽块全派）
- `libcublas_nvk.dylib` `575c8fbf...` / `libcublasLt_nvk.dylib` `fe755a73...`
  （含双镜像加载 + 缺失即回退的逻辑，为将来拆 cubin 留好口子）
- `gen_hmma_reg.py`：`HMMA_VARIANT=wide|n64` 选变体、`HMMA_SMEM_TARGET` 可补 pad
- git 未动，全部改动留在工作区

## 第十四轮：ldmatrix.x4 实测无收益 + GEMM 结构上限定量

**采样（5 s 片段，NVK_CUBLASLT_HMMA_TRACE + NVK_CUBLAS_GEMM_TRACE）**
GEMM 每片段总计算量 13.0 TFLOP（Lt 8.45 + 经典 4.54），实测 1.094 s →
**平均 11.9 TF**，等于 sm_75 fp16 张量峰值的 18%。头部形状：
`m=1536 n=96120 k=384` 与 `m=384 n=96120 k=1536` 各 2.72 TFLOP（各 24 次）。

**改动**：生成器加 `HMMA_LDMATRIX`（默认 1），用 `ldmatrix.x4` 一条指令取
4 个 8x8 tile，替换原来的 16 条 `ld.shared.u32`（A 4 条 + B 4 条 → 2 条）。
- B 必须用**普通** `ldmatrix`（不是 `.trans`）：staging 是 n 主序，和 B 片段
  布局本来就一致；用 `.trans` 数值直接错到 rel=1.42。
- ldmatrix 走 lane 寻址（`row = (lane>>3)*8 + (lane&7)`），PITCH=40 halves=80 B，
  8 行起始 bank 为 0/20/8/28/16/4/24/12 → 覆盖全部 32 bank，无冲突。
- 正确版数值 rel=4.11e-04（CPU 参考），与标量版同级。

**结果：没有收益，已回滚**
- 微基准：`1536x96120x384` 9.56 TF（与标量版**完全一致**）、`384x96120x512`
  10.09 TF（+3%）、Lt `384x96120x1536` 11.00 TF（+2%）、`1536x96120x384` 8.94 TF
- 端到端：**170.63 s**（标量版 170.08 s），峰值 3.61 GiB → 判为噪声，按
  「端到端没变快不算收益」回滚到 `5e98bfa6...`（两份 runtime × 两处路径已核对）

**结论**：shared load 指令数从来不是瓶颈。内核真实结构上限是**每 SM 只装 2 个
CTA**（20 KiB shared、512 线程、32 个累加器 → 寄存器 ≥64 → 65536/(512×64)=2，
总占用 1024/2048 线程 = 50%），加上 sm_75 没有 `cp.async`，全局读延迟只能靠
k 切片双缓冲盖住一部分，于是无论怎么减少 shared 指令都卡在 ~10 TF。

**要再往上，只有一条路**：把 CTA 做小到能 3–4 个/SM（128×64 tile、256 线程、
15 KiB），但这正是第十三轮证明「窄核在宽核同进程时 ≥4 CTA 必 fault」的那条路。
所以下一块真正该修的是**驱动按设备绑定 static shared** 的 bug
（`cuda_subset.c` 只按 `.nv.shared.<name>` 读函数级大小，真正绑定发生在 NVK
QMD 层，按设备取最大），修好之后窄核才能解锁 4 CTA，那时 GEMM 才有机会上
13–15 TF（≈ 端到端再省 5–8%）。

git 未动，全部改动留在工作区；生成器新旧两条装载路径都在
（`HMMA_LDMATRIX=1` 用 ldmatrix，`=0` 用标量，默认部署 `=0`）。

## 第十五轮：窄入口结案（推翻「尺寸不同」的解释）

第十三轮把 fault 归因为「同进程两个 static shared 大小不同 → 驱动按一个绑定」。
本轮做了四个对照，这个解释被推翻：

| 实验 | 第二镜像（gemm64） | 结果（4 块 / 40 块） |
|---|---|---|
| A 单镜像（只有宽核） | — | 通过 / 通过 |
| B 窄核 128x64/256t，shared 补到 20480 | 128x64/256t | fault / fault |
| C 窄核 occ 压到 4（≤64 寄存器） | 128x64/256t | fault / fault |
| D 第二镜像用**宽核几何** 128x128/512t | 128x128/512t | **通过 / 通过** |

- 补 shared 的办法：给 `a_stage` 的**声明**加多余行（`a_stage[128*PITCH + 2560]`）。
  之前那种独立 `smem_pad[]` 数组和守卫写都会被 -O2 当死代码删掉（sha 不变，
  实验其实没生效）。现在 `.nv.shared.<name>` 确认是 0x5000=20480，仍然 fault。
- C 说明不是寄存器过订阅；D 说明不是「模块身份」本身。
- 剩下唯一的差异是**第二模块里是 256 线程几何**。结合 A（同几何单独存在完全正常）
  可以判断：这是 NVK 在「多流水线共存 + 非默认线程数几何」时的驻留/描述符问题，
  不是我们 kernel 的问题，也不是单纯的尺寸问题。

**而且这条线没有收益，正式关闭**：窄核 128x64/256 线程跑 4 个 CTA = 1024 线程/SM，
与宽核 128x128/512 线程跑 2 个 CTA 完全相同；shared 20 KiB×4 也超不过 64 KiB。
救活它换不来速度，只换来一份难维护的第二镜像。

### 与 Linux 的差距到底在哪（本轮定量收口）
- GEMM 34%（11.9 TF，18% 张量峰值）：结构上限。32 累加器 → ≥64 寄存器 →
  每 SM 只能 32 warp（上限 64），sm_75 又没有 `cp.async`，全局延迟只能靠 k 切片
  双缓冲盖一部分。要么把寄存器压到 32（warp tile 退到 32x16，算术强度崩），
  要么改 NVK 让多流水线/多 CTA 正常共存，都不划算。
- elementwise 43%：fp32 张量（147 MB）×70 多次/帧，PyTorch 在最后一维广播时
  落进 `unrolled_elementwise` 标量路径（86 GB/s vs 连续 389 GB/s）。Linux 跑同样的
  op 也是同样的访存模式，改不了；除非动模型（用户已明确不动）。
- attention 19%：PyTorch 自带 cutlass fmha，我们无权调度。
- 结论：**不再从 kernel 形状里找速度**。当前 170.08 s / 169.46 s 就是这套栈的
  实际工作点，窄入口与 ldmatrix 两条线都已验证为无收益并回滚。

### 现状
- 部署：`gemm.sm_75.cubin` = `5e98bfa6...`（宽块单镜像），两份 runtime × 两处路径
  已核对一致；`gemm64.sm_75.cubin` 与 `*.wbak` 已从 runtime 清除
- 生成器：`HMMA_VARIANT=wide|n64`、`HMMA_SMEM_TARGET`（声明内补行）、
  `HMMA_LDMATRIX`（1=ldmatrix，默认部署 0）
- git 未动


## 第十六轮（2026-12-17）：MSST 视角的 HMMA epilogue 修复（beta=0 空读 C + 偏置预加载 + 满块快路径）

### 背景
- MSST Stage1 无 profiler breakdown：单 forward 692 ms，线性层合计约 355 ms（51%）。
- 同类 FLOP 下 `m=1536,n=96120,k=384`（对应 Linear 384→1536）约 8.2 ms / 13.8 TF，
  而 `m=384,n=96120,k=1536`（Linear 1536→384）约 6.8 ms / 16.7 TF。差值主要在 epilogue
  （输出元素数 4 倍）与 tile prologue/drain 次数（K 只有后者的 1/4）。

### 找到的浪费
1. `gen_hmma_reg.py` 生成的 `HMMA_STORE` 无条件执行
   `e_prev = nvk_gemm_load(e_cbase, e_cs, e_ctype)`；当 `beta == 0` 时虽然
   `e_cbase` 被替换成 `d` 且结果被 `e_want_c ? ... : e_in` 丢弃，**但每次输出仍然真的从
   d 读一次**（Linear1 每次调用多读 147M 个 half）。
2. `bias` 在每个输出元素上重复 `nvk_gemm_load`；每个线程的 32 个输出只对应 4 个不同的
   bias 行（frag_row + {0,8,16,24}），却读了 32 次。
3. 满块（绝大多数 block）也在每个元素上重复 `e_ok` 边界判断与地址条件。

### 改动（只动通用 HMMA epilogue，不改模型/分块/精度）
- `gen_hmma_reg.py`：
  - 仅当 `e_want_c`（即 `beta != 0`）时才 load C；`beta == 0` 不再空读 d。
  - 新增满块快路径：`e_full = (row0+tile_m<=m && col0+tile_n<=n)` 且 `!relu` 时，
    跳过逐元素边界判断，并在 epilogue 开头一次性预加载本线程负责的 4 个 bias 行
    （`e_bias[2*MT]`），32 个输出复用这 4 个值。
  - 边界块、relu、其他 epilogue 保留原 `HMMA_STORE` 回退（同样修掉 beta=0 空读）。
- 无数学变化：输出逐元素与原实现一致（MSST 三级输出音频数组 bit-identical）。

### 试过但回退的变体（避免重走）
- e2：按 `beta/bias` 拆 4 套专用 fp16 epilogue 展开（4×32 组 store）：classic mm 稍快，
  但 cublasLt bias 路径 7.2 ms，比统一快路径 6.7 ms 慢约 0.5 ms；回退。
- e3：快路径直接写 `((uint16_t*)d)[idx] = nvk_gemm_float_to_f16(...)` 去掉
  `nvk_gemm_store` 类型分支：classic mm1 7.5–7.7 ms，反而慢约 0.8 ms；回退。
- `gen_tiled.py` 的 f32 路径同样无条件先 load C（beta=0 空读）：顺手改掉后 f32 微基准
  512/1024/96120 形状无可见收益（差异在噪声内），不纳入本轮提交，保持最小 diff。

### 单算子微基准（同一 stage、交替运行多次中位数，ms）
| 形状（cublas 视角 m×n×k）/ 路径 | 改前 | 改后 | 提速 |
|---|---:|---:|---:|
| 1536×96120×384 classic mm（beta=0） | 7.80–8.20 | 6.87 | ~14–16% |
| 96120×384→1536 `F.linear`（cublasLt bias epilogue） | 8.13–8.37 | 6.63–6.75 | ~17–19% |
| 384×96120×1536 classic mm | 6.85–6.98 | 6.60–6.69 | ~4% |
| 96120×1536→384 `F.linear` | 6.74–7.01 | 6.40–6.46 | ~5–8% |

- 数值验证：与 CPU float32 参考对比，覆盖 8 组形状（含非 128 对齐边界、`beta=1 addmm`、
  Linear bias），max rel ≈ 2.4e-4–4.1e-4，与原 fp16 路径同级；全部通过。
- 构建：`gen_hmma_reg.py` → `build_ptx.sh` → `build_cubin.sh`；cubin SHA-256
  `e5db632f26ffacb236a7ccda9350f7b7ca24bae2df8c34dbe533b6433fe4b4e4`（旧 `8be1dbe3...`）。
  通过 `NVK_CUDA_USERLAND` 指向临时 stage（只替换 cubin，系统 `/Library/SkyOneCode` 未动）测试。

### MSST 三链端到端（同输入/模型/预设1）
- 纯推理 Elapsed：旧栈 `286.82 s` → 新 HMMA epilogue `270.27 s`（**-16.55 s，-5.8%**）。
  - Stage1: 89.59 → 86.59 s（-3.00 s）
  - Stage2: 106.54 → 100.33 s（-6.21 s）
  - Stage3: 90.69 → 83.35 s（-7.34 s）
- 质量：三层输出音频与旧栈备份 `output_stack_20261216` 逐样本完全相等（max/mean/rms diff = 0，
  `np.array_equal == True`）；仅 WAV 文件级 hash 因元数据/写入方式不同。
- 日志：`/tmp/macos_msst_bench_gemm_e1.log`；质量脚本 `/tmp/compare_gemm_e1_quality.py`；
  微基准 `/tmp/bench_gemm_ab.py`、`/tmp/verify_gemm_shapes.py`。

### 现状
- 四包通用仓工作区改动（未 commit）：
  `cuda/kernels/cublaslt/gen_hmma_reg.py`、`gemm_hmma.cu`、`gemm.sm_75.ptx`、
  `gemm.sm_75.cubin`，以及 `targets/sm_75/share/nvk-cuda/kernels/cublaslt/gemm.sm_75.cubin`。
- 未触碰仓内他人未提交的 `cublasLt_matmul.c` / `include/cublasLt.h` / tests 改动；
  未覆盖 `/Library/SkyOneCode`，待项目管理侧提交、重新打包并安装。
