#!/usr/bin/env python3
"""生成 gemm_tiled.cu（128x128 双缓冲、8x8 每线程）。

为什么用生成器：这个 kernel 不能有 .local 栈（运行时只映射 entry 自己的
.text，llc 一旦把数组溢写到 .local，bar.sync 前后就会挂死），所以累加器
必须是具名标量。64 个累加器 + FMA + store 手写必错，这里按
TILE_M / TILE_N / RT / CT 参数一次生成，改形状只改常量。

v2 相对 v1（64x64 / 4x4 / 标量 ld.shared）改了三件事：

1. 寄存器分块 8x8：每 kk 只读 A 8 个 + B 8 个 float，做 64 次 FFMA，
   即 0.25 float/FMA（v1 是 0.5），smem 侧从「打满 128 B/cycle」降到 64。
2. ld.shared 真走 .v4：v1 的 `*(nvk_gemm_vec4 *)&tile[...]` 强转 llc 没认，
   PTX 里是 8 条 ld.shared.f32 配 16 条 FFMA。这里改用内联 asm 发
   ld.shared.v4.f32（地址用 cvta.to.shared 现算，因为这个环境没有 CUDA
   header，拿不到 __cvta_generic_to_shared）。4 条 v4 配 64 条 FFMA。
3. tile 128x128 / 256 线程：1101x1024 出 9x8=72 块，40 SM 正好两波
   （80 槽，90% 波效率）；同时把 A/B 的重复全局读从 16/18 次降到 8/9 次。

smem 占用 2*(8*132 + 8*132)*4 = 16.9 KB，配合 launch_bounds(256, 2) 让
每个 SM 站住 2 个 block（16 warps），bar.sync 期间才有别的 block 顶上。

用法：python3 gen_tiled.py > gemm_tiled.cu
"""
import os

DIAG = os.environ.get("DIAG", "")

# NVK_TILED_F32=1 bakes the operand type in as a literal instead of reading
# params.a_type / params.b_type. nvk_gemm_load() is always_inline and tests the
# type at run time, so with a runtime type the whole k loop body is duplicated
# once per branch (f32 / f16 / bf16) by the backend. Baking the constant folds
# the other two branches away before they are ever emitted.
F32_ONLY = os.environ.get("NVK_TILED_F32", "") == "1"
A_TYPE = "NVK_GEMM_TYPE_F32" if F32_ONLY else "params.a_type"
B_TYPE = "NVK_GEMM_TYPE_F32" if F32_ONLY else "params.b_type"

TILE_M = 128       # 块覆盖的 M
TILE_N = 128       # 块覆盖的 N
RT = int(os.environ.get("NVK_TILED_RT", "8"))   # 每线程行数
CT = int(os.environ.get("NVK_TILED_CT", "8"))   # 每线程列数
THREADS = (TILE_M // RT) * (TILE_N // CT)   # 16 x 16 = 256
KTILE = 8
STAGES = int(os.environ.get("NVK_TILED_STAGES", "2"))   # smem 级数；预取提前 STAGES-1 个 stage
# NVK_TILED_WIDE=1 把每 stage 的全局读从 8 条 32 位合并成 2 条 128 位。
# probe_width 已证明 ld.global.v4.f32 在这套栈上合法（v1/v2/v4 同为 ~405 GB/s，
# 无 fault）；上次 GEMM 里崩的是对齐/尾块用法，不是指令。stride 或 dtype 不满足
# 16 字节对齐条件时，宏内自动退回逐元素标量读，行为与旧路径一致。
WIDE = os.environ.get("NVK_TILED_WIDE", "") == "1"
# NVK_TILED_LDSPIPE=1 把 smem 读做成寄存器级双缓冲：算第 k 步的同时预读第 k+1 步。
# 原写法每条 k 步开头 4 条 LDS 立刻被 FMA 消费，warp 必须等 smem 延迟；屏障又让
# 16 个 warp 同步等在同一点，调度器无料可发。实测该等待吃掉了 73% 的 FMA 能力。
LDSPIPE = os.environ.get("NVK_TILED_LDSPIPE", "") == "1"
PAD = 4
GROUPS_N = TILE_N // CT
SLOTS = TILE_M * KTILE // THREADS           # 每线程预取的元素数 = 4
assert SLOTS * THREADS == TILE_M * KTILE
assert TILE_N * KTILE // THREADS == SLOTS
assert THREADS <= 1024
assert (TILE_M + PAD) % 4 == 0 and (TILE_N + PAD) % 4 == 0


def emit_ldspipe(a):
    """寄存器级双缓冲：两组操作数寄存器交替，算第 k 步时预读第 k+1 步。

    原来每条 k 步开头 4 条 ld.shared.v4 立刻被前 4 条 FMA 消费，warp 只能等
    smem 返回；而 bar.sync 把 16 个 warp 对齐在同一节奏上，于是整个 SM 同时
    没料可发。把读提前一条 k 步（64 条 FMA 的时间）之后，等待被 FMA 盖住。
    两组交替写入，不做寄存器搬移，所以不会引入 mov。
    """
    def lds(which, kk):
        a(f"        {{")
        a(f"            const unsigned pa = a_stage + ({kk} * NVK_PITCH_M + thread_row) * 4u;")
        a(f"            const unsigned pb = b_stage + ({kk} * NVK_PITCH_N + thread_col) * 4u;")
        a(f"            nvk_ld_shared_v4(pa, &a{which}_0, &a{which}_1, &a{which}_2, &a{which}_3);")
        a(f"            nvk_ld_shared_v4(pa + 16u, &a{which}_4, &a{which}_5, &a{which}_6, &a{which}_7);")
        a(f"            nvk_ld_shared_v4(pb, &b{which}_0, &b{which}_1, &b{which}_2, &b{which}_3);")
        a(f"            nvk_ld_shared_v4(pb + 16u, &b{which}_4, &b{which}_5, &b{which}_6, &b{which}_7);")
        a(f"        }}")

    def fma(which):
        for i in range(RT):
            for j in range(CT):
                a(f"        acc{i}_{j} = nvk_gemm_fma(a{which}_{i}, b{which}_{j}, acc{i}_{j});")

    a("        /* Two operand register sets, alternated: the read for k+1 is issued")
    a("         * before the 64 FMAs of step k, so the shared-memory latency lands")
    a("         * inside arithmetic instead of in front of it. */")
    for s_ in range(2):
        a(f"        float a{s_}_0, a{s_}_1, a{s_}_2, a{s_}_3, a{s_}_4, a{s_}_5, a{s_}_6, a{s_}_7;")
        a(f"        float b{s_}_0, b{s_}_1, b{s_}_2, b{s_}_3, b{s_}_4, b{s_}_5, b{s_}_6, b{s_}_7;")
    lds(0, 0)
    for kk in range(KTILE):
        cur = kk % 2
        if kk + 1 < KTILE:
            lds(1 - cur, kk + 1)
        fma(cur)


def emit_epilogue(a):
    """直筒式 epilogue：不展开任何逐元素分支。

    为什么必须这么做：这套栈上每次 dispatch 都要把整个 .text 重新抓一遍
    （实测约 1 GB/s，1.3 µs/KB）。旧的逐元素展开版本让 kernel 涨到
    159 KB / 9968 条 SASS，其中 8776 条全是 epilogue 的守卫和分支，
    每次 dispatch 白交 194 µs，而它与计算完全不重叠。

    这里把所有均匀决策（beta、bias、relu）在元素循环外做一次，越界元素
    靠「地址钳到 0 + 值 select」处理，循环体内只剩：
    1 次 C 读、1 次乘、1 次 fma、1 次加、1 次 max、1 次 store。
    要求（由 host 侧 gate 保证）：c/d/bias 均为 f32、epilogue 不含 GELU。
    """
    a("    /* ---- Epilogue ---------------------------------------------------")
    a("     * 均匀决策只做一次；逐元素只有乘加和一次 store，没有分支。") 
    a("     * 越界元素的地址钳到 0（读到的垃圾值被 select 丢掉），")
    a("     * 只有 store 带谓词，所以不会写到界外。 */")
    a("    const int e_want_c    = params.beta != 0.0f;")
    a("    const int e_has_bias  = (params.epilogue & 4u) != 0u;")
    a("    const int e_want_relu = (params.epilogue & 2u) != 0u;")
    a("    const float e_alpha = params.alpha;")
    a("    const float e_beta  = params.beta;")
    a("    /* beta == 0 时 c 可能是 0 号地址、bias 可能是 0 号地址；")
    a("     * 各自换成 d 的地址只为拿到一个合法指针，读出来的值会被 select 丢掉。 */")
    a("    const uint64_t e_cbase = e_want_c ? c : d;")
    a("    const uint64_t e_bbase = e_has_bias")
    a("        ? (uint64_t)params.bias + (uint64_t)batch * params.bias_batch_stride")
    a("        : d;")
    a("    const uint32_t e_ctype = e_want_c ? params.c_type : params.d_type;")
    a("    const uint32_t e_btype = e_has_bias ? params.bias_type : params.d_type;")
    a("")
    for j in range(CT):
        a(f"    const uint32_t e_col{j} = col0 + thread_col + {j}u;")
        a(f"    const int e_colok{j} = e_col{j} < params.n;")
        a(f"    const uint64_t e_coff{j} = (uint64_t)e_col{j} * params.c_col_stride;")
        a(f"    const uint64_t e_doff{j} = (uint64_t)e_col{j} * params.d_col_stride;")
    a("")
    for i in range(RT):
        a(f"    const uint64_t e_row{i} = (uint64_t)(row0 + thread_row + {i}u);")
        a(f"    const int e_rowok{i} = e_row{i} < params.m;")
        a(f"    const uint64_t e_crow{i} = e_rowok{i} ? e_row{i} * params.c_row_stride : 0u;")
        a(f"    const uint64_t e_drow{i} = e_rowok{i} ? e_row{i} * params.d_row_stride : 0u;")
    # cuBLASLt 的 BIAS 向量长度可能是 n（按列）也可能是 m（按行）：
    # torch 会把「特征维」放在 m 或 n 上，两种布局都出现过（实测
    # out=(384,1602) 时偏置长度 1602 == m，out=(64,48) 时 48 == n）。
    # host 侧在 epilogue 里用 0x100 位告诉内核该按哪一轴取。
    a("    const int e_bias_col = (params.epilogue & 0x100u) != 0u;")
    for j in range(CT):
        a(f"    const float e_bias{j} =")
        a(f"        (e_has_bias && e_bias_col) ?")
        a(f"            nvk_gemm_load(e_bbase, e_colok{j} ? (uint64_t)e_col{j} : 0u, e_btype) : 0.0f;")
    for i in range(RT):
        a(f"    const float e_biasrow{i} =")
        a(f"        (e_has_bias && !e_bias_col) ?")
        a(f"            nvk_gemm_load(e_bbase, e_rowok{i} ? (uint64_t)e_row{i} : 0u, e_btype) : 0.0f;")
    a("")
    for i in range(RT):
        for j in range(CT):
            a("    {")
            a(f"        const int e_ok = e_rowok{i} && e_colok{j};")
            a("        const float e_prev = nvk_gemm_load(")
            a(f"            e_cbase, e_ok ? (e_crow{i} + e_coff{j}) : 0u, e_ctype);")
            a(f"        const float e_in = e_alpha * acc{i}_{j};")
            a("        float e_v = e_want_c ? (e_beta * e_prev + e_in) : e_in;")
            a(f"        e_v = e_has_bias ? (e_v + e_bias{j} + e_biasrow{i}) : e_v;")
            a("        e_v = e_want_relu ? (e_v < 0.0f ? 0.0f : e_v) : e_v;")
            a(f"        if (e_ok) nvk_gemm_store(d, e_drow{i} + e_doff{j},")
            a("                               params.d_type, e_v);")
            a("    }")
    a("")


def emit():
    w = []
    a = w.append
    a("/* Double-buffered tiled cuBLASLt GEMM (generated by gen_tiled.py).")
    a(" *")
    a(f" * Block tile {TILE_M}x{TILE_N}, {THREADS} threads, {RT}x{CT} outputs per")
    a(f" * thread ({RT * CT} accumulators), k staged {KTILE} deep, two smem stages.")
    a(" *")
    a(" * Why this shape (measured, see GEMM-PERF-LOG.md):")
    a(" *  - 64x64/4x4 with scalar ld.shared ran 8 loads per 16 FFMA and idled")
    a(" *    at 1.24 TFLOPS, 24% of this card's 5.9 TFLOPS fp32 peak;")
    a(" *  - 8x8 halves the shared-memory bytes per FMA (0.25 float per FMA),")
    a(" *    which is what keeps the 128 B/cycle smem port from being the wall;")
    a(" *  - ld.shared.v4 is emitted through inline asm because the struct-cast")
    a(" *    spelling did not vectorise (PTX came out with 0 v4 loads).")
    a(" *")
    a(" * Constraints carried over unchanged:")
    a(" *  - built without CUDA headers, attributes spelled directly;")
    a(" *  - no .local stack is mapped, so accumulators stay named scalars and")
    a(" *    barriers are inline `bar.sync 0` (a spilled array hangs the kernel);")
    a(" *  - A, B, C, D strides are in elements; any stride may be 0 (broadcast).")
    a(" *")
    a(f" * Grid: (ceil(m/{TILE_M}), ceil(n/{TILE_N}), batch_count), block: {THREADS}.")
    a(" */")
    a('#include "gemm_abi.h"')
    a('#include "gemm_device_helpers.h"')
    a("")
    a("#include <stdint.h>")
    a("")
    a("#define NVK_SHARED __attribute__((shared))")
    a("#define NVK_ALIGN16 __attribute__((aligned(16)))")
    a(f"#define NVK_LAUNCH_BOUNDS __attribute__((launch_bounds({THREADS}, 2)))")
    a('#define nvk_block_sync() __asm__ volatile("bar.sync 0;" : : : "memory")')
    a("")
    a("/* Shared-memory 128-bit accessors. The generic->shared conversion has to")
    a(" * be spelled out here: this toolchain compiles with -nocudainc, so")
    a(" * __cvta_generic_to_shared does not exist. */")
    a("static __attribute__((device, always_inline)) unsigned")
    a("nvk_smem_u32(const void *pointer)")
    a("{")
    a("    unsigned long long address;")
    a('    __asm__ volatile("cvta.to.shared.u64 %0, %1;" : "=l"(address) : "l"(pointer));')
    a("    return (unsigned)(address & 0xffffffffu);")
    a("}")
    a("")
    a("/* Plain-expression FMA. The volatile-asm spelling pins every memory op")
    a(" * and every multiply in program order, so the backend can never overlap")
    a(" * the shared-memory reads with the FMA stream. Spelling this in C lets")
    a(" * the compiler interleave them, which is what cuBLAS relies on. */")
    a("static __attribute__((device, always_inline)) float")
    a("nvk_fma_soft(float x, float y, float z)")
    a("{")
    a("    return x * y + z;")
    a("}")
    a("")
    a("static __attribute__((device, always_inline)) void")
    a("nvk_ld_shared_f32(unsigned address, float *x)")
    a("{")
    a('    __asm__("ld.shared.f32 %0, [%1];" : "=f"(*x) : "r"(address));')
    a("}")
    a("")
    a("static __attribute__((device, always_inline)) void")
    a("nvk_ld_shared_v4(unsigned address, float *x, float *y, float *z, float *w)")
    a("{")
    a('    __asm__("ld.shared.v4.f32 {%0, %1, %2, %3}, [%4];"')
    a('                 : "=f"(*x), "=f"(*y), "=f"(*z), "=f"(*w) : "r"(address));')
    a("}")
    a("")
    a("static __attribute__((device, always_inline)) void")
    a("nvk_ld_global_v4(uint64_t address, float *x, float *y, float *z, float *w)")
    a("{")
    a('    __asm__ volatile("ld.global.v4.f32 {%0, %1, %2, %3}, [%4];"')
    a('                 : "=f"(*x), "=f"(*y), "=f"(*z), "=f"(*w) : "l"(address));')
    a("}")
    a("")
    a("static __attribute__((device, always_inline)) void")
    a("nvk_st_shared_v4(unsigned address, float x, float y, float z, float w)")
    a("{")
    a('    __asm__ volatile("st.shared.v4.f32 [%0], {%1, %2, %3, %4};"')
    a('                 :: "r"(address), "f"(x), "f"(y), "f"(z), "f"(w) : "memory");')
    a("}")
    a("")
    a(f"#define NVK_TILE_M {TILE_M}")
    a(f"#define NVK_TILE_N {TILE_N}")
    a(f"#define NVK_KTILE {KTILE}")
    a(f"#define NVK_PITCH_M (NVK_TILE_M + {PAD})")
    a(f"#define NVK_PITCH_N (NVK_TILE_N + {PAD})")
    a("")
    a("extern \"C\" __global__ void NVK_LAUNCH_BOUNDS")
    a("nvk_cublaslt_gemm_tiled(nvk_cublaslt_gemm_params params)")
    a("{")
    a(f"    NVK_SHARED NVK_ALIGN16 float a_tile[{STAGES}][NVK_KTILE][NVK_PITCH_M];")
    a(f"    NVK_SHARED NVK_ALIGN16 float b_tile[{STAGES}][NVK_KTILE][NVK_PITCH_N];")
    a(f"    /* {RT * CT} named scalars, never an array: see the .local note above. */")
    for i in range(RT):
        row = ", ".join(f"acc{i}_{j} = 0.0f" for j in range(CT))
        a(f"    float {row};")
    if DIAG == "indep":
        a("    float sink = 0.0f;")
    if WIDE:
        a("    /* One 128-bit prefetch register pair per operand: the next stage's")
        a("     * loads land here while the current stage is still multiplied. */")
        for s in range(4):
            a(f"    float wva{s} = 0.0f, wvb{s} = 0.0f;")
    else:
        a(f"    /* {SLOTS} prefetch registers per operand: the next block's loads land")
        a("     * here while the current block is still being multiplied. */")
        for s in range(SLOTS):
            a(f"    float va{s} = 0.0f, vb{s} = 0.0f;")
    a("")
    a("    const uint32_t batch = blockIdx.z;")
    a("    const uint32_t row0 = blockIdx.x * NVK_TILE_M;")
    a("    const uint32_t col0 = blockIdx.y * NVK_TILE_N;")
    a("    const uint32_t tid = threadIdx.x;")
    a(f"    const uint32_t thread_row = (tid / {GROUPS_N}u) * {RT}u;")
    a(f"    const uint32_t thread_col = (tid % {GROUPS_N}u) * {CT}u;")
    a("    if (batch >= params.batch_count)")
    a("        return;")
    a("")
    a("    const uint64_t a = params.a + (uint64_t)batch * params.a_batch_stride;")
    a("    const uint64_t b = params.b + (uint64_t)batch * params.b_batch_stride;")
    a("    const uint64_t c = params.c + (uint64_t)batch * params.c_batch_stride;")
    a("    const uint64_t d = params.d + (uint64_t)batch * params.d_batch_stride;")
    a("")
    a("    /* stride == 1 names the physically contiguous axis; only the")
    a("     * coalescing pattern changes, both layouts build the same tile. */")
    a("    const int a_rows_contiguous = params.a_row_stride == 1u;")
    a("    const int b_cols_contiguous = params.b_col_stride == 1u;")
    a("")
    if WIDE:
        a("    /* 128-bit copies need the inner axis contiguous and every row start")
        a("     * 16-byte aligned, otherwise the wide load would straddle rows. */")
        a(f"    const int wide_ok = ({A_TYPE} == NVK_GEMM_TYPE_F32) && ")
        a(f"        ({B_TYPE} == NVK_GEMM_TYPE_F32) &&")
        a("        params.a_col_stride == 1u && params.b_col_stride == 1u &&")
        a("        params.a_row_stride != 0u && params.b_row_stride != 0u &&")
        a("        (params.a_row_stride & 3u) == 0u && (params.b_row_stride & 3u) == 0u;")
        a("")
    a("    if (params.alpha != 0.0f && params.k != 0) {")
    a("#define NVK_LOAD_A(SLOT, K0)                                                  \\")
    a("    {                                                                          \\")
    a(f"        const uint32_t i = tid + (SLOT) * {THREADS}u;                          \\")
    a(f"        const uint32_t r = a_rows_contiguous ? i % {TILE_M}u : i / {KTILE}u;  \\")
    a(f"        const uint32_t kk = a_rows_contiguous ? i / {TILE_M}u : i % {KTILE}u; \\")
    if DIAG == "noguard":
        a("        const uint64_t row = row0 + r, inner = (K0) + kk;                      \\")
        a("        (void)row; (void)inner;                                                \\")
        a("        va##SLOT = nvk_gemm_load(a, row * params.a_row_stride +                 \\")
        a("                                 inner * params.a_col_stride,                  \\")
        a("                            " + A_TYPE + ");                                   \\")
    else:
        a("        const uint64_t row = row0 + r, inner = (K0) + kk;                      \\")
    a("        va##SLOT = (row < params.m && inner < params.k)                        \\")
    a("            ? nvk_gemm_load(a, row * params.a_row_stride +                     \\")
    a("                                 inner * params.a_col_stride,                  \\")
    a("                            " + A_TYPE + ")                                     \\")
    a("            : 0.0f;                                                            \\")
    a("    }")
    a("#define NVK_LOAD_B(SLOT, K0)                                                  \\")
    a("    {                                                                          \\")
    a(f"        const uint32_t i = tid + (SLOT) * {THREADS}u;                          \\")
    a(f"        const uint32_t kk = b_cols_contiguous ? i / {TILE_N}u : i % {KTILE}u;  \\")
    a(f"        const uint32_t cc = b_cols_contiguous ? i % {TILE_N}u : i / {KTILE}u;  \\")
    a("        const uint64_t col = col0 + cc, inner = (K0) + kk;                      \\")
    if DIAG == "noguard":
        a("        (void)col; (void)inner;                                                \\")
        a("        vb##SLOT = nvk_gemm_load(b, inner * params.b_row_stride +               \\")
        a("                                 col * params.b_col_stride,                    \\")
        a("                            " + B_TYPE + ");                                   \\")
    else:
        a("        vb##SLOT = (col < params.n && inner < params.k)                        \\")
    if DIAG != "noguard":
        a("            ? nvk_gemm_load(b, inner * params.b_row_stride +                   \\")
        a("                                 col * params.b_col_stride,                    \\")
        a("                            " + B_TYPE + ")                                     \\")
        a("            : 0.0f;                                                            \\")
    a("    }")
    a("#define NVK_STORE_A(SLOT, BUF)                                                \\")
    a("    {                                                                          \\")
    a(f"        const uint32_t i = tid + (SLOT) * {THREADS}u;                          \\")
    a(f"        const uint32_t r = a_rows_contiguous ? i % {TILE_M}u : i / {KTILE}u;  \\")
    a(f"        const uint32_t kk = a_rows_contiguous ? i / {TILE_M}u : i % {KTILE}u; \\")
    a("        a_tile[BUF][kk][r] = va##SLOT;                                         \\")
    a("    }")
    a("#define NVK_STORE_B(SLOT, BUF)                                                \\")
    a("    {                                                                          \\")
    a(f"        const uint32_t i = tid + (SLOT) * {THREADS}u;                          \\")
    a(f"        const uint32_t kk = b_cols_contiguous ? i / {TILE_N}u : i % {KTILE}u;  \\")
    a(f"        const uint32_t cc = b_cols_contiguous ? i % {TILE_N}u : i / {KTILE}u;  \\")
    a("        b_tile[BUF][kk][cc] = vb##SLOT;                                        \\")
    a("    }")
    a("")
    if WIDE:
        # 每条 warp 指令搬 512 B：全局侧 1 条 LDG.128 取代 4 条 LDG.32，B 侧再用
        # 1 条 STS.128 取代 4 条 STS.32。A 必须保留 4 条标量 STS，因为 [kk][row]
        # 的转置布局让 4 个 k 在 smem 里不连续。
        a("#define NVK_WLOAD_A(K0)                                                \\")
        a("    {                                                                  \\")
        a("        const uint32_t r_ = tid >> 1;                                   \\")
        a("        const uint32_t kb_ = (tid & 1u) * 4u;                           \\")
        a("        const uint64_t row_ = row0 + r_;                                \\")
        a("        const uint64_t in_ = (K0) + kb_;                                \\")
        a("        const int ok_ = (row_ < params.m) && (in_ + 3u < params.k);     \\")
        a("        if (wide_ok) {                                                  \\")
        a("            const uint64_t off_ = ok_                                  \\")
        a("                ? row_ * params.a_row_stride + in_ : 0;                \\")
        a("            nvk_ld_global_v4(a + off_, &wva0, &wva1, &wva2, &wva3);     \\")
        a("            if (!ok_) {                                                 \\")
        a("                wva0 = 0.0f; wva1 = 0.0f; wva2 = 0.0f; wva3 = 0.0f;    \\")
        a("            }                                                          \\")
        a("        } else {                                                        \\")
        a("            const uint64_t base_ = row_ * params.a_row_stride;          \\")
        a("            wva0 = (row_ < params.m && in_ + 0u < params.k)             \\")
        a("                ? nvk_gemm_load(a, base_ + (in_ + 0u) *                 \\")
        a(f"                                     params.a_col_stride, {A_TYPE})      \\")
        a("                : 0.0f;                                                \\")
        a("            wva1 = (row_ < params.m && in_ + 1u < params.k)             \\")
        a("                ? nvk_gemm_load(a, base_ + (in_ + 1u) *                 \\")
        a(f"                                     params.a_col_stride, {A_TYPE})      \\")
        a("                : 0.0f;                                                \\")
        a("            wva2 = (row_ < params.m && in_ + 2u < params.k)             \\")
        a("                ? nvk_gemm_load(a, base_ + (in_ + 2u) *                 \\")
        a(f"                                     params.a_col_stride, {A_TYPE})      \\")
        a("                : 0.0f;                                                \\")
        a("            wva3 = (row_ < params.m && in_ + 3u < params.k)             \\")
        a("                ? nvk_gemm_load(a, base_ + (in_ + 3u) *                 \\")
        a(f"                                     params.a_col_stride, {A_TYPE})      \\")
        a("                : 0.0f;                                                \\")
        a("        }                                                              \\")
        a("    }")
        a("#define NVK_WSTORE_A(BUF)                                              \\")
        a("    {                                                                  \\")
        a("        const uint32_t r_ = tid >> 1;                                   \\")
        a("        const uint32_t kb_ = (tid & 1u) * 4u;                           \\")
        a("        a_tile[BUF][kb_ + 0u][r_] = wva0;                               \\")
        a("        a_tile[BUF][kb_ + 1u][r_] = wva1;                               \\")
        a("        a_tile[BUF][kb_ + 2u][r_] = wva2;                               \\")
        a("        a_tile[BUF][kb_ + 3u][r_] = wva3;                               \\")
        a("    }")
        a("#define NVK_WLOAD_B(K0)                                                \\")
        a("    {                                                                  \\")
        a("        const uint32_t kk_ = tid >> 5;                                  \\")
        a("        const uint32_t cb_ = (tid & 31u) * 4u;                         \\")
        a("        const uint64_t col_ = col0 + cb_;                               \\")
        a("        const uint64_t in_ = (K0) + kk_;                                \\")
        a("        const int ok_ = (col_ + 3u < params.n) && (in_ < params.k);     \\")
        a("        if (wide_ok) {                                                  \\")
        a("            const uint64_t off_ = ok_                                  \\")
        a("                ? in_ * params.b_row_stride + col_ : 0;                \\")
        a("            nvk_ld_global_v4(b + off_, &wvb0, &wvb1, &wvb2, &wvb3);     \\")
        a("            if (!ok_) {                                                 \\")
        a("                wvb0 = 0.0f; wvb1 = 0.0f; wvb2 = 0.0f; wvb3 = 0.0f;    \\")
        a("            }                                                          \\")
        a("        } else {                                                        \\")
        a("            const uint64_t base_ = in_ * params.b_row_stride;           \\")
        a("            wvb0 = (col_ + 0u < params.n && in_ < params.k)             \\")
        a("                ? nvk_gemm_load(b, base_ + (col_ + 0u) *                 \\")
        a(f"                                     params.b_col_stride, {B_TYPE})      \\")
        a("                : 0.0f;                                                \\")
        a("            wvb1 = (col_ + 1u < params.n && in_ < params.k)             \\")
        a("                ? nvk_gemm_load(b, base_ + (col_ + 1u) *                 \\")
        a(f"                                     params.b_col_stride, {B_TYPE})      \\")
        a("                : 0.0f;                                                \\")
        a("            wvb2 = (col_ + 2u < params.n && in_ < params.k)             \\")
        a("                ? nvk_gemm_load(b, base_ + (col_ + 2u) *                 \\")
        a(f"                                     params.b_col_stride, {B_TYPE})      \\")
        a("                : 0.0f;                                                \\")
        a("            wvb3 = (col_ + 3u < params.n && in_ < params.k)             \\")
        a("                ? nvk_gemm_load(b, base_ + (col_ + 3u) *                 \\")
        a(f"                                     params.b_col_stride, {B_TYPE})      \\")
        a("                : 0.0f;                                                \\")
        a("        }                                                              \\")
        a("    }")
        a("#define NVK_WSTORE_B(BUF)                                              \\")
        a("    {                                                                  \\")
        a("        const uint32_t kk_ = tid >> 5;                                  \\")
        a("        const uint32_t cb_ = (tid & 31u) * 4u;                         \\")
        a("        const unsigned bsb_ = nvk_smem_u32(&b_tile[BUF][0][0]);         \\")
        a("        nvk_st_shared_v4(bsb_ + (kk_ * NVK_PITCH_N + cb_) * 4u,         \\")
        a("                         wvb0, wvb1, wvb2, wvb3);                       \\")
        a("    }")
        a("")
    a(f"    /* Prime stages 0..{STAGES - 2} so the pipeline starts full. */")
    if WIDE:
        for p in range(STAGES - 1):
            a(f"    NVK_WLOAD_A({p * KTILE}u);")
            a(f"    NVK_WLOAD_B({p * KTILE}u);")
            a(f"    NVK_WSTORE_A({p}u);")
            a(f"    NVK_WSTORE_B({p}u);")
    else:
        for p in range(STAGES - 1):
            for s in range(SLOTS):
                a(f"    NVK_LOAD_A({s}, {p * KTILE}u);")
            for s in range(SLOTS):
                a(f"    NVK_LOAD_B({s}, {p * KTILE}u);")
            for s in range(SLOTS):
                a(f"    NVK_STORE_A({s}, {p}u);")
            for s in range(SLOTS):
                a(f"    NVK_STORE_B({s}, {p}u);")
    a("    nvk_block_sync();")
    a("")
    a("    uint32_t cur = 0u;")
    a("    for (uint32_t k0 = 0; k0 < params.k; k0 += NVK_KTILE) {")
    a(f"        const uint32_t nxt = (cur + {STAGES - 1}u) % {STAGES}u;")
    a(f"        const uint32_t k1 = k0 + {STAGES - 1}u * NVK_KTILE;")
    a("        const int has_next = k1 < params.k;")
    a("        /* Issue the next block's global loads now; nothing consumes them")
    a("         * until the multiply loop below has finished. */")
    a("        if (has_next) {")
    if WIDE:
        a("            NVK_WLOAD_A(k1);")
        a("            NVK_WLOAD_B(k1);")
        a("        }")
    else:
        for s in range(SLOTS):
            a(f"            NVK_LOAD_A({s}, k1);")
        for s in range(SLOTS):
            a(f"            NVK_LOAD_B({s}, k1);")
        a("        }")
    a("")
    a("        const unsigned a_stage = nvk_smem_u32(&a_tile[cur][0][0]);")
    a("        const unsigned b_stage = nvk_smem_u32(&b_tile[cur][0][0]);")
    if LDSPIPE and DIAG == "":
        emit_ldspipe(a)
    else:
        a("        for (uint32_t kk = 0; kk < NVK_KTILE; ++kk) {")
        a("            /* Two 128-bit loads per operand instead of eight 32-bit ones.")
        a("             * PAD keeps the pitch 16-byte aligned so v4 stays legal. */")
        a("            float a0, a1, a2, a3, a4, a5, a6, a7;")
        a("            float b0, b1, b2, b3, b4, b5, b6, b7;")
        if DIAG == "smem_bcast":
            # Diagnostic: every thread in the warp reads the same 16 bytes, so the
            # warp needs one transaction instead of four. Instruction count and FMA
            # work are unchanged; only shared-memory transactions drop 4x.
            a(f"            const unsigned pa = a_stage + (kk * NVK_PITCH_M) * 4u;")
            a(f"            const unsigned pb = b_stage + (kk * NVK_PITCH_N) * 4u;")
        else:
            a(f"            const unsigned pa = a_stage + (kk * NVK_PITCH_M + thread_row) * 4u;")
            a(f"            const unsigned pb = b_stage + (kk * NVK_PITCH_N + thread_col) * 4u;")
        if DIAG == "smem_scalar":
            # Diagnostic: same bytes, same conflicts, but 16 scalar reads instead of
            # 4 vector ones. If this is not slower, the .v4 path is being emulated
            # rather than executed as one instruction.
            for i in range(8):
                a(f"            nvk_ld_shared_f32(pa + {i * 4}u, &a{i});")
            for i in range(8):
                a(f"            nvk_ld_shared_f32(pb + {i * 4}u, &b{i});")
        else:
            a("            nvk_ld_shared_v4(pa, &a0, &a1, &a2, &a3);")
            a("            nvk_ld_shared_v4(pa + 16u, &a4, &a5, &a6, &a7);")
            a("            nvk_ld_shared_v4(pb, &b0, &b1, &b2, &b3);")
            a("            nvk_ld_shared_v4(pb + 16u, &b4, &b5, &b6, &b7);")
        if DIAG == "indep":
            # Diagnostic: keep every shared-memory read, but feed the FMAs from
            # constants so nothing waits on the loads. The reads are still live
            # because they accumulate into `sink`, which the epilogue stores.
            a("            sink += a0 + a1 + a2 + a3 + a4 + a5 + a6 + a7;")
            a("            sink += b0 + b1 + b2 + b3 + b4 + b5 + b6 + b7;")
            for i in range(RT):
                for j in range(CT):
                    a(f"            acc{i}_{j} = nvk_gemm_fma((float){i + 1}u, "
                      f"(float){j + 1}u, acc{i}_{j});")
        elif DIAG == "softfma":
            for i in range(RT):
                for j in range(CT):
                    a(f"            acc{i}_{j} = nvk_fma_soft(a{i}, b{j}, acc{i}_{j});")
        else:
            for i in range(RT):
                for j in range(CT):
                    a(f"            acc{i}_{j} = nvk_gemm_fma(a{i}, b{j}, acc{i}_{j});")
        a("        }")
    a("")
    a("        if (has_next) {")
    if WIDE:
        a("            NVK_WSTORE_A(nxt);")
        a("            NVK_WSTORE_B(nxt);")
        a("        }")
    else:
        for s in range(SLOTS):
            a(f"            NVK_STORE_A({s}, nxt);")
        for s in range(SLOTS):
            a(f"            NVK_STORE_B({s}, nxt);")
        a("        }")
    if DIAG != "no_barrier":
        a("        nvk_block_sync();")
    a(f"        cur = (cur + 1u) % {STAGES}u;")
    a("    }")
    a("#undef NVK_LOAD_A")
    a("#undef NVK_LOAD_B")
    a("#undef NVK_STORE_A")
    a("#undef NVK_STORE_B")
    if WIDE:
        a("#undef NVK_WLOAD_A")
        a("#undef NVK_WLOAD_B")
        a("#undef NVK_WSTORE_A")
        a("#undef NVK_WSTORE_B")
    a("    }")
    a("")
    if DIAG == "indep":
        # Keep `sink` live so the shared reads are not dead-code eliminated.
        a("    acc0_0 += sink * 1e-30f;")
    if DIAG == "epi_old":
        a("    /* Epilogue: one macro use per output so each accumulator reaches the")
        a("     * store as a named register. */")
        a("#define NVK_STORE_OUTPUT(ROW, COL, ACC)                                        \\")
        a("    do {                                                                       \\")
        a("        const uint64_t row = row0 + thread_row + (ROW);                        \\")
        a("        const uint64_t col = col0 + thread_col + (COL);                        \\")
        a("        if (row < params.m && col < params.n) {                                \\")
        a("            float value = params.alpha * (ACC);                                \\")
        a("            if (params.beta != 0.0f) {                                         \\")
        a("                const float previous = nvk_gemm_load(                          \\")
        a("                    c, row * params.c_row_stride + col * params.c_col_stride,  \\")
        a("                    params.c_type);                                            \\")
        a("                value = nvk_gemm_fma(params.beta, previous, value);            \\")
        a("            }                                                                  \\")
        a("            if (params.epilogue == NVK_CUBLASLT_EPILOGUE_BIAS ||               \\")
        a("                params.epilogue == NVK_CUBLASLT_EPILOGUE_RELU_BIAS ||          \\")
        a("                params.epilogue == NVK_CUBLASLT_EPILOGUE_GELU_BIAS)            \\")
        a("                value += nvk_gemm_load(                                        \\")
        a("                    (uint64_t)params.bias +                                    \\")
        a("                        (uint64_t)batch * params.bias_batch_stride,            \\")
        a("                    row, params.bias_type);                                    \\")
        a("            if (params.epilogue == NVK_CUBLASLT_EPILOGUE_RELU ||               \\")
        a("                params.epilogue == NVK_CUBLASLT_EPILOGUE_RELU_BIAS) {          \\")
        a("                if (value < 0.0f)                                              \\")
        a("                    value = 0.0f;                                              \\")
        a("            } else if (params.epilogue == NVK_CUBLASLT_EPILOGUE_GELU ||        \\")
        a("                       params.epilogue == NVK_CUBLASLT_EPILOGUE_GELU_BIAS) {   \\")
        a("                value = nvk_gemm_gelu(value);                                  \\")
        a("            }                                                                  \\")
        a("            nvk_gemm_store(                                                    \\")
        a("                d, row * params.d_row_stride + col * params.d_col_stride,      \\")
        a("                params.d_type, value);                                         \\")
        a("        }                                                                      \\")
        a("    } while (0)")
        a("")
        for i in range(RT):
            for j in range(CT):
                a(f"    NVK_STORE_OUTPUT({i}u, {j}u, acc{i}_{j});")
        a("#undef NVK_STORE_OUTPUT")
    else:
        emit_epilogue(a)

    a("}")
    return "\n".join(w) + "\n"


if __name__ == "__main__":
    print(emit(), end="")
