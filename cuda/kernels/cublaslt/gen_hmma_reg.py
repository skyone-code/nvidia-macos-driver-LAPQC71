#!/usr/bin/env python3
"""Emit gemm_hmma.cu: f16 tensor-core GEMM, register-prefetch pipeline (sm_75).

Two block shapes are emitted into the same cubin so the host can pick per call:

  * wide   128x128, 512 threads, 20 KiB smem  -> big n shapes, 2 blocks/SM
  * narrow 128x64,  256 threads, 15 KiB smem  -> small n shapes, 3 blocks/SM

The narrow tile exists because the wide one halves grid.y; when n is only a few
hundred the wide grid stops covering the 40 SMs and the win disappears.

The staging plan assumes four 16-byte units per row of the tile, i.e. KTILE is
32 halves and each row is covered by (tid & 3). Row ownership is spread over
tid >> 2, so a thread owns (TILE * 4 / THREADS) rows of A and the same number
of B. That keeps the register set tiny (4 u32 per unit) and the loops fully
unrolled for any tile.

With no cp.async on sm_75, each k slice is gathered into named registers and
only written to shared memory after the previous slice's mma work is done; that
is the only way to keep the global load latency off the critical path.
"""

KTILE = int(__import__("os").environ.get("HMMA_KTILE", "32"))
PITCH = KTILE + 8
HMMA_SMEM_TARGET = int(__import__("os").environ.get("HMMA_SMEM_TARGET", "0")) or 0
# ldmatrix.x4 replaces sixteen per-fragment ld.shared.u32 with two instructions.
# HMMA_LDMATRIX=0 keeps the old path for A/B comparison.
LDMATRIX = __import__("os").environ.get("HMMA_LDMATRIX", "1") != "0"
# 诊断开关（数值不可信，仅用于定位耗时来源）
NOSYNC = __import__("os").environ.get("HMMA_NOSYNC", "0") != "0"
NOGLOBAL = __import__("os").environ.get("HMMA_NOGLOBAL", "0") != "0"
PF0 = __import__("os").environ.get("HMMA_PF0", "0") != "0"
NOSC = __import__("os").environ.get("HMMA_NOSC", "0") != "0"
PF2 = __import__("os").environ.get("HMMA_PF2", "0") != "0"
NBANKS = 2 if PF2 else 1
# 2026-12-15: 真双缓冲实验。两片 smem bank，寄存器队列仍只有一片：
# 每步 gather(下一片) → compute(当前片) → scatter(另一片) → 一个 barrier。
# 单缓冲版本每步要两个 barrier（compute 后一个、scatter 后一个）。
DB = __import__("os").environ.get("HMMA_DB", "0") != "0"
SC0 = __import__("os").environ.get("HMMA_SC0", "0") != "0"
LOADOP = __import__("os").environ.get("HMMA_LOADOP", "")
FIXROW = __import__("os").environ.get("HMMA_FIXROW", "0") != "0"
UNITS = KTILE // 8
WARP_M, WARP_N = 32, 32
MT, NT = WARP_M // 16, WARP_N // 8

# (tag, tile_m, tile_n, threads, occ)
# One variant per cubin: two entries with different static shared sizes in the
# same module make the driver bind shared from one of them, and the other
# overflows once enough CTAs are resident (4 CTAs faulted in testing).
# Select with HMMA_VARIANT=wide|n64; build_hmma.sh builds both cubins.
VARIANT = __import__("os").environ.get("HMMA_VARIANT", "wide")
CONFIGS = {
    "wide": [("", 128, 128, 512, 2)],
    "n64": [("64", 128, 64, 256, 3)],
    "occ1": [("", 128, 128, 512, 1)],
    "k64": [("", 128, 128, 512, 1)],
    "k64n": [("64", 128, 64, 256, 2)],
    "pf0": [("", 128, 128, 512, 2)],
    "pf2": [("", 128, 128, 512, 1)],
    # 2026-12-15: 两片寄存器预取 + 保留 2 CTA/SM，给 k=384 这类浅 K 形状
    # 在不牺牲占用率的前提下留出延迟窗口。
    "pf2b": [("", 128, 128, 512, 2)],
    # 2026-12-15: 真双缓冲 smem（HMMA_DB=1）。40 KiB → 1 CTA/SM，
    # 每步只付一个 barrier。与 occ1 分开命名，便于单独建 cubin。
    "db": [("", 128, 128, 512, 1)],
    "db2": [("", 128, 128, 512, 2)],
    "sc0": [("", 128, 128, 512, 2)],
    "w64": [("", 128, 64, 256, 3)],
    "big": [("", 256, 128, 1024, 1)],
    "d3": [("", 128, 128, 512, 2)],
}[VARIANT]


def emit_body(tag, tile_m, tile_n, threads, occ):
    nc = tile_n // WARP_N
    nr = tile_m // WARP_M
    warps = nr * nc
    a_units = tile_m * UNITS // threads
    b_lanes = tile_n * UNITS
    b_pred = b_lanes < threads
    b_units = max(1, tile_n * UNITS // threads)
    row_step = threads // UNITS
    lg_units = UNITS.bit_length() - 1
    units = UNITS
    smem_kb = max((tile_m + tile_n) * PITCH * 2 * (2 if DB else 1),
                  HMMA_SMEM_TARGET) / 1024.0

    assert warps * 32 == threads, "warp grid does not match thread count"
    assert tile_m * UNITS % threads == 0
    assert b_pred or tile_n * UNITS % threads == 0
    assert tile_m % 16 == 0 and tile_n % 8 == 0

    body = "hmma_tile_body_" + (tag or "wide")
    w = []
    a = w.append
    a(f"/* Block tile {tile_m}x{tile_n}, {threads} threads, {warps} warps in a"
      f" {nr}x{nc} grid,")
    a(f" * warp tile {WARP_M}x{WARP_N} = {MT} mma tiles in M x {NT} in N,"
      f" {smem_kb:.0f} KiB smem, {a_units} A units + {b_units} B units per"
      f" thread,")
    a(f" * launch_bounds({threads}, {occ}). */")
    a("static __attribute__((device, always_inline)) void")
    a(f"{body}(const nvk_cublaslt_gemm_params &params)")
    a("{")
    # 16-byte alignment is required: the staging stores are st.shared.v4 and
    # PITCH is 80 bytes, so every row start stays aligned once the base is.
    # Pad inside the declaration: a separate pad array is dropped at -O2 (dead
    # shared is eliminated), and an unpatched image advertises the smaller
    # window while the stack binds one static shared size per device.
    pad_halves = max(0, (HMMA_SMEM_TARGET - (tile_m + tile_n) * PITCH * 2)) // 2
    depth = 2 if DB else 1
    a(f"    HMMA_SHARED HMMA_ALIGN uint16_t a_stage[{depth} * {tile_m} * HMMA_PITCH"
      f"{' + ' + str(pad_halves) if pad_halves else ''}];")
    a(f"    HMMA_SHARED HMMA_ALIGN uint16_t b_stage[{depth} * {tile_n} * HMMA_PITCH];")
    # The stack binds one static shared size per device, taken from the widest
    # loaded image; a kernel that declares less still gets that window, so a
    # smaller tile must pad up to it or run out of window at 4 CTAs.
    pad_bytes = HMMA_SMEM_TARGET - (tile_m + tile_n) * PITCH * 2
    if pad_bytes > 0:
        a(f"    HMMA_SHARED HMMA_ALIGN uint8_t smem_pad[{pad_bytes}];")
        # Keep the pad: an untouched __shared__ array is dropped at -O2 and the
        # image would still advertise the smaller window.
        a("    if (params.batch_count == 0xffffffffu)")
        a("        smem_pad[threadIdx.x] = 0;")
    a("")
    a("    const uint32_t batch = blockIdx.z;")
    a("    if (batch >= params.batch_count)")
    a("        return;")
    a(f"    const uint32_t row0 = (uint32_t)blockIdx.x * {tile_m}u;")
    a(f"    const uint32_t col0 = (uint32_t)blockIdx.y * {tile_n}u;")
    a("    const uint32_t tid = (uint32_t)threadIdx.x;")
    a("    const uint32_t lane = tid & 31u;")
    a("    const uint32_t warp = tid >> 5u;")
    a(f"    const uint32_t warp_m = (warp / {nc}u) * {WARP_M}u;")
    a(f"    const uint32_t warp_n = (warp % {nc}u) * {WARP_N}u;")
    a("    const uint32_t frag_row = lane >> 2u;")
    a("    const uint32_t frag_col = (lane & 3u) * 2u;")
    a("")
    a("    /* Staging rows this thread owns, identical set for A and B. */")
    a(f"    const uint32_t unit_row = tid >> {lg_units}u;")
    a(f"    const uint32_t unit_k = (tid & {units - 1}u) * 8u;")
    a("    const uint32_t a_row0 = unit_row;")
    a("    const uint32_t b_row0 = unit_row;")
    a("")
    a("    const uint64_t a = params.a + (uint64_t)batch * params.a_batch_stride * 2u;")
    a("    const uint64_t b = params.b + (uint64_t)batch * params.b_batch_stride * 2u;")
    a("    const uint64_t c = params.c + (uint64_t)batch * params.c_batch_stride;")
    a("    const uint64_t d = params.d + (uint64_t)batch * params.d_batch_stride;")
    a("    const unsigned a_shared = hmma_smem_base(a_stage);")
    a("    const unsigned b_shared = hmma_smem_base(b_stage);")
    a("")
    for i in range(MT):
        for j in range(NT):
            a(f"    float acc{i}{j}_0 = 0.0f, acc{i}{j}_1 = 0.0f,"
              f" acc{i}{j}_2 = 0.0f, acc{i}{j}_3 = 0.0f;")
    a("")
    if SC0:
        a("    const unsigned zero_q[4] = {0u, 0u, 0u, 0u};")
    for bank in range(NBANKS):
        for u in range(a_units):
            a(f"    unsigned aq{bank}{u}[4];")
        for u in range(b_units):
            a(f"    unsigned bq{bank}{u}[4];")
    a("")

    def rows(prefix, u):
        return prefix if u == 0 else f"{prefix} + {u * row_step}u"

    def gather_a(indent, kexpr, bank=0):
        if NOGLOBAL:
            return
        pad = " " * indent
        for u in range(a_units):
            a(pad + f"hmma_gather(a, params.m, row0 + {rows('a_row0', u)},"
                    " params.a_row_stride,")
            a(pad + f"            {kexpr} + unit_k, params.k, aq{bank}{u});")

    def gather_b(indent, kexpr, bank=0):
        if NOGLOBAL:
            return
        pad = " " * indent
        if b_pred:
            a(pad + f"if (tid < {b_lanes}u) {{")
            pad = pad + "    "
        for u in range(b_units):
            a(pad + f"hmma_gather(b, params.n, col0 + {rows('b_row0', u)},"
                    " params.b_col_stride,")
            a(pad + f"            {kexpr} + unit_k, params.k, bq{bank}{u});")
        if b_pred:
            a(" " * indent + "}")

    def scatter(indent, bank=0, off_a="", off_b=""):
        if NOSC:
            return
        pad = " " * indent
        oa = (off_a + " + ") if off_a else ""
        ob = (off_b + " + ") if off_b else ""
        for u in range(a_units):
            a(pad + f"hmma_scatter(&a_stage[({oa}{rows('a_row0', u)}) * HMMA_PITCH"
                    f" + unit_k], {'zero_q' if SC0 else f'aq{bank}{u}'});")
        bpad = pad + "    " if b_pred else pad
        if b_pred:
            a(pad + f"if (tid < {b_lanes}u) {{")
        for u in range(b_units):
            a(bpad + f"hmma_scatter(&b_stage[({ob}{rows('b_row0', u)}) * HMMA_PITCH"
                    f" + unit_k], {'zero_q' if SC0 else f'bq{bank}{u}'});")
        if b_pred:
            a(pad + "}")

    def load_frags(indent, ks, slot):
        pad = " " * indent
        if LDMATRIX:
            a(pad + f"hmma_ldmatrix_x4(a_lane + {2 * ks}u, &a0x0_{slot},"
                    f" &a0x1_{slot}, &a1x0_{slot}, &a1x1_{slot});")
            a(pad + f"hmma_ldmatrix_x4(b_lane + {2 * ks}u, &b0x0_{slot},"
                    f" &b1x0_{slot}, &b2x0_{slot}, &b3x0_{slot});")
            return
        for i in range(MT):
            for half, delta in ((0, 0), (1, 8)):
                a(pad + f"a{i}x{half}_{slot} = "
                         f"hmma_ld_shared_u32(a_addr{i}x{half} + {2 * ks}u);")
        for j in range(NT):
            a(pad + f"b{j}x0_{slot} = hmma_ld_shared_u32(b_addr{j} + {2 * ks}u);")

    def issue_mma(indent, slot):
        pad = " " * indent
        for i in range(MT):
            for j in range(NT):
                a(pad + f"hmma_mma(&acc{i}{j}_0, &acc{i}{j}_1, &acc{i}{j}_2,"
                        f" &acc{i}{j}_3,")
                a(pad + f"         a{i}x0_{slot}, a{i}x1_{slot}, b{j}x0_{slot});")

    def compute(indent):
        pad = " " * indent
        steps = KTILE // 8
        if LDMATRIX:
            a(pad + "const unsigned lm_tile_row = (lane >> 3u) * 8u + (lane & 7u);")
            a(pad + "const unsigned a_lane = a_base + 2u * "
                     "((warp_m + lm_tile_row) * HMMA_PITCH);")
            a(pad + "const unsigned b_lane = b_base + 2u * "
                     "((warp_n + lm_tile_row) * HMMA_PITCH);")
        else:
            for i in range(MT):
                for half, delta in ((0, 0), (1, 8)):
                    a(pad + f"const unsigned a_addr{i}x{half} = a_base + 2u * "
                             f"((warp_m + {i * 16 + delta}u + frag_row) * HMMA_PITCH"
                             " + frag_col);")
            for j in range(NT):
                a(pad + f"const unsigned b_addr{j} = b_base + 2u * "
                         f"((warp_n + {j * 8}u + frag_row) * HMMA_PITCH + frag_col);")
        names = (["a%dx%d_%d = 0u" % (i, half, slot) for slot in (0, 1)
                  for i in range(MT) for half in (0, 1)] +
                 ["b%dx0_%d" % (j, slot) for slot in (0, 1) for j in range(NT)])
        a(pad + "unsigned " + ", ".join(names) + ";")
        load_frags(indent, 0, 0)
        for step in range(steps):
            ks = step * 8
            if step + 1 < steps:
                load_frags(indent, ks + 8, (step + 1) & 1)
            a(pad + "/* k step %du */" % ks)
            issue_mma(indent, step & 1)

    def half(indent, kexpr, nxt, free):
        pad = " " * indent
        a(pad + f"if ({kexpr} + 2u * HMMA_KTILE < params.k) {{")
        gather_a(indent + 4, kexpr + " + 2u * HMMA_KTILE", free)
        gather_b(indent + 4, kexpr + " + 2u * HMMA_KTILE", free)
        a(pad + "}")
        compute(indent)
        a(pad + "hmma_block_sync();")
        a(pad + f"if ({kexpr} + HMMA_KTILE < params.k) {{")
        scatter(indent + 4, nxt)
        a(" " * (indent + 4) + "hmma_block_sync();")
        a(pad + "}")

    a("    if (params.alpha != 0.0f && params.k != 0) {")
    if DB:
        a("        /* 双缓冲：两片 smem bank 轮转，每步只付一个 barrier。")
        a("         * 拉数(下一片)→计算(当前片)→落到另一片，三者错开；")
        a("         * barrier 放在步末，保证下一轮覆盖当前片前所有人都读完了。 */")
        gather_a(8, "0u")
        gather_b(8, "0u")
        scatter(8, 0, off_a="0u", off_b="0u")
        a("        hmma_block_sync();")
        a("")
        a("        const uint32_t a_shared = hmma_smem_base(a_stage);")
        a("        const uint32_t b_shared = hmma_smem_base(b_stage);")
        a("        for (uint32_t k0 = 0u; k0 < params.k; k0 += HMMA_KTILE) {")
        a("            const uint32_t bank = (k0 / HMMA_KTILE) & 1u;")
        a("            const uint32_t nbank = bank ^ 1u;")
        a("            const uint32_t more = k0 + HMMA_KTILE < params.k;")
        a("            const uint32_t a_base = a_shared + bank * "
          f"({tile_m}u * HMMA_PITCH * 2u);")
        a("            const uint32_t b_base = b_shared + bank * "
          f"({tile_n}u * HMMA_PITCH * 2u);")
        a("            if (more) {")
        gather_a(16, "k0 + HMMA_KTILE")
        gather_b(16, "k0 + HMMA_KTILE")
        a("            }")
        compute(12)
        a("            if (more) {")
        scatter(16, 0, off_a=f"nbank * {tile_m}u * HMMA_PITCH",
                off_b=f"nbank * {tile_n}u * HMMA_PITCH")
        a("            }")
        a("            hmma_block_sync();")
        a("        }")
    elif PF2:
        a("        /* Prologue: slice 0 into bank 0 and shared memory, slice 1")
        a("         * into bank 1. Every load below is issued two compute slices")
        a("         * before the store that drains it. */")
        gather_a(8, "0u", 0)
        gather_b(8, "0u", 0)
        a("        if (params.k > HMMA_KTILE) {")
        gather_a(12, "HMMA_KTILE", 1)
        gather_b(12, "HMMA_KTILE", 1)
        a("        }")
        scatter(8, 0)
        a("        hmma_block_sync();")
        a("")
        a("        const uint32_t a_base = a_shared;")
        a("        const uint32_t b_base = b_shared;")
        a("        for (uint32_t k0 = 0u; k0 < params.k; k0 += 2u * HMMA_KTILE) {")
        half(12, "k0", 1, 0)
        a("            if (k0 + HMMA_KTILE < params.k) {")
        half(16, "k0 + HMMA_KTILE", 0, 1)
        a("            }")
        a("        }")
    else:
        a("        /* Prologue: slice 0 into registers, then into shared memory. */")
        gather_a(8, "0u")
        gather_b(8, "0u")
        scatter(8)
        if not NOSYNC:
            a("        hmma_block_sync();")
        a("")
        a("        const uint32_t a_base = a_shared;")
        a("        const uint32_t b_base = b_shared;")
        a("        for (uint32_t k0 = 0u; k0 < params.k; k0 += HMMA_KTILE) {")
        a("            const int more = k0 + HMMA_KTILE < params.k;")
        a("            /* Kick off the next slice's global loads, then multiply the")
        a("             * current one: the latency lands under the mma work. */")
        if not PF0:
            a("            if (more) {")
            gather_a(16, "k0 + HMMA_KTILE")
            gather_b(16, "k0 + HMMA_KTILE")
            a("            }")

        compute(12)
        if not NOSYNC:
            a("            hmma_block_sync();")
        a("            if (more) {")
        if PF0:
            gather_a(16, "k0 + HMMA_KTILE")
            gather_b(16, "k0 + HMMA_KTILE")
        scatter(16)
        if not NOSYNC:
            a("                hmma_block_sync();")
        a("            }")
        a("        }")
    if SC0:
        for bank in range(NBANKS):
            for u in range(a_units):
                a(f'        __asm__ volatile("" :: "r"(aq{bank}{u}[0]), "r"(aq{bank}{u}[1]),'
                  f' "r"(aq{bank}{u}[2]), "r"(aq{bank}{u}[3]));')
            for u in range(b_units):
                a(f'        __asm__ volatile("" :: "r"(bq{bank}{u}[0]), "r"(bq{bank}{u}[1]),'
                  f' "r"(bq{bank}{u}[2]), "r"(bq{bank}{u}[3]));')
    a("    }")
    a("")
    a("    /* ---- epilogue --------------------------------------------------- */")
    a("    const int e_want_c    = params.beta != 0.0f;")
    a("    const int e_has_bias  = (params.epilogue & 4u) != 0u;")
    a("    const int e_want_relu = (params.epilogue & 2u) != 0u;")
    a("    const float e_alpha = params.alpha;")
    a("    const float e_beta  = params.beta;")
    a("    const uint64_t e_cbase = e_want_c ? c : d;")
    a("    const uint64_t e_bbase = e_has_bias")
    a("        ? params.bias + (uint64_t)batch * params.bias_batch_stride : d;")
    a("    const uint32_t e_ctype = e_want_c ? params.c_type : params.d_type;")
    a("    const uint32_t e_btype = e_has_bias ? params.bias_type : params.d_type;")
    a("    const int e_full = (row0 + " + str(tile_m) + "u <= params.m) &&")
    a("                       (col0 + " + str(tile_n) + "u <= params.n);")
    a("")
    a("#define HMMA_STORE(ROW, COL, ACC)                                             \\")
    a("    do {                                                                      \\")
    a("        const uint64_t e_row = (uint64_t)(row0 + (ROW));                      \\")
    a("        const uint64_t e_col = (uint64_t)(col0 + (COL));                      \\")
    a("        const int e_ok = e_row < params.m && e_col < params.n;                \\")
    a("        const uint64_t e_cs = e_ok ? e_row * params.c_row_stride +            \\")
    a("                                     e_col * params.c_col_stride : 0u;       \\")
    a("        float e_v = e_alpha * (ACC);                                          \\")
    a("        if (e_want_c)                                                         \\")
    a("            e_v += e_beta * nvk_gemm_load(e_cbase, e_cs, e_ctype);            \\")
    a("        if (e_has_bias)                                                       \\")
    a("            e_v += nvk_gemm_load(e_bbase, e_ok ? e_row : 0u, e_btype);        \\")
    a("        if (e_want_relu) e_v = e_v < 0.0f ? 0.0f : e_v;                       \\")
    a("        if (e_ok)                                                             \\")
    a("            nvk_gemm_store(d, e_row * params.d_row_stride +                    \\")
    a("                               e_col * params.d_col_stride,                     \\")
    a("                            params.d_type, e_v);                                \\")
    a("    } while (0)")
    a("")
    a("#define HMMA_STORE_FULL(ROW, COL, ACC, BIAS)                                  \\")
    a("    do {                                                                      \\")
    a("        const uint64_t e_row = (uint64_t)(row0 + (ROW));                      \\")
    a("        const uint64_t e_col = (uint64_t)(col0 + (COL));                      \\")
    a("        float e_v = e_alpha * (ACC);                                          \\")
    a("        if (e_want_c)                                                         \\")
    a("            e_v += e_beta * nvk_gemm_load(                                    \\")
    a("                e_cbase, e_row * params.c_row_stride +                         \\")
    a("                         e_col * params.c_col_stride, e_ctype);                \\")
    a("        if (e_has_bias) e_v += (BIAS);                                        \\")
    a("        nvk_gemm_store(d, e_row * params.d_row_stride +                        \\")
    a("                           e_col * params.d_col_stride, params.d_type, e_v);   \\")
    a("    } while (0)")
    a("")
    a("    if (e_full && !e_want_relu) {")
    n_bias = 2 * MT
    a("        float e_bias[" + str(n_bias) + "];")
    a("        if (e_has_bias) {")
    for bi in range(n_bias):
        a(f"            e_bias[{bi}] = nvk_gemm_load(e_bbase, (uint64_t)(row0 + warp_m + frag_row + {bi * 8}u), e_btype);")
    a("        }")
    for i in range(MT):
        for j in range(NT):
            row_base = f"warp_m + {i * 16}u + frag_row"
            col_base = f"warp_n + {j * 8}u + frag_col"
            a(f"        HMMA_STORE_FULL({row_base}, {col_base}, acc{i}{j}_0, e_bias[{i*2}]);")
            a(f"        HMMA_STORE_FULL({row_base}, {col_base} + 1u, acc{i}{j}_1, e_bias[{i*2}]);")
            a(f"        HMMA_STORE_FULL({row_base} + 8u, {col_base}, acc{i}{j}_2, e_bias[{i*2+1}]);")
            a(f"        HMMA_STORE_FULL({row_base} + 8u, {col_base} + 1u, acc{i}{j}_3, e_bias[{i*2+1}]);")
    a("    } else {")
    for i in range(MT):
        for j in range(NT):
            row_base = f"warp_m + {i * 16}u + frag_row"
            col_base = f"warp_n + {j * 8}u + frag_col"
            a(f"        HMMA_STORE({row_base}, {col_base}, acc{i}{j}_0);")
            a(f"        HMMA_STORE({row_base}, {col_base} + 1u, acc{i}{j}_1);")
            a(f"        HMMA_STORE({row_base} + 8u, {col_base}, acc{i}{j}_2);")
            a(f"        HMMA_STORE({row_base} + 8u, {col_base} + 1u, acc{i}{j}_3);")
    a("    }")
    a("#undef HMMA_STORE")
    a("#undef HMMA_STORE_FULL")
    a("}")
    a("")
    a(f"extern \"C\" __global__ void __attribute__((launch_bounds({threads}, {occ})))")
    a(f"nvk_cublaslt_gemm_hmma{tag}(nvk_cublaslt_gemm_params params)")
    a("{")
    a(f"    {body}(params);")
    a("}")
    a("")
    a("/* Classic cuBLAS ABI bridge (libcublas calls it as tinyblas_gemm_hmma).")
    a(" * opA == 1 means A is m rows of k contiguous halves, opB == 0 means B is")
    a(" * n rows of k contiguous halves, and C/D element (m, n) sits at")
    a(" * m * 1 + n * ldc: exactly the strides this body stages. */")
    a(f"extern \"C\" __global__ void __attribute__((launch_bounds({threads}, {occ})))")
    a(f"tinyblas_gemm_hmma{tag}(const void *a_pointer, const void *b_pointer,")
    a("                   void *c_pointer, int m, int n, int k, int lda, int ldb,")
    a("                   int ldc, float alpha, float beta, int op_a, int op_b,")
    a("                   int input_dtype, int output_dtype)")
    a("{")
    a("    nvk_cublaslt_gemm_params params;")
    a("    params.a = (uint64_t)(uintptr_t)a_pointer;")
    a("    params.b = (uint64_t)(uintptr_t)b_pointer;")
    a("    params.c = (uint64_t)(uintptr_t)c_pointer;")
    a("    params.d = (uint64_t)(uintptr_t)c_pointer;")
    a("    params.m = (uint32_t)m;")
    a("    params.n = (uint32_t)n;")
    a("    params.k = (uint32_t)k;")
    a("    params.batch_count = 1u;")
    a("    params.a_type = (uint32_t)input_dtype;")
    a("    params.b_type = (uint32_t)input_dtype;")
    a("    params.c_type = (uint32_t)output_dtype;")
    a("    params.d_type = (uint32_t)output_dtype;")
    a("    params.a_row_stride = (uint64_t)lda;")
    a("    params.a_col_stride = 1u;")
    a("    params.a_batch_stride = 0u;")
    a("    params.b_row_stride = 1u;")
    a("    params.b_col_stride = (uint64_t)ldb;")
    a("    params.b_batch_stride = 0u;")
    a("    params.c_row_stride = 1u;")
    a("    params.c_col_stride = (uint64_t)ldc;")
    a("    params.c_batch_stride = 0u;")
    a("    params.d_row_stride = 1u;")
    a("    params.d_col_stride = (uint64_t)ldc;")
    a("    params.d_batch_stride = 0u;")
    a("    params.alpha = alpha;")
    a("    params.beta = beta;")
    a("    params.bias = 0u;")
    a("    params.bias_batch_stride = 0u;")
    a("    params.bias_type = 0u;")
    a("    params.epilogue = 1u;")
    a("    (void)op_a;")
    a("    (void)op_b;")
    a(f"    {body}(params);")
    a("}")
    a("")
    a("/* Batched classic cuBLAS ABI bridge: one launch covers the whole")
    a(" * strided batch (blockIdx.z picks the matrix).  stride_a/stride_b are")
    a(" * in f16 elements, stride_c in output elements; the kernel consumes")
    a(" * A/B batch strides in elements and C/D batch strides in bytes. */")
    a(f"extern \"C\" __global__ void __attribute__((launch_bounds({threads}, {occ})))")
    a(f"tinyblas_gemm_hmma{tag}_batched(const void *a_pointer, const void *b_pointer,")
    a("                   void *c_pointer, int m, int n, int k, int lda, int ldb,")
    a("                   int ldc, float alpha, float beta, int op_a, int op_b,")
    a("                   int input_dtype, int output_dtype,")
    a("                   long long stride_a, long long stride_b,")
    a("                   long long stride_c, int batch_total)")
    a("{")
    a("    nvk_cublaslt_gemm_params params;")
    a("    const unsigned long long c_element = output_dtype == 1 ? 2ull : 4ull;")
    a("    params.a = (uint64_t)(uintptr_t)a_pointer;")
    a("    params.b = (uint64_t)(uintptr_t)b_pointer;")
    a("    params.c = (uint64_t)(uintptr_t)c_pointer;")
    a("    params.d = (uint64_t)(uintptr_t)c_pointer;")
    a("    params.m = (uint32_t)m;")
    a("    params.n = (uint32_t)n;")
    a("    params.k = (uint32_t)k;")
    a("    params.batch_count = (uint32_t)batch_total;")
    a("    params.a_type = (uint32_t)input_dtype;")
    a("    params.b_type = (uint32_t)input_dtype;")
    a("    params.c_type = (uint32_t)output_dtype;")
    a("    params.d_type = (uint32_t)output_dtype;")
    a("    params.a_row_stride = (uint64_t)lda;")
    a("    params.a_col_stride = 1u;")
    a("    params.a_batch_stride = (uint64_t)stride_a;")
    a("    params.b_row_stride = 1u;")
    a("    params.b_col_stride = (uint64_t)ldb;")
    a("    params.b_batch_stride = (uint64_t)stride_b;")
    a("    params.c_row_stride = 1u;")
    a("    params.c_col_stride = (uint64_t)ldc;")
    a("    params.c_batch_stride = (uint64_t)stride_c * c_element;")
    a("    params.d_row_stride = 1u;")
    a("    params.d_col_stride = (uint64_t)ldc;")
    a("    params.d_batch_stride = (uint64_t)stride_c * c_element;")
    a("    params.alpha = alpha;")
    a("    params.beta = beta;")
    a("    params.bias = 0u;")
    a("    params.bias_batch_stride = 0u;")
    a("    params.bias_type = 0u;")
    a("    params.epilogue = 1u;")
    a("    (void)op_a;")
    a("    (void)op_b;")
    a(f"    {body}(params);")
    a("}")
    a("")
    return w, smem_kb


def emit():
    w = []
    a = w.append
    a("/* f16 tensor-core GEMM for sm_75 (generated by gen_hmma_reg.py).")
    a(" *")
    a(" * Two block shapes are shipped; the host picks by n (wide for n >= "
      "HMMA_WIDE_MIN_N).")
    a(" * k is sliced 32 halves deep in one smem buffer, gathered into registers")
    a(" * first so the global loads overlap the previous slice's mma work instead")
    a(" * of stalling at the barrier.")
    a(" */")
    a('#include "gemm_abi.h"')
    a('#include "gemm_device_helpers.h"')
    a("")
    a("#include <stdint.h>")
    a("")
    a("#define HMMA_SHARED __attribute__((shared))")
    a("#define HMMA_ALIGN __attribute__((aligned(16)))")
    a(f"#define HMMA_KTILE {KTILE}")
    a(f"#define HMMA_PITCH {PITCH}")
    a(f"#define HMMA_UNITS {UNITS}")
    a('#define hmma_block_sync() __asm__ volatile("bar.sync 0;" : : : "memory")')
    a("")
    a("static __attribute__((device, always_inline)) unsigned")
    a("hmma_smem_base(const void *pointer)")
    a("{")
    a("    unsigned long long address;")
    a('    __asm__ volatile("cvta.to.shared.u64 %0, %1;" : "=l"(address) : "l"(pointer));')
    a("    return (unsigned)(address & 0xffffffffu);")
    a("}")
    a("")
    a("static __attribute__((device, always_inline)) unsigned")
    a("hmma_ld_shared_u32(unsigned address)")
    a("{")
    a("    unsigned value;")
    a('    __asm__("ld.shared.u32 %0, [%1];" : "=r"(value) : "r"(address));')
    a("    return value;")
    a("}")
    a("")
    a("/* One ldmatrix.x4 feeds four 8x8 tiles: for A that is rows 0-7/8-15/16-23/")
    a(" * 24-31 of the warp tile at the current k step, for B the four n chunks. */")
    a("static __attribute__((device, always_inline)) void")
    a("hmma_ldmatrix_x4(unsigned address, unsigned *r0, unsigned *r1,")
    a("                 unsigned *r2, unsigned *r3)")
    a("{")
    a('    __asm__ volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16"')
    a('                 " {%0, %1, %2, %3}, [%4];"')
    a('                 : "=r"(*r0), "=r"(*r1), "=r"(*r2), "=r"(*r3)')
    a('                 : "r"(address));')
    a("}")
    a("")
    a("static __attribute__((device, always_inline)) void")
    a("hmma_ldmatrix_x4_trans(unsigned address, unsigned *r0, unsigned *r1,")
    a("                       unsigned *r2, unsigned *r3)")
    a("{")
    a('    __asm__ volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16"')
    a('                 " {%0, %1, %2, %3}, [%4];"')
    a('                 : "=r"(*r0), "=r"(*r1), "=r"(*r2), "=r"(*r3)')
    a('                 : "r"(address));')
    a("}")
    a("")
    a("/* Gather eight halves of one row (A row or B row) that start kstart halves")
    a(" * into the row. In range this is a single 16-byte load; a partial tail or")
    a(" * an out-of-range row falls back to per-half loads with zero padding, so")
    a(" * every m/n/k boundary is safe without a separate edge kernel. */")
    a("static __attribute__((device, always_inline)) void")
    a("hmma_gather(uint64_t base, uint64_t rows, uint64_t row, uint64_t row_stride,")
    a("            uint64_t kstart, uint64_t k, unsigned *q)")
    a("{")
    a("    const uint64_t index = " + ("kstart" if FIXROW else "row * row_stride + kstart") + ";")
    a("    if (row < rows && kstart + 7u < k) {")
    a('        __asm__ volatile("ld.global' + LOADOP + '.v4.u32 {%0, %1, %2, %3}, [%4];"')
    a('                     : "=r"(q[0]), "=r"(q[1]), "=r"(q[2]), "=r"(q[3])')
    a("                     : \"l\"(base + 2u * index));")
    a("        return;")
    a("    }")
    a("    q[0] = q[1] = q[2] = q[3] = 0u;")
    a("    if (row >= rows)")
    a("        return;")
    a("    for (uint32_t e = 0; e < 8u && kstart + e < k; ++e) {")
    a("        const unsigned half = ((const uint16_t *)(uintptr_t)base)[index + e];")
    a("        q[e >> 1] |= half << ((e & 1u) * 16u);")
    a("    }")
    a("}")
    a("")
    a("/* One 16-byte store: PITCH is 40 halves (80 bytes), so every row start and")
    a(" * every k unit stays 16-byte aligned and a single st.shared.v4 suffices. */")
    a("static __attribute__((device, always_inline)) void")
    a("hmma_scatter(uint16_t *dst, const unsigned *q)")
    a("{")
    a("    unsigned address;")
    a('    __asm__ volatile("cvta.to.shared.u64 %0, %1;" : "=l"(address) : "l"(dst));')
    a("    address &= 0xffffffffu;")
    a('    __asm__ volatile("st.shared.v4.u32 [%0], {%1, %2, %3, %4};"')
    a('                 : : "r"(address), "r"(q[0]), "r"(q[1]), "r"(q[2]), "r"(q[3])')
    a("                 : \"memory\");")
    a("}")
    a("")
    a("static __attribute__((device, always_inline)) void")
    a("hmma_mma(float *d0, float *d1, float *d2, float *d3,")
    a("         unsigned a0, unsigned a1, unsigned b0)")
    a("{")
    a('    __asm__("mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 "')
    a('            "{%0, %1, %2, %3}, {%4, %5}, {%6}, {%0, %1, %2, %3};"')
    a('            : "+f"(*d0), "+f"(*d1), "+f"(*d2), "+f"(*d3)')
    a('            : "r"(a0), "r"(a1), "r"(b0));')
    a("}")
    a("")

    info = []
    for tag, tile_m, tile_n, threads, occ in CONFIGS:
        lines, smem_kb = emit_body(tag, tile_m, tile_n, threads, occ)
        w.extend(lines)
        info.append((tag or "wide", tile_m, tile_n, threads, occ, smem_kb))
    return "\n".join(w) + "\n", info


if __name__ == "__main__":
    text, info = emit()
    open("gemm_hmma.cu", "w").write(text)
    for tag, tile_m, tile_n, threads, occ, smem_kb in info:
        print("wrote gemm_hmma.cu: %-5s tile %dx%d, %d threads, %.1f KiB smem, "
              "launch_bounds(%d, %d)" % (tag, tile_m, tile_n, threads, smem_kb,
                                         threads, occ))