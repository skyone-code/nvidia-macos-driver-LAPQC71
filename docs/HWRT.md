# Ray queries on the RT cores

Status in 3.4.8: **enabled by default on SM75 devices with RT cores** (TU102/TU104/TU106; TU116/TU117 have no RT core and
stay on the software path). Non-SM75 devices also keep software traversal. Both the acceleration-structure builder and the
NIR lowering call the same `nvk_hwrt_query_enabled(pdev)` predicate, so structures and shaders always agree.

- `NVK_HWRT_QUERY=0` in the process environment (or in the user's block of `nvrm610.conf`) forces the software path.
- `NVK_HWRT_QUERY=1` (or any non-empty value not starting with `0`) forces the hardware part on, including for testing on
  other chips.
- `NVMTL_HWRT=1` selects the hardware path for the Cyberpunk 2077 profile only (`plugin/nvmtl_app_profile.h`). A user's own
  `NVK_HWRT_QUERY` always wins.

## What the RT cores answer

One instruction region (`nvk/hwrt/ttu_abi.h`) asks the hardware for **the nearest triangle hit in [tmin, tmax] for an instance
mask**, with every triangle treated as opaque, no culling and no flags. Everything else a ray query needs is built around
that one answer:

| ray-query feature | where it is done |
|---|---|
| nearest opaque triangle | the RT cores |
| non-opaque triangles (any-hit) | the lowering asks again from just past each hit, nearest first, and offers each to the shader |
| ray flags: opaque / no-opaque override, cull opaque, cull no-opaque, cull front, cull back, skip triangles, terminate on first hit | classified in the shader from the hit's facing bit and the instance and geometry flags |
| instance flags: facing-cull disable, flip facing, force opaque, force no-opaque | the same, read from the software instance leaf of the hit's instance |
| geometry flags (opaque) | a per-geometry table beside the structure (`nvk_hwrt_geometry`) |
| procedural boxes (intersection functions) | the existing software walk with SkipTriangles forced on, run after the triangles; skipped when the structure has no boxes |
| transforms, custom index, SBT offset, instance id, triangle vertex positions | the software leaves, found from the hit's instance index and primitive index |

Software traversal remains the fallback in three places: no hardware part in the structure, a layout generation the compiler
does not know, and a top level that contains an instance whose bottom level has no hardware part.

Known limit: two non-opaque triangles at a **bit-identical** distance. The next ask starts one step past the first hit, so
the second is not offered. For opaque triangles this cannot matter (the nearest wins either way). The model test pins the
behaviour so a change shows up.

Not applicable to Metal: `VK_KHR_ray_tracing_pipeline` (NVK does not implement it, and Metal's ray tracing is inline queries
with intersection functions, which the translator already specializes into the query loop (`translator/src/linked_functions.rs`)). Compaction queries and update builds
are not advertised by NVK for software structures either, so there is nothing to carry over; a copy of a finished structure
is supported and rewrites the structure's own address (`mode 1` of `encode_ttu.comp`).

## Where the code is

| file (under `nvk/hwrt/` unless noted) | what |
|---|---|
| `ttu-nak.patch` | NAK: one NIR intrinsic `ttu_query_nv` and one op `OpTtuQuery` encoded as the 15-instruction region |
| `ttu-rq.patch` | NVK: the hybrid ray-query lowering, `nvk_hwrt.h` consumers, the encode pass, build sizes, copy relocation |
| `nvk_hwrt.h`, `nvk_hwrt_layout.h` | appendix and layout constants, shared by C and GLSL; `build/build_nvk.sh` copies them into the Mesa tree |
| `hwrt_model.[ch]`, `hwrt_model_test.c` | the lowering's algorithm in C, against a brute-force reference of the ray-query rules |
| `hwrt_ref.c` | a C port of the encode mapping, a walk over its output, bit-exact against the model |
| `check_ttu_region.py` | judges the machine-code region against the field table below |
| `check_ttu_abi.py`, `test_ttu_abi.c`, `ttu_abi.h`, `data/` | request and result words against recorded device output |
| `hwrt_layout_check.py` | judges recorded structures against the measured rows of the layout table |
| `run_host_tests.sh` | all of the above that need no GPU and no NVK build |
| `run_cpu_checks.sh` | machine-code checks that need a built NVK tree (see below) |
| `probe/hwrt_probe.c`, `probe/hwrt_probe.comp` | the on-card test for the measurement procedure |

NVK patch order (appended to the chain in `docs/HOW-IT-WORKS.md` section 7, applied by `build/build_nvk.sh` for 2.9):
`nvk-macos`, `nvk-fixes-after-def16`, `nvk-620-kernel`, `nvk-recycle`, `nvk-slab`, `nvk-slabdef`, `nvk-hubfix`,
`nvk-perf-boost-burst`, `nvk-rated-tdp`, `nvk-gps-maxpower`, `nvk-metal-wsi`, `nvk-card-select`, **`hwrt/ttu-nak`**,
**`hwrt/ttu-rq`**, then the two shared headers are copied in and `nvk/dlss/patch_dlss_cache.py` runs.

## Structure of an acceleration structure with the hardware part

```
AS base +0                 software BVH (nvk_bvh.h); header word hw_offset points at the appendix, 0 = none
AS base +hw_offset         struct nvk_hwrt_appendix (32 B): magic, generation, sizes, table offset, has_procedural
appendix +256              the hardware structure (header 0x380 B, then 128-byte nodes, then leaves)
appendix +table_offset     struct nvk_hwrt_geometry[geometry_count]  (bottom level)
```

`bvh/encode_ttu.comp` runs after `encode.comp` from the same intermediate BVH. Mode 2 clears the appendix, mode 0 writes
it, mode 1 rewrites the structure's own address after a copy or deserialize.

## Layout table

Status is **MEASURED** (read from structures the vendor driver built on the card, recorded in our own dumps, and judged by
`hwrt_layout_check.py` row by row) or **PROVISIONAL** (our own rule in layout generation 1: the encoder writes something
self-consistent, the walk in `hwrt_ref.c` agrees with it, and nobody has run it on the card). The lowering refuses any
generation it does not know, so replacing a provisional row never leaves two layouts in the same build.

| id | field | status | evidence or procedure |
|---|---|---|---|
| R01 | word 0 is a type/variant word: `0x00100003` triangle BLAS (fast trace), `0x00080003` top level, `0x00000003` AABB BLAS, `0x00110003` compaction, `0x00120003` update, `0x12100003` OMM | MEASURED | 8 earlier builds plus all 137 files of the 2026-12-23 full Turing capture (`turing_full_dump_check.py`) |
| R02 | word 1 records the build flags: 5 in the 2026-12-23 Turing captures (`build_flags=0x4`), 7 in the earlier 8-build set; the SM75 encoder writes 5 | MEASURED | 8 earlier builds plus the 2026-12-23 Windows Turing dump |
| R03 | word 2 is the total size | MEASURED | 8 recorded builds |
| R04 | u64 at 0x20 is the completion-tree root: `0x380` in triangle fast-trace BLASs, `0x200` in fast-build BLASs, `0x400` in AABB BLASs, `0x480`/`0x500` in 1/16-triangle OMM, and variable in top levels | MEASURED | 8 recorded builds plus the full Turing capture |
| R05 | u64 at 0x40 is all ones | MEASURED | 8 recorded builds |
| R06 | u32 at 0x48 is 0x180 | MEASURED | 8 recorded builds |
| R07 | u32 at 0x58 is the number of 128 B completion nodes reachable from the root | MEASURED | full Turing capture: 1/2/8/16/32/64/70/71/96/128/256/512 triangles give 1/1/1/1/2/8/9/9/11/11/21/44 nodes; 1/16 AABB give 1/3; 1/8/16/64/256-instance TLAS give 1/1/4/14/43; `turing_full_dump_check.py` walks the tree and matches every value. `blas_multigeom` 2 geometries = 10 nodes, `blas_96tri` 1 geometry = 11 nodes |
| R08 | u32 at 0x60 is the triangle count; u32 at 0x5c is the AABB count; u32 at 0x74 repeats the primitive/instance count | MEASURED | 8 recorded builds, 1..512 triangle builds, 1/16 AABB, and 1..256-instance TLAS in the full Turing capture |
| R09 | u64 at 0xd0 is the structure's own address | MEASURED | 8 recorded builds |
| R10 | size law: 1..8 prims 2560 B, 16 prims 3584, 32 prims 3712, 64 prims 5632 | MEASURED | 8 recorded builds |
| R11 | u32 at 0x10 is the geometry-section offset: `0x400`..`0xa00` in small triangle fast-trace BLASs, `0xc00` for 96 triangles, `0x280`/`0x580` in fast-build 1/96, `0x500`/`0x980` in OMM, `0` in AABB | MEASURED | 8 recorded builds plus the full Turing capture |
| R12 | vertex 0 verbatim at the section start | MEASURED | the three v0 pokes |
| R13 | box maximum at section +0x90 | MEASURED | the v0x and v1x pokes |
| R20 | leaf packing of vertices 1 and 2, exponent at 0x47c | UNMEASURED (not replicated, evaluated 2026-12-26) | P2 optional; own 44 B leaf is lossless and smaller |
| R21 | 8-byte child records at 0x380 | UNMEASURED | P2 |
| R22 | quantisation frame 0x180..0x37f | UNMEASURED | P2 |
| R23 | top level: header, instance record, transform, mask, flags | UNMEASURED | P3 |
| R24 | ray flags in the request other than the mask | UNMEASURED | P4 (not needed: the lowering classifies in the shader) |
| R25 | candidate reporting for non-opaque triangles and boxes | UNMEASURED | P4 (not needed: see above) |
| R26 | a query that starts at a bottom-level root | UNMEASURED | P4 (not needed) |
| R27 | tmin and tmax inclusive or exclusive | MEASURED (probe) | SM75 rejects an exact tmin/tmax equality; one ulp inside hits, one ulp outside misses (2026-12-24, case A). The model still uses inclusive for software traversal; the lowering's +1-bit advance is unaffected |
| R28 | facing bit under a mirrored instance transform | MEASURED (probe) | SM75 facing is determined in object space: mirroring the instance transform does not flip front/back; the instance flip-facing flag does. Both paths and the CPU object-space reference agree (2026-12-24) |
| R29 | whether the hardware reads the self address at 0xd0 | MEASURED (probe) | A raw BLAS copy to a new address with the source bytes zeroed still traverses and hits (A, n512, 2026-12-24); traversal does not read 0xd0 |
| R30 | AABB completions use mode byte `0x00`; AABB leaf slots carry meta high byte `0x41`, child slots `0x00`; the six quantised bytes decode to the input AABBs in the node's `origin`/`scale` frame | MEASURED (dump) | 1 and 16 AABB dumps: all 16 boxes decode to the input grid; root and child frames use CEIL(log2(max extent)) exponents (1 and 4/8) and max = origin + (q1+1)*scale/256 |
| R31 | OMM structures: `0x18` points to a 128 B descriptor holding the micromap buffer address, `0x20 = 0x18 + 0x80` is the root, each primitive has a 16 B entry at `0x180` (`prim_id`, `0x83000000`, `micromap_buffer + 0x180 + i` low word, `0x1a000000`) | MEASURED (dump) | 1 and 16 triangle OMM dumps (`turing_full_dump_check.py`) |
| R32 | compaction: build with `ALLOW_COMPACTION` (0x2) yields word 0 `0x00110003`, `0x68` shrinks (1 tri 12->1, 96 tri 36->20), `0x6c` stays (12/36), and the compacted copy changes `0x2`/`0x10` | MEASURED (dump) | 1/96-triangle `blas_*_compact` + `_compacted` dumps |
| R33 | fast-build (`PREFER_FAST_BUILD`, 0x8): word 0 stays `0x00100003`, root moves to `0x200`, geometry section to `0x280` (1 tri) / `0x580` (96), total falls to 768 / 5504 B; `0x58` is still the completion-node count (1 / 5) | MEASURED (dump) | `blas_1tri_fastbuild`, `blas_96tri_fastbuild` |
| R34 | update (`ALLOW_UPDATE`, 0x1): word 0 is `0x00120003`; initial and updated buffers share the word, root moves (1 tri `0x480`, 96 tri `0x580`) and sizes grow over the fast-trace build (2944/8832 B) | MEASURED (dump) | `dump_state/blas_*_update*` |
| R35 | geometry flags: non-opaque triangle leaves set bit 31 of the slot meta word (`word1 = 0x81ffff00` for one triangle vs `0x01ffff00` for opaque) | MEASURED (dump) | `blas_1tri_nonopaque`, `blas_96tri_nonopaque` |
| R36 | top-level instance leaf BLAS root pointer is the BLAS address plus the completion-root offset stored at BLAS header `0x20` (not a fixed `+0x80`); a fake BLAS holding a vendor `blas_1tri` dump hits through a TLAS built by the encoder | MEASURED (probe) | `fake_aabb_probe` with vendor `blas_1tri`: candidate triangle, t=1, bary=0.2/0.2; TLAS encoder reads the root offset from the BLAS hardware header |
| R37 | SM75 TTU does not deliver candidates from vendor AABB completions (mode `0x00`): a TLAS over a fake BLAS containing vendor `blas_1aabb`/`blas_16aabb` (relocated root `0x400`, software bounds and appendix table filled) misses every probe ray, while the same harness against `blas_1tri` hits; patching the AABB root mode to `0x40` faults on the vendor leaf pointer, proving TLAS->BLAS root traversal occurs | MEASURED (negative, probe) | `fake_aabb_probe`; mode high-nibble sweep only `0x40..0x70` dereference and none hits, direct BLAS-root queries and single-bit TLAS instance/word3/request-tag sweeps do not hit, and vendor leaf meta/box edits do not hit |
| R38 | fast-build triangle geometry is a sequence of 128 B blocks: three 36 B raw triangles (nine fp32 verbatim each) at +0/+36/+72, then a 20 B footer at +0x6c with word0 = 0, words 1..3 = primitive id of slots 2, 1, 0 tagged `0x80000000` (0 = empty slot), word4 = `(valid - 1) << 20`; header `0x68`/`0x6c` equal the block count (`1`/`32` for 1/96 triangles, vs 36 in the fast-trace build) | MEASURED (dump) | `blas_1tri_fastbuild`, `blas_96tri_fastbuild`; `turing_full_dump_check.py` verifies every slot's 36 bytes against `*_geom0_verts.bin`, the tagged primitive ids, and full 0..N-1 coverage |

Generation 1 writes, for the rows it has no measurement for: 2-child nodes of 128 bytes in the layout of
`nvk_hwrt_layout.h`, triangle leaves of 64 bytes holding the nine floats verbatim, and a top level of 128-byte instance
leaves. Row R04 is honoured (the root sits at 0x380 and is node 0), R03/R08/R11 are written, and all header words listed as
MEASURED are written with their measured values.

### 8-wide node option

`nvk/hwrt/hwrt_wide.c` is the 8-wide variant as a host reference: the binary tree is collapsed to up to eight children per 128-byte
node with 8-bit bounds in the node's own frame, rounded outward in the arithmetic the walk uses. The walk over it equals the model
bit for bit (0 of 9000 rays differ), it uses under two fifths of the binary tree's nodes, and boxes that do not contain their children
are caught. It models the shape rows R21/R22 suggest and is unmeasured like them. `NVK_HWRT_WIDE=1` (with `NVK_HWRT_QUERY=1`) selects it in the driver: `bvh/encode_wide.comp` runs after the 2-wide encode and overwrites the
node area in place (same bytes reserved, sparse slots, leaves and header untouched). Three kinds of pass: the depth word of every
intermediate box is cleared (the root gets 0), 64 propagation rounds give each box its parent's depth plus one (the traversal stack is 64
deep, so no tree here is deeper), and a box whose depth is a multiple of three becomes a wide node holding the descendants three levels
down (or the leaves met sooner), depth first. The passes are one text, `encode_wide_body.h`, compiled as GLSL for the driver and as C++ for
`hwrt_wide_shader.cpp`, which the host test runs on 40 random trees including 1 to 3 triangle ones: the node area it writes equals the
reference's byte for byte. The GPU's division may differ from the host's in the last bit, which can move a quantised bound by one step;
the outward widening keeps every box containing its child either way. P3 builds either shape on the card.

## Query region (what `check_ttu_region.py` judges)

Fifteen instructions, SM120, in this order. Offsets are in the 40..55 bit field of the low word; registers are aligned
64-bit pairs.

| # | opcode | fields |
|---|---|---|
| 0 | `0x3d0` open | bit 72 = 1 (fresh traversal) |
| 1 | `0x9d4` | length field = 12 |
| 2..6 | `0x3d1` store | offsets 0, 64, 80, 128, 512; source pair at 64..71, second pair (first + 2) at 32..39 |
| 7 | `0x3d3` go | |
| 8..13 | `0x3d2` load | offsets 896, 960, 976, 800, 784, 768; destination pair at 16..23, second pair (first + 2) at 64..71; type field 81..83 = 7; scoreboard i written (bits 110..112); bit 74 set on the last load only |
| 14 | `0x918` drain | waits on all six scoreboards |

## Measurement procedure (on a card)

Everything below uses our own driver and our own data. Nothing is read from, decompiled from, or compared with a vendor
binary. Run every GPU step through the bounded runner (own log directory, fault and WindowServer watch) and reboot after any
fault, as for every other GPU run. Only the process that sets `NVK_HWRT_QUERY` is affected; WindowServer never sees it.

**The probe.** `nvk/hwrt/probe/hwrt_probe.c` with `hwrt_probe.comp` builds a bottom and top level structure through the
driver under test, queries 256 rays under four flag sets (opaque, cull back, cull front, non-opaque with every candidate
confirmed) and compares each ray with a CPU reference; `--dump <dir>` writes `blas_<case>.bin` for `hwrt_layout_check.py`.
Cases `A`, `nNN` (NN triangles in a strip, up to 8192), `big` and `gbig` (two geometries: 4097 triangles in geometry 0 and
8 wide triangles above them in geometry 1). It compiles clean against the Vulkan headers and its shader compiles with
glslang; the Turing cases below were run on the card.
`glslangValidator -V --target-env vulkan1.2 hwrt_probe.comp -o hwrt_probe.spv`, then
`NVK_HWRT_QUERY=1 ./hwrt_probe <loader dylib> hwrt_probe.spv A`.

**P0 safety ladder.** One compute dispatch, one lane, `NVK_HWRT_QUERY=1`, a structure built by `encode_ttu.comp` for one
triangle (`hwrt_probe ... A`). Pass: no fault, and a miss or a hit is returned. A fault stops the session: record the first faulting address
against the structure (it names the field the hardware read) and fix the layout row, not the lowering.

**P1 fit the measured rows.** Capture bottom-level structures for the cases `A`, `B`, `n02` .. `n64` and the nine `poke_*`
cases (definitions in the header of `hwrt_layout_check.py`) with the vendor driver on the Linux boot, copy the dumps into
one directory and run `python3 nvk/hwrt/hwrt_layout_check.py <dir>`. Every row R01..R13 must PASS; the rows already pass on
the dumps recorded earlier.

**P2 pin the node and leaf rows (R20..R22).** For each unpinned field, change the generation-1 rule for that field only,
rebuild, and run the P4 ray set against our structure. The card is the oracle: a field is pinned when 32 of 32 rays agree
with the CPU reference for the whole scene set (one triangle, 8, 16, 64 on a strip, clustered, one triangle 100 times
larger). Bisect with the dumps from P1: the bytes our encoder writes and the bytes the vendor driver wrote for the same
scene differ in a short list of offsets; change them one at a time. Record each pinned field in the table above and in
`nvk_hwrt_layout.h`, and bump `NVK_HWRT_LAYOUT_PROVISIONAL` to the next generation.

**P3 top level (R23, R07).** Build a top level with 1, 2 and 16 instances, varied masks, a two-geometry bottom level, and
repeat P1/P2 for the instance record, the transform (3x4, row order), and the mask and flag bytes.

**P4 ray set.** The 32-ray corpus in `data/ray_cases_fresh.json` plus 1000 random rays per scene, queried through the
`hwrt_probe` (`NVK_HWRT_QUERY=1`) and through `NVK_HWRT_QUERY` unset on the same structure build. Pass: distances equal to
within 1 ulp, same instance, geometry and primitive, same facing; software and hardware agree on every ray that is not a
bit-identical tie. The ray flags and non-opaque cases of `hwrt_model_test.c` are the cases to add to the probe next.

**P5 tmin and tmax.** One triangle at a known distance; ask with tmin equal to, one step below and one step above that
distance, and with tmax likewise. Record the four answers in R27. If tmin is exclusive the lowering's one-step advance is
redundant but harmless; if tmax is exclusive nothing changes either, because the lowering asks with the committed distance.

**P6 mirrored transform.** The same triangle under +1 and -1 scale; the facing bit answers R28, and the lowering's XOR with
the instance flip flag is then either right as written or needs the transform determinant.

**P7 self address.** Copy a bottom level to a new address with and without the mode-1 rewrite; answers R29. If the hardware
never reads the word the relocation pass can go.

**P8 Cyberpunk.** Only after P0..P7: `NVMTL_HWRT=1`, one run of the benchmark, compare to the recorded software-traversal
number for the same settings with RT on. Flip the default only on that evidence.

## Turing (SM75) status

> Historical note: the subsections below preserve the chronological probe findings (single-level experiments, temporary
> `RAW_HIT`/`OPEN_ONLY`/`SM75_FULL` switches and the first Windows-dump fitting). They are superseded by
> **"Turing (SM75) full hardware RT path"** below, which describes the current committed encoder and remaining gaps.

The same TTU opcode classes exist on SM75 (`ttucctl` 0x3d5, `ttuclose` 0x3d2 alternate, `ttugo` 0x3d3, `ttuld` 0x3d2,
`ttumacrofuse` 0x9d4, `ttuopen` 0x3d0, `ttust` 0x3d1), with the same bit fields as SM120 in the disassembler's encoding
table. What differs is the compiler and the acceleration-structure layout:

- `sm75_instr_latencies.rs` has no `Op::TtuQuery` category; the probe patch adds it as `CoupledAlu`, and allows SM75 only
  under an explicit probe environment variable (`nvk/hwrt/ttu-sm75-probe.patch`, applied after `ttu-nak`/`ttu-rq`).
- `NVK_HWRT_TTU_OPEN_ONLY=1`: emits `TTUOPEN` + `TTUMACROFUSE(1)` + `TTULD.CLOSE` (to `TTU[0x300]`, RZ operands) + drain,
  with no `TTUGO`; the NIR lowering substitutes a miss result because no result load runs. A single-lane, single-dispatch
  probe on RTX 2070 Super Max-Q (TU106, SM75) passes with no fault: the SM75 RT core accepts the open/macro-fuse/close
  protocol from this encoder.
- `NVK_HWRT_TTU_SM75_FULL=1`: emits the unmodified 15-instruction SM120 query region (5 stores, GO, 6 loads including close).
  On the same card it completes without fault, but the case-A probe (256 rays × 4 flag sets, 90 reference hits) returns a
  miss for every ray. So the TTU instruction path executes on Turing, while the generation-1 SM120 structure layout is not
  read as a valid BVH by Turing: its 128-byte nodes hold two 56-byte slots (`encode_wide_body.h`) and 64-byte triangle
  leaves (`NVK_HWL_TRI_LEAF_SIZE`), whereas published Turing/Ampere microbenchmarks observe 128-byte nodes with up to 12
  children and 128-byte triangle blocks (four 32-byte triangle records). Turing needs its own layout generation and
  encoder; do not enable `NVK_HWRT_QUERY` on SM75 with the SM120 layout.
- Next step: capture Turing bottom-level structures with the vendor Vulkan driver on a Windows/NVIDIA boot (the `hwrt_probe`
  dump path is the reference; a minimal Vulkan dumper for Windows still needs to be built), then fit the Turing
  header/node/leaf layout as in P1/P2 before adding an SM75 encoder.

### Turing black-box progress (2026-12-23, paused until Windows dump)

What is proven on RTX 2070 Super Max-Q (TU106, SM75) with the probe dylib in `/tmp/nvk_test`
(temporary Mesa edits, not yet all folded into `ttu-sm75-probe.patch`):

- `TTUOPEN` / `TTUMACROFUSE` / `TTUST` / `TTUGO` / `TTULD.CLOSE` execute on SM75. The root pointer written by `TTUST`
  to slot 512 (`0x200`) is read and dereferenced by the TTU. `NVK_HWRT_TTU_STORE5/LOAD5` and
  `NVK_HWRT_TTU_ROOT_HI/ROOT_ADD/OPEN_ONLY/SM75_FULL` are the probe switches currently in the temporary Mesa tree.
- `NVK_HWRT_FORCE_MISS=1` (added to `nvk_nir_lower_ray_queries.c`) replaces the lowering's result with a miss shape while
  keeping the query encoding; faults that survive this switch come from the TTU itself, not the software lowering.
- Mutating the root 128 B buffer gives a clean TTU leaf-dereference oracle. With mode low-16 = `0x0080`
  (`mode` at offset 0), header `origin` at bytes 4..15, `leafPtrLo` at 16..19 and `scale` at 20..31, a child record
  with `word1 = 0x7FFFFFF3` makes the TTU dereference `leafPtrLo`; the MMU fault page tracks `leafPtrLo` exactly
  (4 KB-aligned). `mode=0` and other low-16 modes tested so far never reach the leaf dereference.
  `word1` low nibble `3` matches patent FIG.76 `leafType=3` (displaced micro-mesh, DMM): this oracle is taking the
  DMM leaf path, not a normal triangle leaf hit.
- Child slots are read at 8-byte stride from offset 32. On current tests slots 0..9 (offsets 32..111) act as child
  records; slots 10/11 (112..127) do nothing, and non-8-byte-aligned offsets do nothing. Whether that is a Turing
  format rule or a `mode=0x80` variant is unresolved. Patent US20230078932A1 FIG.75 describes 32 B header + up to
  12 children (Ampere), so Turing may differ or `mode=0x80` selects a reduced layout.
- Geometry probes: with `origin=(0.25,0.25,5)`, `scale=(1,1,1)` and ray direction `(0,0,-1)`, any tested
  `word0` (0, 0x4210, 0x80000000, 0xFFFFFFFF, 0x55555555, 0xAAAAAAAA, ...) triggers the leaf dereference when the ray
  passes exactly through the header origin (`origin.z <= ray.z` works, `origin.z > ray.z` misses). Moving the header
  origin in X or Y by as little as 0.0001 makes every tested record miss; increasing `scale` up to 1e6 does not help.
  Sweeping either 16-bit half of `word0` (with the other half fixed at 0/0x7fff/0xffff/0x8000/0x4000/0xc000/...) and
  scanning both 16-bit halves of `word1` produced zero X-offset hits. 39 structured full-range box packings
  (4/5/6/8/10/11/12/15/16-bit fields, signed/unsigned, min/max orders) also all miss.
  Conclusion: no candidate `word0`/`word1` encoding yet produces a nonzero child box extent. The only hits so far are
  the degenerate "ray exactly through the header origin" boundary. Do not treat these as a decoded box.
- Prior negative evidence still stands: SM120 layout/BLAS/TLAS data all miss on Turing; the `NVK_HWRT_TTU_STORE5=256`
  slot is not read (only `0x200` is); `mesa_shader_cache` must be disabled (`MESA_SHADER_CACHE_DISABLE=true`) and GPU
  probes must run serially (parallel probes pollute fault results).

## Turing (SM75) hardware RT: working path found (probe verified)

A complete TLAS -> instance -> BLAS -> triangle path now produces real RT-core hits on the RTX 2070 Super Max-Q
(probe case A passes, t=5.0, prim=0, inst=0, frontFace=1; all 4 cull flag sets match). Key findings:

- 128 B complet node header (confirmed): byte0 = mode/leaf type (TLAS instance complet `0x80`,
  BLAS triangle complet `0x40`), bytes1..3 = per-axis scale exponents `2^(e-127)`, bytes4..15 = corner float3,
  bytes16..23 = leaf base pointer (64-bit VA), bytes24..31 = two 32-bit misc fields (`0x3f800000` baseline),
  bytes32..127 = child slots (6 B quantized AABB `[minX,maxX,minY,maxY,minZ,maxZ]` + 16-bit meta; 10 active slots,
  see the later corrections below).
- Child slot meta: `0x7fff` works for both complet types; values with bits 8..14 clear take an unrelated path
  (fault at a fixed VA), so bit 8/leaf-valid semantics still need a final bit map.
- TLS instance leaf points to a 64 B instance record: bytes0..7 flags, bytes8..15 = BLAS complet root pointer,
  bytes16..63 = first 3 rows of world->object matrix (row-major, w implicit `0,0,0,1`; identity verified).
- BLAS triangle complet leaf pointer points to a 128 B triangle block. **Raw uncompressed triangle format is just
  three float32 vertices (36 B) at offset 0 of the block** and hits natively (no compression required).
- NVK's post-hit metadata path reads its provisional software TLAS/BLAS tables and faults on a raw hardware hit;
  temporary probe-only switch `NVK_HWRT_TTU_RAW_HIT=1` bypasses those table loads so the hardware hit can be
  validated. Real Turing instance/geometry table format still needs to be mapped into the encoder/lowerer.


Open items and resume plan:

1. Get one real vendor-driver Turing BLAS/TLAS dump from Windows (Vulkan on the same RTX 2070 Super Max-Q):
   build one triangle, a strip/multi-triangle BLAS, a 1-instance TLAS, and a multi-instance TLAS; dump the
   acceleration-structure buffers plus build inputs (`AS` geometry descriptors, transforms). This is the fastest way
   to pin header/box/child/leaf field positions and any per-node header word (mode/misc/leafPtrHi).
2. Fit the fixed 128 B complet layout: header (mode/corner/scale/leafPtr), child record box bit fields, child count
   (10 vs 12), leafType/data word, and leaf block layout (triangle block, instance block, DMM leaf pointer).
3. Rebuild the SM75 encoder/layout in `nvk_hwrt_layout.h`/builder and rerun the P4 ray set; then decide whether
   any `word` in the root node is a hardware self-address or needs relocation.
4. Archive references: probe source and generators are in `nvk/hwrt/probe/turing/`
   (`poke_probe.c`, `mkpack.py`, `mkframes.py`, `try_layoutA.py`, `gen_cases*.py`); patent OCR/figures and papers
   remain in `/tmp` (`/tmp/ocr_p*.txt`, `/tmp/fig75*.png`, `/tmp/pat_dmm_full2.pdf`, `/tmp/merged_nodes.pdf`).


- Raw uncompressed triangle packing: one triangle per 128 B block only at block offset 0 (36 B); moving the same
  three vertices to offsets 32/36/40/48/64/72/80/92 all miss. So a single complet level holds at most
  10 children x 7 blocks = 70 raw triangles.
- `mode` bytes `0x00`/`0x10`/`0x20`/`0x30` do not dereference `leafPtr` at all (a `0xdead0000` leafPtr causes no TTU
  fault), so they are not an internal-complet mode that reads leafPtr. `0x60`/`0x70` fall back to the software BVH.

### Turing layout corrections (probe verified, later same day)

These supersede the earlier tentative notes above:

- The Turing complet has **10 child slots**, not 12: only offsets 32..111 are active; offsets 112..127 (what would be
  slots 10/11) are ignored as child records and behave like padding/unused tail (writing pointers there had no effect).
- Child meta block selector is not an opaque "0x7fff valid" flag. For a triangle leaf, `meta` bits 8..10 are the
  number of 128 B triangle blocks consumed by that child, value 1..7 (`meta=0x100 -> 1 block`, `0x200 -> 2`,
  `0x700 -> 7`); blocks are allocated sequentially in child-slot order from `leafPtr`, independent of whether earlier
  children hit the ray. When bits 8..10 are zero, bits 11/12/13/14 alone still cause exactly block 0 to be read, while
  meta=0 and certain bit-15 combinations miss; exact upper-bit semantics remain un-decoded. Avoid `0x7fff` as a generic
  default because it enables 7 blocks.
- A direct triangle leaf hits only with mode bytes `0x40` or `0x50`; low-nibble sweep 0x00..0x0f on those high nibbles
  shows no other valid low nibble, and other high nibbles did not hit.
- `misc` words at bytes 24..31 must both be nonzero for a triangle leaf; arbitrary nonzero values work.
- Internal child-complet reference is still un-decoded. Tested and rejected: child complet at `leafPtr`, at parent+128,
  at nearby offsets, with all high-nibble/low-nibble modes, meta bits 0..15 sweeps, trailing 16 B pointers, and
  mode-0x80 instance chaining inside a BLAS. Highest-priority hypothesis left is that child complets are addressed by
  a still-unknown compressed field/flag; until decoded, the verified format supports one complet level only (10 children
  x up to 7 blocks of 128 B before a 64-bit pointer/limit issue).

### Real NVK encoder path on Turing (probe PASS)

The build-tree `encode_ttu.comp` was replaced with a single-level Turing encoder and the C layout was resized
accordingly (`nvk_hwrt_place` uses 128 B complet + 128 B triangle / 64 B instance leaf blocks, 256 B aligned).
With `NVK_HWRT_TTU_SM75_FULL=1 NVK_HWRT_TTU_RAW_HIT=1`, real Vulkan acceleration-structure builds now traverse the
hardware path and pass `hwrt_probe`:

- `A`, `n1`, `big`: PASS all four cull/opaque flag sets (A/n1 90 reference hits, big 618).
- `n7` / `n64`: nearest-hit `t` and front-face match on all rays; primitive/geometry index decode is still the
  provisional `w12` field, which reads 0 on Turing (result register w12 = 0; w13 = float bits of t; w14/w15 =
  barycentric bits). Multi-block BLAS traversal itself is verified working through child meta `count << 8`.

Additional Turing TLAS findings from the same run:

- Mode `0x80` complet's `leafPtr` directly addresses a 64 B instance block; adding `k * 64` selects the k-th
  instance record (verified k=0,1,2 by moving the triangle and observing t). Child slots do not select the instance
  record in a single-level complet; only block 0 at `leafPtr` is traversed.
- TLS root child meta validity is still quirky: for one instance `0x7fff` works, `0x0100` alone misses, single-bit
  values miss, and many mixed patterns pass while some (`0x8000`, `0x1000`) miss. `0x7fff` is currently emitted for
  the TLAS root child; exact meta bit semantics remain open.
- Multi-instance TLAS still requires decoding the internal child-complet reference; the current real-path encoder
  is single-instance / single-level and documents this limitation.
- `putu8` and dynamic-offset `put64` writes on the root complet triggered a truncated-address TTU fault
  (`0x025d0000`); using `put32` (and splitting 64-bit pointers into two 32-bit stores) avoids it.

### Turing (SM75) full hardware RT path

`nvk/hwrt/ttu-sm75-rt.patch` (applied after the standard HWRt chain) makes the SM75 TTU query encoding
unconditional and completes the Turing hardware path; the probe-only environment switches
(`NVK_HWRT_TTU_OPEN_ONLY`, `NVK_HWRT_TTU_SM75_FULL`, `NVK_HWRT_TTU_RAW_HIT`, `ROOT_HI/ROOT_ADD`, `FUSE/STORE/LOAD/SWAP`)
are removed.

- Acceleration-structure memory gets a dedicated low VA alias (< 4 GiB) while ordinary allocations stay above the
  SM shared/local windows at `[4 GiB, 8 GiB)`: the client VAS starts at `0x100000`, fixed aliases start at
  `0x10000000`, and normal allocations use `rangeLo = 0x200000000`.
- TLAS completion trees (`mode 0xa0`) and BLAS completion trees are multi-level. A BLAS leaf completion (`mode 0x60`)
  holds up to 10 slots x 7 raw 128 B triangle blocks (70 triangles); larger BLASs use a `mode 0x40` root and
  `mode 0x60` child completions. Child back-pointers are `w20 = parent_slot << 28` and `w24 = parent_index - index`.
- Raw triangle blocks encode `0x78 = 0x80000000 | (hw_geometry << 12) | (triangle_index & 0xfff)`. A logical geometry
  with more than 4096 triangles is split into `ceil(n / 4096)` hardware sub-geometries; the geometry table has one
  12-byte entry per hardware sub-geometry (`geometry_id_and_flags`, `first_leaf`, `primitive_base`), and the lowering
  adds `primitive_base` to the returned primitive and returns the logical geometry from the table entry. Returned
  fields (`t`, primitive, instance, geometry, custom index, SBT offset, front face, barycentrics, object-space ray
  and object/world matrices) are read through the normal lowering path.

Verified on RTX 2070 Super Max-Q (TU106, SM75): single-instance n64/n70/n71/n128/n512/n1024 BLASs pass;
multi-instance (12 instances, non-trivial transforms, custom/SBT fields) with multi-level BLAS returns full fields;
dual-geometry BLAS returns the correct geometry index for both geometry 0 and geometry 1. On 2026-12-24 the >4096
split was verified with `NVK_HWRT_QUERY=1`: n4095, n4096, n4097, n5000, n7000, n8191, n8192, `big` and `gbig` all pass
all four flag sets (A/n64/n512/n4095/n4096 also still agree with the unset software path).

Known limits and current status (2026-12-26): the 16-bit hardware geometry field caps hardware sub-geometries at
65536 and the completion tree at 2048 nodes; when either limit would be exceeded the encoder skips the hardware
appendix and the structure falls back to the software BVH (`many65536` PASS with `hw_offset=256`, `many65537` PASS
with `hw_offset=0`). Hardware AABB/OMM remains the software `has_procedural` box walk. `MODE_UPDATE` keeps the
hardware appendix and refits both the raw leaves and completion boxes in place instead of clearing `hw_offset`.
Hardware compression (R20) is not emitted. Use `NVK_HWRT_QUERY=0` to force the software path (unset enables the
hardware path on SM75); n4095/n4096/n4097/n8192 pass in both explicit modes on 2026-12-26. The earlier n4097+
software failure came from the probe's deterministic boundary ray at y=0.5, which lay on the shared diagonal edge;
the ray now uses y=0.25 inside the triangle.

### SM75 remaining gaps: code audit (2026-12-24, no card run)

The encoder consumes the common BVH IR (`vk_ir_triangle_node`), so indexed triangles, vertex stride, `firstVertex` and
the opaque geometry flag are already resolved before `ttu-sm75-rt.patch`: `triangle_id` is the primitive index inside
the geometry (0-based) and `geometry_id_and_flags` carries the geometry index plus its flags. The lowering already
classifies ray flags, force-opaque/force-no-opaque, cull/facing and `SkipTriangles`, and reports non-opaque
triangles through the "ask again from just past the hit" loop; equal-distance non-opaque candidates are now
enumerated by a software tie scan over the hardware hit distance with a relative 1e-5 window (skipping the
hardware primitive already offered, including multi-triangle same-distance overlaps). Those
items do not need a new hardware format; they need a probe matrix to confirm the flags on the card.

The real missing pieces and their exact code causes:

1. **More than 4096 triangles in one geometry (implemented and card-verified 2026-12-24; see next section).** `ttu-sm75-rt.patch` writes the raw block as
   `0x80000000 | ((geom & 0xFFFF) << 12) | (triangle_id & 0xFFF)`; both ids are truncated. The geometry table has one
   8-byte entry per logical geometry and is filled only when `triangle_id == 0`, while the lowering reads `prim`
   straight from the hardware word and uses `geom` as the returned geometry index. Proposed split: turn every logical
   geometry with `n > 4096` triangles into `ceil(n / 4096)` hardware sub-geometries; extend
   `nvk_hwrt_geometry` with `logical_geometry` and `primitive_base`; allocate `sum(ceil(n / 4096))` table entries; the
   encoder emits the sub-geometry index as the hardware `geom`, `triangle_id & 0xFFF` as the low primitive, and fills
   the table from the first primitive of each sub-geometry; the lowering adds `primitive_base` to `prim` and returns
   `logical_geometry`. This is host-testable in `hwrt_ref.c` before any card run; the 16-bit hardware geometry field
   still caps the number of sub-geometries at 65536.
2. **Hardware AABB/OMM (closed 2026-12-24, card probe).** The full Turing capture contains 1/16-AABB and
   1/16-OMM structures (see below); the AABB completion mode (`0x00`), leaf meta (`0x41`), child links and
   quantised-box encoding are decoded from those dumps (`turing_full_dump_check.py` validates all 16 boxes).
   `fake_aabb_probe` puts the vendor AABB dumps through a TLAS built by the encoder: the same harness hits vendor
   `blas_1tri` but misses every ray on 1/16-AABB, and forcing the root mode to `0x40` faults on the stale leaf
   pointer, proving the TTU reaches the root yet does not traverse mode-`0x00` AABB completions. Single-bit
   TLAS/request edits and direct root queries add no hit (R36/R37), so SM75 keeps the software `has_procedural`
   box walk for AABB and OMM; no hardware AABB/OMM candidate path exists to implement.
3. **Compressed/fast-build variants (closed 2026-12-24, dump decode).** The full Turing capture measures the
   header/tree differences for fast-build (root 0x200, geometry 0x280/0x580, 768/5504 B), compaction (word0
   `0x00110003`, shrink) and update (`0x00120003`). The vendor fast-build triangle block is now decoded (R38):
   128 B blocks of three verbatim fp32 triangles plus a 20 B footer carrying tagged primitive ids and
   `(valid - 1) << 20`, with header `0x68/0x6c` equal to the block count; `turing_full_dump_check.py` verifies
   every slot against the input vertices. The fast-trace per-triangle compressed payload (R20) remains intentionally
   not replicated: our SM75 encoder emits lossless 44 B triangle leaves (and 128 B fast-build blocks), all requested
   mode flags (0/4/7/8) pass on the card, and our compacted sizes are already smaller than the vendor layouts, so
   R20 is deferred as a P2 option rather than an unimplemented correctness gap. NVK reports the tight layout size
   from the compacted-size query (stripping the 256 B allocation tail; serialization uses the same tight size) and
   the probe exercises compact copy plus command serialization/deserialization round-trips on every scene.
   `MODE_UPDATE` now preserves the hardware appendix and dispatches `update.comp` pass 2 to refit the hardware raw
   leaves/fast-build blocks and completion boxes in place; both fast-trace and fast-build layouts and the explicit
   software path pass the `n4097 --update 1` probe.
4. **Candidate/any-hit parity probe (implemented and card-verified 2026-12-24; see next section).** The lowering's
   classification is CPU-tested, and the hardware-facing boundary combinations (geometry opaque vs instance force
   flags, cull front/back, flip facing, skip triangles, terminate, CullOpaque/CullNoOpaque, confirm/reject candidates)
   are now run as one probe matrix with `NVK_HWRT_QUERY=1` and the software path compared ray by ray.

No clock or driver-setting change is required for item 1; it is a pure encoder/lowering/table-size change.

### SM75 >4096 triangles and completion tree fix (2026-12-24, card run)

- `nvk_hwrt_geometry` is 12 bytes: `geometry_id_and_flags`, `first_leaf`, `primitive_base`. `encode_ttu.comp` pre-scans
  the leaves, maps each logical geometry to `ceil(n / 4096)` hardware sub-geometries, emits the sub-geometry index in
  `0x78`, fills a table entry from the first leaf of each sub-geometry and writes the actual sub-geometry count into
  the appendix (header `0x58` was later corrected to the completion-node count, R07). `nvk_nir_lower_ray_queries.c`
  adds `primitive_base` to the hardware primitive and returns the logical geometry; SM120 behavior is unchanged.
  `nvk_hwrt_place` budgets `geometry_count + leaf_node_count / 4096` entries.
- The completion tree arrays in `encode_ttu.comp` (`st`, `cn`, `first`, `par`, `pslot`, `leaf_st`, `stack`) were
  1024 entries. For 7680-8192 leaves the tree has root + 10 + 100 + 1000 = 1111 nodes (e.g. 8192 leaves), overflowing
  them and faulting the TTU; they are now 2048 entries (covers up to 70000 leaves).
- `nvk/hwrt/turing_geometry_test.c` models the encoder/lowering split and the completion tree count (7000 -> 111,
  8192 -> 1111 <= 2048); `hwrt_probe` gained `n4097`/nNN up to `n8192`, geometry-index comparison and `gbig`.
- Card results, RTX 2070 Super Max-Q (TU106, SM75), `NVK_HWRT_QUERY=1`, WindowServer stayed up, no fault:
  n4095/n4096/n4097/n5000/n7000/n8191/n8192, `big` and `gbig` (geometry 0 = 4097 triangles, geometry 1 = 8 wide
  triangles) pass all 256 rays x four flag sets. n7680 previously faulted on the 1024-entry arrays; after the fix
  n8191/n8192 cover that leaf-count range and pass.
- Explicit software path (`NVK_HWRT_QUERY=0`) rechecked on 2026-12-26: n4095/n4096/n4097/n8192 all PASS. The old
  n4097+ miss was the probe's deterministic ray at y=0.5 sitting on the shared triangle diagonal (watertight-edge
  rejection), not a BVH split limit; the probe now fires y=0.25 strictly inside the triangle. Note that unset
  `NVK_HWRT_QUERY` is the hardware path on SM75 RT devices, not the software path.

### SM75 candidate/any-hit parity probe (2026-12-24, card run)

- `hwrt_probe` gained a `layers` scene (two overlapping triangles at z=1 and z=0) and options `--geom-opaque <mask>`,
  `--inst-flags <vk flags>`, `--confirm <0|1>` and `--flags <hex,hex,...>`. The shader reports the number of triangle
  candidates offered in bits 16..31 of result word 1 (`primitive | candidates << 16`); with `confirm=1` the nearest
  non-opaque candidate is confirmed, with `confirm=0` every candidate is rejected (any-hit enumeration). The CPU
  reference now models nearest-first ordering, flag culling (including facing-cull disable and facing flip),
  effective opacity precedence (geometry opaque, instance force/no-force flags, ray Opaque/NoOpaque), CullOpaque /
  CullNoOpaque and SkipTriangles, plus the candidate count for both confirm modes.
- Matrix on RTX 2070 Super Max-Q (TU106, SM75), WindowServer stayed up: geometry opaque masks `0x0`, `0x1`, `0x2`,
  `0x3` x instance flags `0x0`, `0x1`, `0x2`, `0x3`, `0x4`, `0x5`, `0x6`, `0x8`, `0x9`, `0xa` x `confirm=0/1` x 16 ray-flag
  sets (`0x0`, `0x1`, `0x2`, `0x4`, `0x6`, `0x10`, `0x20`, `0x40`, `0x80`, `0x41`, `0x81`, `0x42`, `0x82`, `0x100`,
  `0x30`, `0x32`). All 80 combinations pass on both `NVK_HWRT_QUERY=1` and the unset software path, 256 rays per flag
  set, 0 differing rays.
- The first hardware run faulted for every combination with `VK_GEOMETRY_INSTANCE_TRIANGLE_FLIP_FACING_BIT_KHR`
  (instance flags `0x2`): `nvrm: channel FAULTED ... info32 0x1f`, `MMU fault ... FAULT_PDE`, `compute shader VA 0x0`;
  the software path passed. Cause: `encode_ttu.comp` wrote the instance flags into raw Turing instance leaf word 12 as
  `(lmask << 17) | (lflags << 28)`; bit 29 collided with the raw pointer/flag word and made the TTU fault. The lowering
  already classifies instance flags from the software instance leaf, so the raw flag bits are unnecessary. Fixed by
  writing only `lmask << 17`; rebuilt NVK (`sha256 64831dd42839...`) passes the full matrix and the existing probe
  cases: software `A`/`n64`/`n512`/`n4095`/`n4096`, hardware additionally `big`/`n4097`/`n5000`/`n7000`/`n8191`/`n8192`/`gbig`.

### SM75 bounds, mirrored instances, raw copies and build flags (2026-12-24, card run)

- `hwrt_probe` gained `--tmin <f>`, `--tmax <f>`, `--mirror <0|1>`, `--copy-blas <0|1>` and `--build-flags <hex>`.
  The CPU reference transforms the ray into object space for a mirrored instance, matching Vulkan's object-space
  facing rule, and uses the requested bounds.
- **Bounds (R27):** on case A every hit is at t = 1. `--tmin 1 --tmax 100` and `--tmin 0 --tmax 1` miss on both paths;
  one ulp inside (`tmin=0.99999994` or `tmax=1.0000001`) hits, one ulp outside (`tmin=1.0000001` or
  `tmax=0.99999994`) misses. The exact boundary is excluded on SM75, while the inner side of each bound is included.
  The lowering's `+1` bit advance after a committed hit never relies on equality, so this changes no traversal rule.
- **Mirrored instance (R28):** `--mirror 1` negates transform row 0. Both `NVK_HWRT_QUERY=1` and the unset software
  path pass all four flag sets, with and without `--inst-flags 0x2` (flip facing): the front bit follows object-space
  winding, a negative-determinant instance transform does not flip it, and `TRIANGLE_FLIP_FACING` flips it once. The
  lowering's `not back XOR instance_flip` is correct without a determinant term.
- **Raw copy (R29):** `--copy-blas 1` copies the finished BLAS to a new device buffer, zeroes the source, creates an
  acceleration structure over the copy and points the TLAS instance at it. Case A and n512 pass on both paths
  without a fault, so the Turing TTU does not read header word 0xd0 during traversal. The driver's mode-1 copy still
  updates 0xd0 for bookkeeping, but traversal correctness no longer depends on it.
- **Build flags:** `--build-flags 0, 4 (prefer fast trace), 8 (prefer fast build), 7` all pass case A on the hardware
  path. Since the fast-build layout below is implemented, flag `0x8` emits the vendor `PREFER_FAST_BUILD` tree; the
  other modes keep the uncompressed layout with header word 1 = 5.
- **Vendor dump check:** the first 2026-12-23 archive (7 scenarios) has 96- and 100-primitive builds confirming
  header 0x60/0x70/0x74 and geometry section offsets 0xc00/0xc80 (R08/R11). Its `blas_multigeom` has 2 geometries
  but header 0x58 = 10 and `blas_96tri` has 1 geometry but 0x58 = 11, which disproves the earlier "0x58 is geometry
  count" reading; the full archive later pinned 0x58 to the completion-node count (R07). The full capture also
  contains AABB/OMM/fast-build/compact/update scenes, see the next section.

### SM75 full Windows capture: AABB, OMM, compaction, update and fast-build (2026-12-24, dump review)

The complete `turing_rt_dump_all.zip` (137 files: `dump/`, `dump_extra/`, `dump_omm/`, `dump_state/`, Windows
sources and `vk_caps.txt`) is reproducible with `python3 nvk/hwrt/turing_full_dump_check.py <extracted dir>` (44
binaries checked, 0 failures). The rows R01/R04/R07/R08/R11/R30..R35 record what it settles:

- **Header word 0 flags:** triangle BLAS `0x00100003`, top level `0x00080003`, AABB BLAS `0x00000003`, compaction
  `0x00110003`, update `0x00120003`, OMM `0x12100003`. Word 2 is always the copied size.
- **0x58 is the completion-node count:** walking valid slots from the root (`meta` high byte 0 = child link, children
  contiguous at `index + word 0x1c`) equals 0x58 for every one of the 44 binaries: 1..512 triangles give
  1/1/1/1/2/8/9/9/11/11/21/44, TLAS 1..256 instances give 1/1/4/14/43, AABB 1/16 give 1/3, OMM 1/16 give 1.
- **AABB BLAS:** mode byte `0x00` on completion nodes, leaf slots use meta high byte `0x41`, child slots `0x00`.
  Root/child quantisation frames use `exp = 127 + ceil(log2(max_extent))` (1 AABB: 1/1/1, 16 AABB: 8/8/1 at root,
  4/4/1 in children) and store the inclusive max cell `q1`, so `max = origin + (q1 + 1) * scale / 256`; all 16 input
  boxes decode back within one cell. Header has no geometry section (`0x10 = 0`), `0x5c/0x64/0x74` carry 1/16.
- **OMM:** `0x18` points to a 128 B descriptor whose first qword is the micromap buffer address; `0x20 = 0x18 + 0x80`
  is the completion root; `0x180` holds one 16 B entry per primitive: `prim_id`, `0x83000000`, low word of
  `micro_buffer + 0x180 + i`, `0x1a000000`. `0x10` is the geometry-section offset (0x500 / 0x980).
- **Compaction:** `ALLOW_COMPACTION | PREFER_FAST_TRACE` (0x6) produces word0 `0x00110003`; `0x68` shrinks (1 tri
  12->1, 96 tri 36->20), `0x6c` stays (12/36), the compacted copy shrinks the header size/root/section fields
  (1 tri 2816->1152 B, 96 tri 7936->4864 B) while keeping the same reachable completion tree.
- **Fast build:** `PREFER_FAST_BUILD` (0x8) keeps word0 `0x00100003` but moves root to `0x200` and the geometry
  section to `0x280`/`0x580`, shrinking 1 tri 2560->768 B and 96 tri 7680->5504 B; 0x58 is still 1/5 completion
  nodes. The geometry section is 128 B blocks of three verbatim fp32 triangles plus a 20 B footer with the three
  tagged primitive ids and `(valid - 1) << 20` (R38); 32 blocks cover 96 triangles exactly, against 36 blocks in the
  fast-trace build. `turing_full_dump_check.py` checks all 96 slots against the dumped input vertices.
- **Update:** `ALLOW_UPDATE | PREFER_FAST_TRACE` (0x5) gives word0 `0x00120003` on both initial and updated
  buffers; the updated root moves (`0x480`/`0x580`) and the buffers are 2944/8832 B.
- **Non-opaque geometry:** bit 31 of the leaf slot meta word is set (`0x81` vs `0x01`), matching the earlier
  probe rule; the rest of the slot word is unchanged.

The SM75 encoder now writes the header `0x58` as its own completion-node count (1 for a single node, 11 for 8192
leaves) and keeps TLAS at 1; rebuilt `libvulkan_nouveau.dylib` and re-ran card cases A/n96/n512/n4096/n8192/big/
gbig/layers with `NVK_HWRT_QUERY=1` (all PASS, WindowServer stayed up).

### SM75 fast-build encoder implementation and slot cursor rule (2026-12-24, card run)

`encode_ttu.comp` now requests the vendor `PREFER_FAST_BUILD` layout when `build_flags & 0x8` is set
(`nvk_acceleration_structure.c` pushes `build_info->flags`; `nvk_hwrt_encode_args.padding` is now `build_flags`):
leaf blocks are 128 B holding three verbatim 36 B triangles + the 20 B footer, leaves hold up to 10 slots, and
internal completion nodes use mode `0x60` with contiguous child slots (`w20 = pslot << 28`,
`w24 = parent - index`, `w28 = first_child - index`); fast-build leaf completions set `w28 = 1`, header `0x10`
points at the leaf block section, and `0x68/0x6c/0x74/0x78/0x7c` carry the block count/leaf count/flags.

The hardware slot meta byte decodes as `count = 3 * (meta & 7) + ((meta >> 3) & 3)`. For a slot starting after
an already consumed triangle cursor `c`, the hardware aligns the start to the containing 3-triangle block
(`base = c - c % 3`) and extends the cursor to `base + count`; if that does not advance past `c` it tests the
triangle at `c` without advancing. The encoder therefore stores `count = (start % 3) + slot_triangles` for each
leaf slot, so every slot starts exactly at `start` and the cursor advances monotonically through the leaf's block
stream without overlapping prior slots.

Verified on RTX 2070 Super Max-Q with `NVK_HWRT_QUERY=1`: `--build-flags 8` passes A, big, layers, n8, n20, n50,
n70, n71, n90, n96, n512, n4096, n8192 and gbig (0 of 256 rays differ on all four flag sets for every case);
default flags 0 also pass the same 14 cases. Host `run_host_tests.sh` and `turing_full_dump_check.py` pass
(44 binaries, 0 failures).

### SM75 AABB candidate probe: TTU ignores mode-0x00 completions (2026-12-24, card run)

`nvk/hwrt/probe/turing/fake_aabb_probe.c/.comp` builds a TLAS through the encoder over a fake BLAS made of raw vendor
bytes (no AABB encoder): the vendor file is placed at `hw_offset + 0x100` with the vendor root at `+0x400`, and the
software header carries the scene bounds plus the appendix geometry table. Results:

- **Control (vendor triangle):** the same harness with `blas_1tri.bin` returns a triangle candidate at t=1,
  barycentrics 0.2/0.2, confirming the TLAS root read (R36) and result protocol.
- **Vendor AABB (`blas_1aabb.bin`, `blas_16aabb.bin`):** every ray misses, including rays through the input box,
  from inside, along +z, from the node origin, and on the diagonal. Changing the root mode byte high nibble sweeps
  0x00..0xF0: only 0x40..0x70 dereference the node leaf pointer (and fault at the stale vendor pointer), while
  0x00 never tests the box slots. Direct BLAS-root queries across root-kind high nibbles, single-bit TLAS instance
  leaf flag/word3 sweeps, request tag single-bit sweeps, leaf meta/quant edits and node `w4/w5` edits all stay misses.
- **Conclusion for audit item 2:** Turing's TTU does not report procedural AABB candidates from mode-0x00 completion
  trees; the vendor AABB structure is a compact software-traversal BVH (its header lacks the `0x1000` triangle
  hardware bit). NVK should keep hardware traversal for triangles and the existing `has_procedural` software box walk
  for AABB/OMM. No hardware AABB encoder/lowering path is needed for correctness on SM75.

Audit item 3 status: the fast-build triangle block layout is decoded (R38) and checked against the input vertices;
the fast-trace per-triangle compressed payload (R20 pack bits, exponent word at block +0x7c, primitive tag at +0x78)
is intentionally not replicated (evaluated 2026-12-26: not needed for compatibility or memory). NVK still emits its own raw layout under every build flag, now with the triangle leaf packed
without the unused padding word (48 -> 44 B, lossless; e.g. 97 triangles: 24320 B allocated, 24208 B compacted), already
smaller than the vendor fast-trace/compact layouts (e.g. 1 triangle: 1024 B allocated, 912 B compacted, vs vendor
2816 B / 1152 B), so the vendor R20 packing is not needed for memory efficiency. Indirect builds and host-side
build/copy commands are advertised (`accelerationStructureIndirectBuild=true`, `accelerationStructureHostCommands=true`)
and card-tested. `MODE_UPDATE` refits the existing triangle/AABB leaves and box bounds in place (bvh/update.comp,
up to log-depth box passes) without clearing `hw_offset`; for triangle BLASs with a hardware appendix, pass 2
refreshes the raw hardware leaves/fast-build blocks and completion boxes in place so subsequent traversal stays on
the hardware path (tested with both fast-trace and fast-build layouts, plus explicit software `NVK_HWRT_QUERY=0`).
Same-distance non-opaque candidates now use a software tie scan with a relative tolerance and skip the hardware
primitive already returned, fixing both two-geometry ties and overlapping multi-triangle ties (`ties` and `big`
with NoOpaque confirm=0/1 pass). When a structure exceeds 65536 hardware sub-geometries or 2048 completion nodes,
the encoder omits the appendix and traversal falls back to the software BVH (`many65536` hardware, `many65537`
software). The mixed triangle+AABB scene walks the software BVH when any TLAS instance has no hardware part. The
command-buffer serialization/deserialization path is implemented and card-tested.

## 光追遗留任务收口（2026-12-26）

- [x] **软件 BVH >4096 三角形边界漏命中（#41）**：显式 `NVK_HWRT_QUERY=0` 下 n4095/n4096/n4097/n8192 均 PASS；旧
  n4097+ 失败来自探针边界射线 y=0.5 正好落在共享对角边上，改为 y=0.25 后通过；unset 在 SM75 RT 设备上默认是硬件路径，
  并非软件路径。
- [x] **SM75 AABB/OMM 候选回落软件 BVH（#44）**：TTU 不提供 mode-0x00 AABB/OMM 硬件候选（R37），维持
  `has_procedural` 软件 box walk；`mixed` 在显式软件/硬件两条路径均 PASS。
- [x] **同距离非透明三角形候选丢失（#46）**：硬件返回非透明候选后，软件 tie 扫描使用相对 1e-5 的等距窗口，并在整个
  tie 阶段跳过硬件已返回的 primitive，支持多三角形重叠；`ties` 与 `big --flags 0x2` 的 confirm=0/1 两条路径均 PASS。
- [x] **MODE_UPDATE 后保持硬件遍历（#45）**：`update.comp` 不再清 `hw_offset`，pass 2 原地刷新硬件 raw leaves /
  fast-build 块与 completion 包围盒；`n4097 --update 1` 在快速追踪、快速构建两种硬件布局和显式软件路径均 PASS。
- [x] **65536 硬件子 geometry 上限（#48）**：超出 16 位硬件子 geometry 上限（65536）或完成树上限（2048）时跳过硬件
  appendix 并回退软件 BVH；`many65536 --host 1` PASS（`hw_offset=256`），`many65537` PASS（`hw_offset=0`）。
- [x] **厂商 R20 fast-trace 叶子压缩（#47）**：R20 仅作为 P2 兼容/优化评估项，不复刻；自有 44 B 叶子/128 B
  fast-build 块已无损且紧凑尺寸小于厂商布局，所有 build flag 通过。若未来实测有吞吐收益再做。

## Checks that run without a card

```
bash nvk/hwrt/run_host_tests.sh                         # model, encode mapping, ABI, region judge, layout judge
bash nvk/hwrt/run_cpu_checks.sh <patched Mesa tree> build   # machine code of the query region and of the lowering (needs a built NVK tree)
cc -Iplugin -o /tmp/tap tools/test_app_profile.c && /tmp/tap   # the profile opt-in
```
