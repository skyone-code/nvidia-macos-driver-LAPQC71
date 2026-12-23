# What NVIDIA's Windows driver offers, and what this driver offers on macOS (3.4.6)

This is the 3.4.6 audit for GTX 16 / RTX 20 to RTX 50 cards on macOS 15 and 26. Each row names the Windows feature, the
state in this tree (file, switch or document), and what is missing. "Blocked" always carries the reason. Media rows are
detailed in [WINDOWS-PARITY-MEDIA.md](WINDOWS-PARITY-MEDIA.md); card coverage in [CARD-SUPPORT.md](CARD-SUPPORT.md).

Current baseline in this tree: driver 3.4.6, NVIDIA kernel/display base 620.85.02, Mesa/NVK 26.3.2 (complete `REL=3.1`
patch chain), four NVIDIA core kexts (NVRM, NVAccel, NVRMFB, NVRMAGDC) plus the separate opt-in `NMIntelFB.kext` hybrid-panel
driver (installed on LAPQC71) and support kexts (NVPrimarySelector, NMTrustList), Metal plugin, NVK Vulkan renderer and
the Turing sm_75 CUDA userland. `NVK_HWRT_QUERY=1` enables the Turing hardware ray-query path; `NVK_HWRT_QUERY` unset keeps the software BVH.

Settings that are boot arguments or `nvrm610.conf` lines are all listed, validated, and changed safely by
`tools/nullmoth_settings.py` (`list`, `get`, `set`, `profiles`, `profile-set`, `profile-remove`, `--selftest`). It never touches a boot argument or conf line it was not
asked about, and writes conf settings only into the block the installer keeps across updates. User-defined per-application
settings use `NVMTL_APP_BUNDLE_<bundle-id>__<KNOB>=<value>` or `NVMTL_APP_EXE_<name>__<KNOB>=<value>` lines in that block;
an exact bundle id beats an executable, which beats a longest bundle prefix, and a knob the process set itself stays.

## Hardware coverage

| Item | State | Notes |
|---|---|---|
| Device table | 251 ids, `SUPPORTED_IDS` in `package/install.sh`, mirrored in the app's `nvidia_gsp_ids.json` | Proven against NVIDIA's 620.73.04 list by `tools/check_device_table.py <ogkm README.md> [app json]`: every id is in NVIDIA's list, every id left out (48) is a headless data-centre or mining part, every id falls in exactly one generation row, names match NVIDIA's. The table also includes A40 (2235) and L40 (26B5). |
| Turing to Blackwell, desktop, laptop, Max-Q, workstation, T-series, MX with Turing | all present | GTX 16, RTX 20, RTX 30 (GA10x), RTX 40, RTX 50, RTX A, RTX Ada, RTX PRO Blackwell, Quadro RTX, T400 to T1200, MX450/MX550 (Turing), MX570 (GA107) |
| Unknown future id | still installs | The installer accepts any device id from 1E00 up; only the name is missing from the Mac app until its list is updated |
| Per-generation paths | one row per generation in `plugin/nvmtl_dlss.c` (DLSS architecture), SM targets in `plugin/NVMTLVendorCompiler.m`, video library choice in `docs/WINDOWS-PARITY-MEDIA.md` | The device-table check proves every id reaches exactly one generation row |
| Pre-Turing | separate experimental legacy tracks | Maxwell/Pascal/Kepler are handled by the legacy kits (`docs/MAXWELL-PASCAL.md`, `docs/KEPLER.md`) and are outside the main GTX 16+/RTX 20+ path |
| eGPU over Thunderbolt | supported with limits | The BAR bridge-window code handles a card behind a downstream port (`kexts/NVRM/NVRM.cpp`, an RTX 3070 eGPU case); hot-unplug runs the device-removed path (`docs/NVRMFB-HOTPLUG-LIFECYCLE.md`, device-lost recovery in the plugin); `tools/nvmtl_gpus.py` marks a card as external. The tunnel carries PCIe x4 at most, so a link below x16 is normal there, not a fault. Not proven on hardware. |
| PCIe generation and link width | reported by `tools/nvmtl_gpus.py` | Reads `IOPCIExpressLinkStatus` against `IOPCIExpressLinkCapabilities`; a narrower link is flagged LOW, a lower speed at full width is reported as idle step-down (cards drop their link speed at idle). `--selftest` has 10 named arms. |
| Multi-GPU boxes | off by default (`nvmultigpu=1`) | Every NVIDIA card can be accelerated, one start-up at a time, refused cards are offered again; a process drives one card (the primary, or `NVMTL_CARD` per application). Several cards in one process are not built. [MULTI-GPU-DESIGN.md](MULTI-GPU-DESIGN.md) has the status and proof; a second card was not available to test with. |

## Display

| Windows feature | State in 3.4.6 | Gap |
|---|---|---|
| HDR10 | boot-arg `nvfbhdr=1`, live `debug.nvrmfb_hdr` (`kexts/NVRMFB/fb/nvrm-fb.cpp`, `tools/test_fb_hdr.py`, `tools/test_fb_runtime.py`); a live change republishes the timing range and notifies IOGraphics so WindowServer re-reads the modes | built; real-panel verification depends on an HDR-capable display |
| 10 / 12-bit output | `nvfb10bit=1` / live `debug.nvrmfb_tenbit`, `nvfbbpc` 6/8/10/12 / live `debug.nvrmfb_color_bpc` | built; real-panel verification pending |
| Colour format and range | `nvfbformat` (RGB, 4:2:2, 4:4:4), `nvfbrange`, live through `debug.nvrmfb_color_format` / `debug.nvrmfb_color_range` | none |
| Digital vibrance | `nvfbvib` 0 to 200, live through `debug.nvrmfb_color_vibrance` | none |
| Variable refresh (G-Sync Compatible, Adaptive-Sync) | `nvfbvrr=1`, live `debug.nvrmfb_vrr`; withdrawing support commits VRR off before the timing range drops it | G-Sync with a hardware module needs NVIDIA's closed module protocol: blocked; real-panel verification pending |
| Integer scaling | `nvfbintscale=1`, live `debug.nvrmfb_intscale`: offers the exact 1/2, 1/3 and 1/4 desktops on the native raster (both axes divisible, 320x180 minimum) with IDs `0x5xxxx`, so each desktop pixel covers N x N panel pixels; added to the first mode list macOS reads as well as to `setDetailedTimings` (`tools/test_fb_intscale.py`) | built; real-panel verification pending |
| DSR / DLDSR | `nvfbdsr=1`, `nvfbhidpi=1` give desktops above the panel's size scaled down by the head scaler | DLDSR's neural filter is a closed NVIDIA model: blocked; the plain scaler path is built |
| Scaling modes | head scaler, `nvfbrotscale=1` for rotated heads | none |
| Rotation | supported, scaled modes opt-in as above | none |
| Surround / multi-monitor | `nvfbsurround=<mask>` with hot-plug and audio (`tools/test_fb_surround_wiring.py`) | none |
| Laptop panel brightness | NVKMS path, eDP AUX path (`nvfbedpbl`) | none |
| HDMI/DP audio | ELD mapping (`docs/DISPLAY-AUDIO-MAPPING.md`) | none |
| DSC / high-bandwidth DP/HDMI modes | DSC hints and timing ranges for modes above uncompressed DP/HDMI bandwidth (`kexts/NVRMFB/fb/nvrm-fb-safety.h`, `nvrm-fb.cpp`) | built; verify on high-refresh/HDR panels |
| Control panel | `tools/nullmoth_settings.py` (one catalogue of 24 settings with validation). `set --apply` stores the boot argument / conf line and also writes the matching `debug.nvrmfb_*` sysctl, so the HDR, 10-bit, VRR, integer scaling, colour depth, format, range and vibrance switches take effect without a restart when the running framebuffer carries them (`tools/test_fb_runtime.py`, `tools/test_fb_intscale.py`); the rest keep their restart/relaunch effect. | The Mac app has a Driver settings window over the same catalogue. |

## Video and compute

| Windows feature | State in 3.4.6 | Gap |
|---|---|---|
| NVENC / NVDEC, AV1, VP9, VP8, VC-1 | per generation in [WINDOWS-PARITY-MEDIA.md](WINDOWS-PARITY-MEDIA.md); Turing TU10x/TU116/TU117 decodes H.264/HEVC/VP8/VP9/VC-1 and encodes H.264/HEVC | Turing has no AV1 hardware; HEVC 4:4:4 is enabled by default and locally round-tripped through the Apple software decoder (`#29`), while a second Mac's Screen Sharing viewer remains untested; Blackwell decode/encode classes need Blackwell hardware |
| RTX Video Super Resolution / HDR | none | closed NVIDIA models: blocked |
| CUDA | **built for Turing sm_75** at `/Library/SkyOneCode/cuda-sm75`: 13 CUDA libraries (`libcuda`, `libcudart`, `libcublas`, `libcublasLt`, `libcudnn`, `libcufft`, `libcurand`, `libcusolver`, `libcusparse`, `libcupti`, `libnvrtc`, `libnvvm`, `libnvJitLink`), NVRTC/PTX JIT and 97 installed sm_75 device cubins (94 targets in the `cuda-userland` branch), with PyTorch and llama.cpp sm_75 consumer packages | NVIDIA CUDA Toolkit peripherals (Nsight, NPP, TensorRT, NCCL, etc.) are not shipped; API coverage is validated around inference/tests rather than the complete Windows SDK |
| OpenCL | Apple OpenCL runs through the Metal translation path in `plugin/NVMTLGL.m`; OpenCL regression oracles are under `tools/oracles/opencl_*` | capped by Apple's OpenCL framework (not Windows OpenCL 3.0) |
| DirectML-equivalent | Metal Performance Shaders and Core ML run on the Metal path | none |
| Vulkan for applications | **built:** the package carries the Khronos loader (`Library/NullMoth/vulkan/libvulkan.1.dylib`) and `package/vulkan-for-apps.sh --install --with-loader` writes the ICD manifest and installs the bundled loader by default, off by default (`tools/test_vulkan_for_apps.sh`, 15 arms). `nvk/nvk-metal-wsi.patch` adds `VK_EXT_metal_surface` windows (copy-based present into a `CAMetalLayer`); `tools/test_vulkan_wsi.sh` creates a loader -> NVK ICD -> Metal surface/swapchain and presents 5 clear frames successfully on RTX 2070 SUPER / 3.4.8. NVK exposes `VK_KHR_acceleration_structure`, `VK_KHR_ray_query`, `VK_EXT_mesh_shader`, `VK_KHR_cooperative_matrix` (Turing) and `VK_EXT_shader_object`. | Presentation is runtime-verified with the generic loader path, but the copy path is slower than a native frontend and has no async/mailbox present; per-app compatibility is still application-dependent. Full Vulkan Video and ray-tracing-pipeline extensions are not exposed (see Gaming). |
| OpenGL | translation layer `plugin/NVMTLGL.m` over the Metal path | no native OpenGL driver; version is whatever Apple's OpenGL 4.1 front end reports |

## Gaming

| Windows feature | State in 3.4.6 | Gap |
|---|---|---|
| DLSS Super Resolution, Frame Generation, Ray Reconstruction | `plugin/nvmtl_dlss.c`, `plugin/NVMTLMetalFXDLSS.m`, `dlss/` (Blackwell default; Turing, Ampere, Ada opt-in; Turing DLSS verified in the 3.4.x line) | vendor-model/architecture coverage still depends on the card and game |
| Max frame rate limiter | **built:** `NVMTL_FPS_LIMIT` (`plugin/nvmtl_fps_limit.h`, `tools/test_fps_limit.c`, 17 arms). One number or `Game=60,*=0`, 10 to 1000, never WindowServer. Kept across updates. | applied on the application's present call; proven offline only, behavior on a real game is pending a hardware check |
| Low-latency mode | `NVMTL_GSUB_INFLIGHT` (1 to 32, queue depth) | NVIDIA Reflex needs the game's own SDK calls and NVIDIA's closed runtime: blocked |
| Per-application profiles | **built:** built-in profiles by executable and bundle id (`plugin/nvmtl_app_profile.h`), user-defined per-application knobs in the kept block of `nvrm610.conf` (`plugin/nvmtl_user_profile.h`); per-application GPU on hybrid laptops (`nvmtl-gpu-policy.txt`); per-application frame limits. `tools/nullmoth_settings.py profile-set/profiles/profile-remove` edits them safely; `tools/test_user_profile.c` covers parsing, matching and precedence. | behavior on a real application is pending a hardware check |
| Shader cache size control | `NVMTL_SPVCACHE_MAX_MB` (default 2048; 0 turns trimming off) | none |
| Control-panel 3D overrides | **built:** `NVMTL_VSYNC` (app/on/off), `NVMTL_ANISOTROPY` (app/off/2x/4x/8x/16x), `NVMTL_TEXTURE_FILTER` (app/nearest/bilinear/trilinear) and `NVMTL_AA` (app/off) are in `tools/nullmoth_settings.py` and the per-application profile keys; `tools/test_3d_overrides.c` proves the parser and sampler translation offline. `NVMTL_AA=off` reduces MSAA textures/pipelines to one sample and copies their resolve attachments after each pass. | VSync, filtering and anisotropy need a relaunch and a hardware run in a real game to confirm; AA off is only proven by the offline host test and build, not yet on a game with MSAA. |
| Ray tracing | software BVH path plus the Turing SM75 hardware ray-query baseline (`nvk/hwrt/ttu-sm75-rt.patch`, enabled with `NVK_HWRT_QUERY=1`): triangle BLAS and instance TLAS, multi-level complet trees, multiple instances/transforms/geometries, full hit fields; `RAW_HIT`/`OPEN_ONLY` probe bypasses removed | Remaining: AABB/box geometry, non-opaque/any-hit semantics, >4096 primitives per geometry (12-bit raw triangle primitive), compressed/non-fastbuild leaves, indexed/stride/non-opaque/firstVertex combinations, compaction/update, and `VK_KHR_ray_tracing_pipeline` / indirect/host/capture-replay capabilities. DXR under Wine/vkd3d also expects ray-tracing pipelines. |

## Power, thermal, system

| Windows feature | State in 3.4.6 | Gap |
|---|---|---|
| Idle power states | NVK per-burst boost, RM standby; ASPM L1 on request (`nvrmaspm=1`), the link otherwise stays as the firmware set it. `NVRM_610_BOOST=apps` reaches the #685 fix branch (no P3 residency / ~12 W idle panel bug) | measured idle clocks need hardware per machine |
| Laptop dGPU power-off | opt-in D3cold monitor (`nvrtd3=1`; resource auto-detected from `_PR3` or the GPU's PowerResource sibling, `nvrtd3res=` overrides; `nv_rtd3_acpi.h`, `tools/test_nv_rtd3_acpi.py`). LAPQC71 RTD3/Dynamic Boost work was completed in the 3.4.x line | board ACPI/firmware dependent; verify per laptop |
| Power limit, clock offsets, fan curve | none | the public 620 headers carry no write control for them; desktop fans are VBIOS-controlled: blocked; Windows NVAPI write controls are not reproduced |
| Notebook power budget (Dynamic Boost's TGP step) | opt-in `nvrmtgp=1`: the GPU firmware is told to run at the platform limit while on mains power and released on battery, live switch `debug.nvrm_tgp_enable`, state in `debug.nvrm_tgp_*` and `nvmtl-smi` (`kexts/NVRM/nvrm_power.cpp`, policy `nvrm_power_policy.h`) | measured on LAPQC71: control commands are accepted and track mains/battery and the live switch, but `power_limit_w enforced` stays 115 W on AC, battery and forced-off; no power-limit change was observed on this VBIOS. The CPU/GPU power split (NVPCF) is `nvrmnvpcf=1` and the platform request handler (GPS) is `nvrmgps=1`, both served from the firmware's own ACPI methods (`nvrm_dsm_route.h`) |
| Run-time GPU boost switch | opt-in `sudo env NULLMOTH_GPU_BOOST=1 ./install.sh` installs `nvmtl-boost` as a LaunchDaemon; `package/boost_daemon.sh set on\|off` (the Mac app's toggle) edits `/Library/NullMoth/gpuboost` and the daemon follows within two seconds (`tools/nvmtl-boost`, `tools/test_boost_daemon.py`) | needs a GPU run to measure clocks on each machine |
| Hybrid laptop whose panel is on the integrated GPU | hybrid output stack (NVRM/NVRMFB, Gen9 zero-copy import + GGTT cleanup, and the `nvfbigpu=1` proxy head path in `kexts/NVRMFB/nvrm_igpu_proxy.h`); LAPQC71 dual-GPU output work completed | verify each board's hybrid path; legacy proxy copy path exists for boards where the dGPU does not own the panel |
| Telemetry overlay | `tools/nvmtl-smi`, `nvidia-smi`, read-only `libnvidia-ml.dylib` subset and `nvmtl-hud.app` read the RUSD sample NVAccel publishes: temperature, power, clocks, pstate, utilisation, throttle reasons, fan, VRAM, PCIe link and driver version; telemetry slow-read backoff is bounded | GPU readings/overlay still benefit from per-machine hardware verification |
| Crash recovery (TDR equivalent) | GPU fault handling and device-lost recovery in the plugin; boot guard switches the driver off after a failed boot | none |
| Driver control panel | CLI above and the Mac app's Driver settings window | none |

## How to prove these locally

```
python3 tools/check_device_table.py <open-gpu-kernel-modules README.md> p1401/nvidia_gsp_ids.json
python3 tools/nvmtl_gpus.py --selftest
python3 tools/nullmoth_settings.py --selftest
python3 tools/test_fb_runtime.py
python3 tools/test_fb_intscale.py
cc -I plugin tools/test_fps_limit.c -o /tmp/t && /tmp/t
cc -I plugin -I <Vulkan-Headers>/include tools/test_3d_overrides.c -o /tmp/t3d && /tmp/t3d
bash tools/test_vulkan_for_apps.sh
python3 tools/test_install_keeps_my_settings.py
```
