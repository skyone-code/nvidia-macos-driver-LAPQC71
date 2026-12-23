# Media and power: what NVIDIA's Windows driver offers that this driver does not (3.4.6)

Each row names the Windows feature, the state in this tree, and what closes it or why it cannot be closed.

| feature (Windows) | state here (3.4.6) | to close, or the hard reason |
|---|---|---|
| H.264 and HEVC decode, all chips from GTX 16 | built-in decoders; `libnvencvt` adds generation-specific paths (Turing auto-registers in 3.4.2; Ada/Ampere also covered) | Turing/Ampere/Ada paths are present; HEVC 4:4:4 is enabled by default and locally round-tripped through the Apple software decoder (`#29`); a second Mac's Screen Sharing viewer is untested |
| VP8 and VC-1 decode | Turing TU10x/TU116/TU117 through `libnvencvt` (NVDEC class `0xc4b0`) in 3.4.6: WVC1/VC-1 Advanced and WMV3/VC-1 Simple-Main register as VideoToolbox decoders, with field-picture/skipped-frame handling; VP8 likewise | remaining gaps are codec edge cases, not an absent Turing decoder path |
| VP9 decode | Turing TU10x/TU116/TU117 through `libnvencvt` (measured 1080p on TU104); Ada/Ampere through NVEncVT | Turing has no AV1 hardware; VP9 is covered on the tested Turing path |
| AV1 decode (RTX 30 and newer) | NVEncVT registers AV1/VP9 on Ada and Ampere; Blackwell decode class is experimental (`NVENCVT_BLACKWELL_AV1DEC=1`) and needs a Blackwell card/class headers | Turing has no AV1 NVDEC; Blackwell needs hardware validation |
| H.264 and HEVC encode, Turing to Blackwell | Turing and Ampere through built-in libraries; Turing also auto-registers `libnvencvt` and measured 1080p H.264/HEVC encode (NVENC class `0xc4b7`); Ada through NVEncVT; Blackwell built-in | HEVC 4:4:4 encode path is enabled by default (`NVMTL_NVENC_HEVC_444=0` opts out) and locally round-tripped in 8/10-bit through the Apple software decoder (`tools/vt-codec-probe/vt_hevc444_probe.m`); a second Mac's Screen Sharing viewer is untested; Ampere NVEncVT encode stays disabled because the vendored setup targets Ada and TU117 |
| AV1 encode (Ada, Blackwell) | Ada through NVEncVT; Blackwell encode setup differs from Ada's and needs a Blackwell card to validate; Turing has no AV1 NVENC | needs Blackwell hardware validation |
| 4:2:2 decode and encode (Blackwell) | none | needs a Blackwell card |
| Several simultaneous NVENC sessions on one engine | built-in Turing library refuses a second session; NVEncVT covers TU117/Turing encode paths | the built-in library is closed |
| Low-latency rate control | vendored H.264/HEVC encoders only (`EnableLowLatencyRateControl` accepted by NVEncVT) | the built-in encoders are closed libraries |
| HDR video decode and tone mapping, RTX Video HDR, RTX Video Super Resolution | none | these are Windows driver features built on closed code; not reproducible from public sources |
| GPU idle power states | NVK per-burst boost, RM dynamic power, `NVRM_610_BOOST=apps` reaches the #685 fix (no P3 residency / ~12 W idle panel bug); `nvrmaspm=1` requests ASPM L1 | measured idle clocks still depend on the machine |
| Laptop dGPU power-off (Optimus RTD3 / GC6) | opt-in D3cold monitor `nvrtd3=1` with `_PR3`/PowerResource detection and `nvrtd3res=` override (`nv_rtd3_acpi.h`, `tools/test_nv_rtd3_acpi.py`); LAPQC71 RTD3/Dynamic Boost work completed in 3.4.x | board ACPI/firmware dependent; verify per laptop |
| Power limit and clock lock (NVML, nvidia-smi) | read-only telemetry through `nvmtl-smi`/`nvidia-smi`/`libnvidia-ml.dylib` subset; no public write control in the 620 headers; `RATED_TDP SET_CONTROL` reported no effect, PFM controls answer NOT_SUPPORTED | Windows NVAPI/NVML write controls cannot be made real from public headers |
| Fan curve, clock and voltage offsets (NVAPI) | none | no public control in the 620 headers (`ctrl2080fan.h` is read-side); desktop fans are VBIOS-controlled |
| Telemetry (power, clocks, temperature, utilisation, throttle reasons, fan, VRAM, PCIe) | `nvmtl-smi`, `nvidia-smi`, read-only `libnvidia-ml.dylib` subset and `nvmtl-hud.app` read the RUSD sample NVAccel publishes; telemetry slow-read backoff is bounded | readings on each specific card can still need a hardware check |
| Video engine utilisation counters | `tools/nvmtl-smi` prints what RUSD reports for the video engines | same per-card hardware check |
