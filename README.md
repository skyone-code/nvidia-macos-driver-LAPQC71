# NullMoth NVIDIA Driver for macOS

> **LAPQC71 fork（skyone-code）— 当前版本 3.4.2（标签 `v3.4.2`）**
>
> 本仓库是 [nullmoth/nvidia-macos-driver](https://github.com/nullmoth/nvidia-macos-driver) v3.4.1 全量移植的 LAPQC71 定制版，目标机型 LAPQC71D（RTX 2070 Super Max-Q，Turing `10de:1e91`，sm_75）。相对上游 v3.4.1（1503 个 fork 提交，78 文件 +4891/-374）：
>
> **显示与合成**
> - 上游 3.3/3.4 显示栈修复逐块移植进本 fork 的六个核心文件：DDC/I2C `kIOI2CInterfaceIDKey`、连接通知欠账（`fConnectOwed` 记账-偿付）、VRAM 洞记账与三个 sysctl、180° 旋转走 `kIOScaleRotateFlags`、`enableController`/`applyMode` 重排、热插拔 surround 顺序
> - 补丁家族：`610-display-completion`、`610-setmode-reason`、`615-viewport-scaling`、`620-yuv420-hw`（上游 #459 通用移植）、`620-color-range`、`630-head-hwstate-debug`
>
> **性能移植**（同芯片 TU104 fork 线，详见 [docs/FORK-PERF-MERGE.md](docs/FORK-PERF-MERGE.md)）
> - AIR 哈希复用：重复 dispatch 不再重哈希数 MB 文本，Geekbench Metal **59616 → 73075（+22.6%）**
> - WindowServer 图像池复用 + 并发竞态修复；MPS 卷积诊断在 release 构建下跳过
> - small-BAR 编码器余量（256 MiB 孔径预留 64 MiB，修 OBS 录制报 RM 0x51）；Metal 元数据/绑定开销削减（稀疏 descriptor 遍历、texture-address 增量刷新）
>
> **内核可观测性与电源**
> - NVRM telemetry 层（`nvrm_telemetry_rusd`）、单写者日志块、#288 晚 arm 重排（`nvrmArmDisplayStack` 拆分）、`NvrmMoveQuiet` 包住三处 BAR1 写入点、`nvrm_fbinfo` 诊断、rtd3 客户端计数拆分（#672）、`nvrmBar1GrowArg`（#489，默认关）
> - NVK 按完整 `REL=3.1` 补丁链在 Mesa 26.3.1 上重编：`NVRM_610_BOOST=apps` 真正落入 #685 修复分支——GPU 不再常驻 P3、面板常亮、空闲约 12 W
>
> **CUDA 用户态与 AI**
> - 一键安装自带 **Turing sm_75 全量 CUDA 用户态**：13 库 + 94 内核（构建按 `KERNEL_SM` 参数化），装到 `~/nvk-cuda/sm75`，附 `rmmsgctl` fault 诊断开关（RM 标准控制命令，运行时生效不重启）
> - AI 加装包 `Hackintosh-cuda-v3.4.2-sm75.zip`：llama.cpp b12921 + sm_75 CUDA 后端；实测 Qwen3-8B Q4_K_M `-ngl 99`：提示处理 810 tokens/s、生成 33 tokens/s（同机 Vulkan 后端 509/26，CUDA 为推荐后端）
> - CUDA 用户态完整源码在本仓库 `cuda-userland` 分支
>
> Releases 的发布说明 GitHub 与 Gitee 一字不差；工程级细节见发行包内 `TECHNOTES-v3.4.2.md`。下方为上游原文，安装步骤、OpenCore 配置与构建说明通用，链接指向上游项目。

A Metal driver for NVIDIA GeForce cards on macOS 15 Sequoia (Intel Macs and OpenCore PCs). It is open source; the
kernel extensions, the Metal plugin and the shader translator are in this repository. The 1401 app that installs it
(Mac and Windows) is its own project: [1401](https://github.com/nullmoth/1401).

Supported cards are Turing and newer: GTX 16, RTX 20, 30, 40 and 50, TITAN RTX, Quadro RTX and the T-series. Most
testing is done on an RTX 5060, so other cards may have problems that haven't been found yet. See
[card support](docs/CARD-SUPPORT.md) for what has been reported working.

- Changes: [CHANGELOG.md](CHANGELOG.md), downloads on the [releases page](https://github.com/nullmoth/nvidia-macos-driver/releases)
- Problems: [troubleshooting](docs/TROUBLESHOOTING.md), then Send logs from the 1401 app
- Installing macOS from Windows: [1401](https://github.com/nullmoth/1401)
- How it works: [docs/HOW-IT-WORKS.md](docs/HOW-IT-WORKS.md)
- Contributing: [CONTRIBUTING.md](CONTRIBUTING.md)

If your PC doesn't boot macOS with OpenCore yet, set that up first with the
[OpenCore Install Guide](https://dortania.github.io/OpenCore-Install-Guide/), then install the driver.

Support the work: https://buymeacoffee.com/nullmoth

| | |
|---|---|
| macOS | 15.5 Sequoia or later (tested 15.7.x and 15.8.1), or 26 Tahoe, x86_64 |
| GPUs | NVIDIA Turing and later; developed on an RTX 5060 |
| Metal | Metal 3: argument buffers tier 2, ray tracing, mesh shaders, MPS, MetalFX path |
| Also | OpenGL (through Apple's GL-on-Metal), OpenCL, Core Image, Core ML |

## How it works

```
Metal app ─► NVMTLDriver.bundle ─► translator (Apple AIR → SPIR-V) ─► NVK (Mesa Vulkan + NAK compiler) ─► kexts ─► GPU
```

| Component | Path on disk | Source |
|---|---|---|
| Metal driver plugin | `/Library/GPUBundles/NVMTLDriver.bundle` | `plugin/` |
| Shader translator | inside the plugin (`libnvmtl_translate.dylib`) | `translator/` (LGPL-3.0, based on metal2vulkan) |
| Vulkan back end (NVK) | `/Library/GPUBundles/nvmtl/` | `nvk/nvk-macos.patch` and the chain in `build/build_nvk.sh` on Mesa `fec8830e` (mesa-26.3.1) |
| Kernel extensions | `/Library/Extensions/NVRM, NVAccel, NVRMFB, NVRMAGDC` | `kexts/` |
| GPU firmware (GSP) | `/Library/NullMoth/nvfw/nvidia/620.73.04` | NVIDIA, unmodified; fetched from NVIDIA's driver package at install (`package/fw_fetch.sh`) |

The kernel side runs NVIDIA's own open GPU kernel modules (r610) under macOS. NVRMFB is the display framebuffer,
NVAccel the accelerator WindowServer composites through, NVRMAGDC the display-policy shim.

## Install — by hand

Use the 1401 Mac app below unless you manage your OpenCore config yourself. `install.sh` installs the driver files but
does not change OpenCore, and the driver does not start until OpenCore has these settings:

- `boot-args` include `nvfb=1 nvaccel=1 nvfbheads=4 -nvkmsnosmooth amfi_get_out_of_my_way=0x1 amfi=0x80
  ipc_control_port_options=0`, and not `nv_disable=1` or `-wegnoegpu` (both hide the NVIDIA card)
- `csr-active-config` includes the bits `0x0A43`
- `Misc > Security > SecureBootModel` is `Disabled`
- `Lilu.kext` and `AMFIPass.kext` are in `Kernel > Add` and enabled

Download `nullmoth-nvidia-<version>.tar.gz` from **Releases**, then:

```bash
tar -xzf nullmoth-nvidia-*.tar.gz && cd pkgroot
shasum -a 256 -c SHA256SUMS
sudo ./install.sh
sudo shutdown -r now
```

Every file must say OK in the check. `install.sh` copies the files and rebuilds the Auxiliary Kernel Collection; the
restart is required, because logging out does not load the driver. (Paste the lines without anything after them: the
Terminal on macOS does not treat `#` as a comment, so a pasted comment becomes part of the command.)

macOS asks you to **allow the extensions** in System Settings → Privacy & Security the first time. Allow, then reboot again.

## 1401 Mac app (recommended)

Download the latest `1401-Mac-<version>.dmg` from **Releases**, open it, and run **1401** (the driver package is inside the disk
image, so nothing else to download). Follow its steps. A supported setup must use a verified or explicitly selected OpenCore partition. The app finds the OpenCore that started your Mac (in `EFI/OC` or `EFI/BOOT`, on an
EFI or FAT32 partition), shows every change before making it, backs the config up, installs the driver, and adds
**1401: Remove NVIDIA driver** to the OpenCore boot picker. Choosing that entry removes the driver at the next start and
puts the Mac back exactly as it was before the install, OpenCore config included, then restarts by itself. The app also
maps your USB ports and, if the driver ever crashes the Mac, offers to make a crash report you can upload yourself
(it never sends anything on its own).

If something goes wrong, open 1401 > Crash report > Send logs to NullMoth. It uploads what 1401 did, the driver's
state, crash reports and OpenCore's startup log, with names, serial numbers and addresses removed, and gives you a
report ID to put in your issue or in Discord.

Keep the USB stick or disk that OpenCore started from plugged in while the app runs, and for every restart after:
that is the config the app changes. The app never copies OpenCore to your internal disk. The first start with the
driver pauses for up to a minute at "PCI configuration end" while the GPU comes up.

## Wiring into an existing OpenCore setup

The kexts install into `/Library/Extensions` and load from the Auxiliary Kernel Collection — **do not** also inject
them from `EFI/OC/Kexts`. OpenCore only needs to set SIP and boot-args.

**`NVRAM → Add → 7C436110-AB2A-4BBB-A880-FE41995C9F82`**

| Key | Value | Why |
|---|---|---|
| `csr-active-config` | `<430A0000>` (Data) | the tested value: unsigned kexts, plus what root patches need |
| `boot-args` | `nvfb=1 nvaccel=1 nvfbheads=4 -nvkmsnosmooth amfi_get_out_of_my_way=0x1 amfi=0x80 ipc_control_port_options=0` | framebuffer + accelerator, 4 display heads; the AMFI args let WindowServer load the driver bundle |

Optional boot arguments, for troubleshooting:

| boot-arg | Effect |
|---|---|
| `-nvrmnoflip` | keeps the composited frame on the copy path: NVRM never turns on zero-copy scan-out (`debug.nvaccel_iop_flip`), so the display reads a finished copy instead of the surface the GPU may still be drawing. Try it first when the desktop flashes or tears while the cursor moves. |
| `-nvrmnogo` | the driver idles until `nvrmctl go <pass>` instead of starting the GPU itself. |
| `-nvrmnobootscreen` | do not snapshot the boot screen. |
| `-nvrmnopm` | turns off system sleep support: NVRM stays out of the power tree, as before it had one. A Mac that sleeps then comes back without the GPU. See [docs/SLEEP-WAKE.md](docs/SLEEP-WAKE.md). |

Add every key you set to `NVRAM → Delete` as well, so the values are rewritten each boot.

| Setting | Value | Why |
|---|---|---|
| `UEFI → Quirks → ResizeGpuBars` | keep the existing value | Forced resizing can stop firmware before the picker; `-1` preserves firmware sizing |
| `Booter → Quirks → ResizeAppleGpuBars` | keep the existing value | Large firmware BARs can stop PCI configuration; `0` is the installer-safe small-BAR setting |
| `Kernel → Block` | `com.apple.iokit.IONDRVSupport`, Strategy `Exclude` | otherwise the firmware framebuffer takes display index 0 from NVRMFB |
| `Misc → Security → SecureBootModel` | `Disabled` | Apple Secure Boot refuses kexts Apple did not sign |

The macOS **installer** uses `ResizeAppleGpuBars` `0`, `ResizeGpuBars` `-1`, and IONDRVSupport
not excluded: it runs on the firmware framebuffer. The Mac app keeps your existing BAR settings when it installs or
updates the driver, and the driver sets up the BAR itself after macOS starts, so don't copy BAR values from someone
else's board.

Also required:
- **BIOS:** Above 4G Decoding ON (the card maps memory above 4 GB), CSM OFF.
- **SMBIOS:** a Mac model that runs macOS 15 with a discrete GPU (tested: `iMacPro1,1`, which 1401 uses).
- **Remove** any `nv_disable=1`, WhateverGreen NVIDIA patches, or `agdpmod=pikera` for this card.
- **With WhateverGreen installed** (for an Intel or AMD GPU), add `gfxrst=4` to boot-args. Without it, WhateverGreen's
  boot screen copy can read freed memory when the NVIDIA display opens, and the Mac panics.
- **No `DeviceProperties`** are needed for the NVIDIA card.

Verify after the reboot:

```bash
kmutil showloaded --list-only | grep nullmoth
system_profiler SPDisplaysDataType | head -20
```

The first shows 4 lines; the second shows your GeForce with Metal: supported.

## Dual boot

Nothing in the driver touches other disks. OpenCore's picker boots Windows (`ScanPolicy` 0 or including NTFS) and Linux
(`OpenLinuxBoot.efi` in `UEFI → Drivers`, `LauncherOption = Full`) alongside macOS.

## Local AI (llama.cpp on the GPU)

The one-click installer in this fork bundles the **full Turing (sm_75) CUDA userland** — 13 CUDA compatibility
libraries plus all 94 device kernels — into `~/nvk-cuda/sm75`. After the restart that loads the driver, run
`source ~/nvk-cuda/sm75/env.sh && ~/nvk-cuda/sm75/verify.sh` for the GPU smoke test. Programs that call CUDA
directly (and PyTorch at the compile layer) can run against it.

For local LLMs, install the add-on package: extract `Hackintosh-cuda-v3.4.2-sm75.zip` and run `sudo bash install.sh`
(self-verifies SHA256SUMS, then runs the GPU smoke test). It installs llama.cpp (b12921) with the sm_75 CUDA backend
into `~/nvk-cuda/hackintosh-cuda-sm75`; `llama-infer` is the one-command entry. On the LAPQC71D (RTX 2070 Super
Max-Q), Qwen3-8B Q4_K_M with `-ngl 99` measures **810 tokens/s prompt processing and 33 tokens/s generation**
(llama-bench). The same build on the Vulkan backend measures 509 / 26 — CUDA is the recommended backend.

Known limits and the `rmmsgctl` fault-diagnosis switch are documented in the package README. The full userland
source lives on the [`cuda-userland` branch](../../tree/cuda-userland) of this repository, based on
[Hackintosh-cuda](https://github.com/GeekAudio/Hackintosh-cuda) by GeekAudio (PolyForm Noncommercial License 1.0.0).

## Uninstall

```bash
sudo ./uninstall.sh && sudo shutdown -r now
```

## Build from source

Requires Xcode 16, Rust (stable), Meson/Ninja, and NVIDIA's `open-gpu-kernel-modules` at tag `620.73.04`.

```bash
build/build_xlate.sh
RELEASE=1 build/build_plugin.sh
build/build263.sh
build/accel_build.sh <src> <out>
build/accel_build_all.sh kexts/NVRM <out>
```

In order: the translator (`libnvmtl_translate.dylib`); the plugin (`NVMTLDriver.bundle`; `RELEASE=1` strips every
diagnostic); NVK (`build/build_nvk.sh`: the patch chain on Mesa `fec8830e`, mesa-26.3.1); the kexts; and NVAccel for macOS 15 and 26
(`NM_TAHOE=1`), written to `<out>/15` and `<out>/26`.

Rebuild both accelerators whenever `nvrm_vram_abi.h` or `nvrm_gpuva_abi.h` changes: an accelerator built against an
older ABI loads, but NVRMFB refuses all its VRAM requests and the desktop stays black.

## License

Free of charge, source code included. Nobody may sell it or use it to make money.

- `plugin/`, `kexts/`, `build/`, `package/`: PolyForm Noncommercial 1.0.0 (see `LICENSE`), © NullMoth Systems.
  Personal, research, educational and non-profit use is allowed; any commercial use is not.
- `translator/`: LGPL-3.0-or-later (see `translator/LICENSE`): it is based on metal2vulkan, whose licence carries over.
- `nvk/`: changes to Mesa (MIT).
- GSP firmware: NVIDIA's redistributable firmware licence.

See `NOTICE` for third-party credits.
