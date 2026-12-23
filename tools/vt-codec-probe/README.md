# VT 编解码探针（vt-codec-probe）

LAPQC71（TU104 / sm_75）上验证 VideoToolbox → NVDEC/NVENC 链路的最小探针集。
完整测试流程、判定标准与踩坑清单见 fork 文档《N卡编解码测试流程》
（本 README 只做速查）。

## 文件

| 文件 | 来源 | 用途 |
|------|------|------|
| `vt_decode_probe_runloop.m` | 实测名 vp9probe2 | 解码探针，runloop 版：依赖 XPC 子进程（进程名需匹配 `VTDecoderXPCService` 19 字符前缀），建会话后跑 3 秒 runloop |
| `vt_decode_probe.m` | 实测名 vp9probe4 | 解码探针，**dlopen 插件版（推荐）**：主进程自己 dlopen bundle 里的 plugin，不依赖进程名 |
| `vt_encode_probe.m` | 实测名 encprobe | 编码探针：dlopen libnvencvt → `NVEncVT_Register` → 列编码器 → H264/HEVC 各编 30 帧 1080p 噪声帧 |
| `vt_hevc444_probe.m` | 实测名 hevc444probe | HEVC 4:4:4 单机回环：编 8/10-bit 4:4:4 → 校验 SPS → 本机软件解码并与源帧比较 PSNR |
| `vt_ratecontrol_probe.m` | 新增 | macOS 26 VBR/VBV 编码探针：设置 `VariableBitRate`/`VBVMaxBitRate`/`VBVBufferDuration`/`VBVInitialDelayPercentage` 后编 30 帧 640×360，检查帧数与平均码率上限 |

## 构建与运行

```bash
# HEVC 4:4:4 单机编码→解码回环（不需要第二台 Mac）
clang -fobjc-arc -framework VideoToolbox -framework CoreMedia -framework CoreVideo \
      -framework Foundation -o /tmp/hevc444probe vt_hevc444_probe.m
/tmp/hevc444probe --off-check      # NVMTL_NVENC_HEVC_444=0 时应拒绝 4:4:4 profile
/tmp/hevc444probe                  # 默认开启：8-bit + 10-bit，打印 SPS 与实际解码 PSNR
/tmp/hevc444probe --size 1920x1080

# 解码（逐格式改源码里的 kCMVideoCodecType_* 常量后重编）
clang -framework Metal -framework VideoToolbox -framework CoreMedia \
      -framework Foundation -o /tmp/dprobe vt_decode_probe.m
/tmp/dprobe          # 期望：VP9 hw session: CREATED (0)

# 编码（库路径可传参，默认 /Library/GPUBundles/NVMTLDriver.bundle/.../libnvencvt.dylib）
clang -framework VideoToolbox -framework CoreMedia -framework Foundation \
      -o /tmp/eprobe vt_encode_probe.m
NVMTL_PROCESS_ENV=1 /tmp/eprobe
# 期望：encoder list 出现 org.nvenc.videoencoder.avc/hevc (hw=yes)，
#       frames out: 30, bytes: MB 级，RESULT: H264 OK, HEVC OK
```

# macOS 26 VBR/VBV 编码（属性 set/get 与冲突规则另见 tools/test_nvencvt_ratecontrol.py）
clang -arch x86_64 -mmacosx-version-min=15.0 -Wno-unguarded-availability-new -fobjc-arc \
      -framework Foundation -framework VideoToolbox -framework CoreMedia -framework CoreVideo \
      -o /tmp/rateprobe vt_ratecontrol_probe.m
/tmp/rateprobe /Library/GPUBundles/NVMTLDriver.bundle/Contents/MacOS/libnvencvt.dylib

## 关键前提

- 改过 bundle 内任何二进制后必须整 bundle 重签：
  `codesign --force --deep --sign - /Library/GPUBundles/NVMTLDriver.bundle`
- 环境变量：release plugin 会 `forget_inherited` 清掉 NVMTL_* 继承变量，
  临时放行用 `NVMTL_PROCESS_ENV=1`，固化走 `nvrm610.conf`。
- 编码输入必须是**高熵噪声帧**（探针已内置），纯色/梯度帧会被压到几十字节导致误判失败。

## 实测基线（TU104，2026-12-20）

- 解码：H264 / HEVC / VP9 / VP8 / MPEG2 / VC-1（WVC1、WMV3）硬件解码；AV1 不支持（仅 Ada+）
- 编码：H264 OK（30 帧 ≈13.5 MB）、HEVC OK（≈17.4 MB）；VP9 编码 NVENC
  硬件不提供（任何代次均无 VP9 编码），AV1 编码仅 Ada+
- 回归：解码探针 ×4 格式 + 编码探针 H264/HEVC 四连回归全绿
