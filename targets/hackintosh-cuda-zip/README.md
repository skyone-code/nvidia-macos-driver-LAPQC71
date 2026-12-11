# targets/hackintosh-cuda-zip/ — AI 加装包模板

打包 `Hackintosh-cuda-v<版本>-sm75.zip` 的装配模板。zip 内容 =
`targets/sm_75/`（库 + 冒烟 + share）+ llama 全套（bin/ 下四件 + ggml/llama dylib）+
本目录三件套 + LICENSE/NOTICE（PolyForm 主许可在包根）。

| 文件 | 用途 |
|---|---|
| `install.sh` | 安装器模板：SHA 自校验 → sudo 装 `/Library/SkyOneCode/hackintosh-cuda-sm75`（root:wheel）→ GPU 冒烟；装完移除自身与 SHA256SUMS，保留 `uninstall.sh` |
| `uninstall.sh` | 随包进安装树，卸载时移除安装点并清 `~/nvk-cuda` 旧位置残留 |
| `env.sh` | 自定位版环境模板（`NVK_CUDA_ROOT` 按脚本位置解析），nvJitLink 指向 `/Library/SkyOneCode/NVK-CUDA/` |

3.4.3 起安装目的地为 `/Library/SkyOneCode/hackintosh-cuda-sm75`（此前是
`~/nvk-cuda/hackintosh-cuda-sm75`，3.4.2 及更早的 zip 仍是家目录——升级用户由
install.sh 迁移）。驱动一键装的 CUDA 用户态在 `/Library/SkyOneCode/cuda-sm75`，
由驱动包 uninstall.sh 管理，两边互不覆盖。
