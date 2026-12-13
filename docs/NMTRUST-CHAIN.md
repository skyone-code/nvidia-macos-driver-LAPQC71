# NMTrust 全链路与 AMFI 参数迁移（现状 + 待办）

> 2026-12-12 定位：用户报告"安装发行版后 config.plist 里两条 AMFI 参数没被删除"。
> 结论：不是 bug，是链路没打通——摘除逻辑的设计前提（NMTrust 正在路由）在这台机器上不成立。
> 后续以本文档为准做 `--nmtrust` 自动化开关，当前版本切换 NMTrust 需手动三步。

## 一、NMTrust 的组成与位置

| 组件 | 仓库源 | 包内位置 | 装机后位置 | 作用 |
|---|---|---|---|---|
| NMTrust.kext（本体） | kexts/NMTrust/ | pkgroot/Library/NullMoth/kexts/NMTrust.kext | /Library/NullMoth/kexts/NMTrust.kext（**仅缓存，系统不从这里加载**） | OpenCore 注入的 kext：AMFI 开着时按白名单放行驱动文件 |
| NMTrustList.kext（白名单） | install.sh 609-642 行现场生成 | — | /Library/Extensions/NMTrustList.kext（每次安装重建） | codeless kext，逐文件登记 NVMTLDriver.bundle + nvmtl 的 cdhash（≤256 条），供本体读取 |

关键事实：install.sh **没有任何写 EFI kext 的逻辑**。本体进内核必须手动放入 EFI/OC/Kexts 并在 config.plist `Kernel → Add` 加条目。

## 二、AMFI 参数摘除逻辑与"鸡生蛋"缺口

install.sh 的 transform_args（933/938 行）在**安装时实测** `sysctl debug.nmtrust_routed == 2` 才摘除
`amfi_get_out_of_my_way=0x1 amfi=0x80`（NVRAM 与 OC config.plist 双路都走同一变换）。

问题链（本机 2026-12-12 实测复现）：

1. config 里有 AMFI 两参 → 本次启动 AMFI 处于放宽状态
2. AMFI 放宽 → NMTrust 无事可做，kextstat 里根本没有它（本机加载 0）
3. NMTrust 没加载 → `debug.nmtrust_routed` sysctl 不存在（OID 由 nmtrust.cpp:205 注册）
4. 安装器实测 ≠ 2 → 走"补齐、已有参数永不碰"分支 → **两参原样保留，永远摘不掉**

即：摘除条件依赖"NMTrust 已在跑"，而"NMTrust 在跑"又被这两参的存在阻断。当前实现只服务
"已经在 NMTrust 路由状态下跑安装器"的场景，没有从 AMFI-关闭模式自动迁移的能力。

## 三、当前版本手动切换 NMTrust 路由（三步）

1. 从 OC config.plist 的 `NVRAM → Add → 7C436110… → boot-args` 摘掉
   `amfi_get_out_of_my_way=0x1 amfi=0x80`（NVRAM 里的也清掉，OC 重启会覆盖回 config 值）
2. `cp /Library/NullMoth/kexts/NMTrust.kext <EFI>/EFI/OC/Kexts/`，并在 config.plist
   `Kernel → Add` 加对应条目（BundlePath/ExecutablePath/PlistPath，MinKernel 按需）
3. 重启。验证：`kextstat | grep NMTrust` 有它，且 `sysctl debug.nmtrust_routed` 存在（=2 为全量路由）。
   之后再跑安装器/更新，AMFI 两参不会再被加回来

回退：config 摘除 NMTrust 条目 + 删 EFI 里的本体，重启后加回 AMFI 两参（或跑安装器，它会补上）。

## 四、待办：install.sh `--nmtrust` 自动化开关

设计要点（后面实现时照此做）：

- 触发：install.command / install.sh 显式带 `--nmtrust`；不带时维持现状（实测 routed==2 才摘，绝不自动迁移）
- 动作：
  1. config.plist 摘 AMFI 两参（PlistBuddy + 备份 + plutil lint + 失败回滚，复用现有 boot-args 直写管线），
     记入 /Library/NullMoth/removed-boot-args 供 uninstall 还原
  2. NMTrust.kext 从 /Library/NullMoth/kexts 复制到检测到的 ESP `EFI/OC/Kexts/`，config `Kernel → Add`
     插入条目（同样备份 + lint + 回滚），记录条目供 uninstall 移除
  3. 提示重启后 `sysctl debug.nmtrust_routed` 应为 2
- uninstall.sh 对称还原：移除注入的本体与 Kernel-Add 条目；白名单 NMTrustList.kext 的增删维持现状
- 非 OpenCore 机器（Clover/OpenCore-less）行为：只摘 NVRAM 两参 + 打印 NOTE，不碰任何 EFI 文件
- 文档同步：README / TROUBLESHOOTING 补 NMTrust 章节

## 五、相关代码位置

- transform_args 与摘除分支：package/install.sh 912-949（变换）、957-975（NVRAM 路）、977-1008（config.plist 路）
- 白名单生成：package/install.sh 609-642
- sysctl 注册与 routed 含义：kexts/NMTrust/nmtrust.cpp 62（2 = library-validation wrappers 全量在位）、205
- 本体缓存落位：package/install.sh 499-508
