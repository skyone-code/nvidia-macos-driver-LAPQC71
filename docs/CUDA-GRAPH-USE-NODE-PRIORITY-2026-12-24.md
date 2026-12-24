# CUDA Graph `UseNodePriority` instantiate flag 兼容（2026-12-24）

## 问题

PyTorch 2.16 在 `aten/src/ATen/cuda/CUDAGraph.cpp` 的
`CUDAGraph::instantiate()` 中对所有 CUDA 11.4+ 构建固定调用：

```cpp
cudaGraphInstantiateWithFlags(&graph_exec_, graph_,
    cudaGraphInstantiateFlagAutoFreeOnLaunch |
    cudaGraphInstantiateFlagUseNodePriority);
```

NVK `libcuda_nvk.dylib` 的 `build_exec_snapshot()` 只允许
`AutoFreeOnLaunch` 位，组合 flags `1 | 8` 被拒绝并返回
`CUDA_ERROR_NOT_SUPPORTED`，Python 侧表现为 `instantiate()` 抛出
`cudaErrorNotSupported`，各引擎只能回退 eager，RVC 实时图性能受影响。

## 修改

- `cuda/cuda_subset.h`
  - 新增 `CUDA_GRAPH_INSTANTIATE_FLAG_USE_NODE_PRIORITY 8ULL`。
- `cuda/cuda_graph.c`
  - `build_exec_snapshot()` 允许 `AutoFreeOnLaunch | UseNodePriority`；
    其余未知位仍返回 `CUDA_ERROR_NOT_SUPPORTED`。
  - NVK 图捕获记录的所有节点优先级均为默认 0，因此 `UseNodePriority`
    当前按无差异语义接受，不改变节点执行顺序或结果。
- `cuda/include/cuda_runtime_api.h`
  - `cudaGraphInstantiateFlags` 补上 CUDA 12.9 已有的
    `cudaGraphInstantiateFlagUseNodePriority = 8`。
- `cuda/tests/cuda_graph.c`
  - 新增组合 flags `1 | 8` 实例化成功检查，以及未知 bit 仍返回
    `cudaErrorNotSupported` 的检查。
- 重编并 ad-hoc 签名 `cuda/build-sm75/libcuda_nvk.dylib`，同步到
  `targets/sm_75/lib/libcuda_nvk.dylib` 和
  `/Library/SkyOneCode/cuda-sm75/lib/libcuda_nvk.dylib`；旧安装文件备份在
  `/tmp/cuda-sm75-backup-graph-20261224/libcuda_nvk.dylib`。
  （2026-12-25 收口时重新构建并更新 SHA，原因见 `CUDA-DRIVER-API-12.9-2026-12-25.md`。）

## 产物 SHA256

- `targets/sm_75/lib/libcuda_nvk.dylib` / 已安装
  `/Library/SkyOneCode/cuda-sm75/lib/libcuda_nvk.dylib`:
  `bb4675cd14d78c5d41a35c99d1a5ffa50480a73cf8d6764afe0fa2f6e25a6a6b`

## 验证

- `cuda/build-sm75/cuda_graph kernels/vector_add.sm_75.cubin`：全部 PASS
  （含组合 instantiate flags 用例；未知 bit 拒绝用例）。
- PyTorch 2.16 安装环境：`torch.cuda.CUDAGraph(keep_graph=True)` 在非默认流
  capture → `instantiate()` → `replay()` 成功，输出与 eager 参考误差 `0.0`。
- `targets/sm_75/verify.sh`：通过（`vector_add PASS=4`、`cublaslt PASS=13`、
  `gemm_ex PASS=67`、`batched PASS=6`）。
- 未修改 CUDA / 驱动发行版本号。