# RecoverSSM on Ascend A2 (910B4) | 实验性算子优化

> 本分支是 **算子研究原型**，基于 vLLM-Ascend 0.30.0 fork。它不会修改默认 vLLM 服务、注册新的正式 backend 或自动开启 RecoverSSM。最新社区完整 RecoverSSM 集成尚未回迁至0.30.0，A2服务端仍待验证。

## 已实现的内容

- 原版 RecoverSSM Verify/Commit 的 A2 可执行性验证，使用 upstream [PR #21568](https://github.com/vllm-project/vllm-ascend/pull/21568) 的真实源文件，见 [SOURCE.md](SOURCE.md)；仓库不会覆盖安装文件。
- `forward_commit.py`：按接受顺序恢复 FP32 checkpoint，适配64-row tile，减少反向复合中间矩阵，保留额外历史边界写回。
- `verify_a2.py`：将共享 Q/K 归一化及门控预计算后复用；基于等价状态投影生成输出，最后一轮不再构造无用更新状态。适用 D128、FP32 状态、BF16激活、GDN K/V head 比1:3、Q4。
- `fused_step_a2.py`：连续 Decode 中，将上一轮已接受的 replay 恢复与下一轮 Verify 融合；前后 compact replay 使用独立缓冲，避免跨 tile 读写冲突。需要 in-place final checkpoint 和合法的独立边界页。

## 真机代表性数据

48 层 GDN 合成张量，固定 MTP3，NPU 解码整图。以下均为单张 910B4 模拟相应每 rank 几何的测量，不是完整模型 tok/s。

| 几何 | batch | 原 GDN ms | 官方 RecoverSSM ms | A2 优化融合 ms | 状态显存减少 |
|---|---:|---:|---:|---:|---:|
| TP1 | 32 | 35.66 | 61.44 | **37.94** | 71.0% |
| TP2 每rank | 32 | 18.71 | 31.05 | **19.26** | 71.0% |

详见 [完整实验口径与结果](validation/RESULTS.zh-CN.md) · [机器可读数据](validation/results.json)。

## 复现实验

需要已配置的 Ascend 910B4/A2 运行环境、匹配的 vLLM/Ascend 0.30.0、torch/torch-npu、Triton 和当前 `fla_npu` AscendC GDN reference。已验证 SoC225、Triton3.6.0、Torch2.10/torch-npu2.10.post7。无需模型文件或服务端口。请在空闲实验设备上执行，由运行者选择 `ASCEND_RT_VISIBLE_DEVICES`；脚本在可见设备0运行。48层 B32 同时分配两套实验状态和临时参考，占用较大 HBM，建议使用完整空闲64GiB卡。所有输出使用新目录。

```bash
cd examples/a2_recoverssm
# CPU-only: check input hashes, Python syntax, and recorded result arithmetic
python3 verify_package.py

# NPU: official operators, independent FP64 reference, graph replay
python3 run_microbench.py ./results/native_tp1 --tp 1 --batches 1 16 32
python3 run_microbench.py ./results/native_tp2 --tp 2 --batches 1 16 32

# NPU: individual optimization screens
python3 tune_a2.py ./results/tiling --tp 1 --batches 16 32
python3 tune_verify.py ./results/verify --tp 1 --batches 16 32
python3 tune_fused.py ./results/fused_single --tp 1 --batches 16 32

# NPU: all 48 GDN layers, continuous decode fused comparison
python3 run_fused_multilayer.py ./results/fused_tp1 --tp 1 --batches 16 32
python3 run_fused_multilayer.py ./results/fused_tp2 --tp 2 --batches 16 32
```

另外 `run_multilayer.py` 复现原官方多层 commit，`run_combined.py` 对比分离的 A2 优化。所有脚本输出 `status.json` 和 `progress.log`；保留编译错误、失败条件与数值验证结果，不把 UB 溢出组计入有效时延。

## 未完成及下一步

- 正式框架 RecoverSSM 回迁以及 GDN 缓存 layout、地址生命周期、卷积状态、真实 align 边界、请求完成/取消/抢占及缓存迁移正确性。
- 动态 MTP0–3、实际 TP1/DP2/TP2 服务和 Qwen27B W8A8/C8 组合；不将 A2 合成 TP2 几何当作双卡服务支持。
- 融合仅在已知连续 decode、合法页归属且可正确延迟提交的请求上使用。需要立即提交、分支/回退/驱逐的请求应采用已验证的独立路径。
- 完整模型任务精度、持续运行、整机吞吐和真正 KV/状态池容量收益。

**不要直接把合成状态的 GiB 节省当成生产显存池增加，也不要使用上述 ms 数字推算完整 LLM 的 tok/s。**
