# Source provenance and scope

The `source/` tree is an isolated, byte-preserved snapshot of the RecoverSSM operator and accompanying original upstream tests from vLLM-Ascend [PR #21568](https://github.com/vllm-project/vllm-ascend/pull/21568), merged commit `382dcb27e0af58e95c845d102de9e9d280ca939b`.

`source-manifest.json` records each upstream path, length, SHA-256 and Git blob SHA-1. `run_microbench.py` checks this manifest before importing the exact operators in the isolated process. The original copyright and SPDX headers remain intact. The snapshot is **not installed into** `vllm_ascend`, and does not change stock `vllm serve`. The included upstream test sources are provenance/reference material; the independent A2 harness is `run_microbench.py`.

The full framework integration of RecoverSSM is not backported here. See the [upstream RFC](https://github.com/vllm-project/vllm-ascend/issues/19987) and [framework PR #22045](https://github.com/vllm-project/vllm-ascend/pull/22045).
