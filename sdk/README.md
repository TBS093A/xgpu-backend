# XGPU Python SDK, CLI & GitHub Action

Zero-dependency Python SDK, `xgpu` CLI, and reusable GitHub Action for the XGPU GPU compute, serving, Eval Arena, and Unified MCP platform.

## Installation

```bash
pip install -e ./sdk
```

## CLI Quickstart

```bash
# Authenticate once (saved to ~/.config/xgpu/config.json with mode 0600)
xgpu login --url https://xgpu.00x097.com --token "$XGPU_TOKEN"

# Check cluster status, GPU nodes, and models
xgpu status
xgpu nodes
xgpu models

# Pull a model from Hugging Face
xgpu pull-hf Qwen/Qwen2.5-1.5B-Instruct-GGUF --file qwen2.5-1.5b-instruct-q4_k_m.gguf --architecture LLM

# Profile a model against your live GPUs (and optionally deploy with 1 command)
xgpu optimize 6 --markdown
xgpu optimize 6 --deploy --name qwen-1.5b-fast

# Submit a GPU job and stream logs until completion
xgpu submit image-generation --params '{"ai_model_id":5,"prompts":["cyberpunk gpu rack"]}' --watch

# Chat with any Serving endpoint via OpenAI /v1/chat/completions
xgpu serve chat qwen-1.5b-fast "Explain tensor parallelism in 2 sentences."

# Run Model Evaluation Arena (LLM-as-a-Judge)
xgpu eval-arena --name "PR Bench" --endpoints 1,2 --judge 3 --rubric coding \
  --prompt "Write a thread-safe LRU cache in Python" --markdown

# Call any Core or Plugin MCP tool
xgpu mcp list
xgpu mcp call storage.get_stats
```

## Python SDK

```python
from xgpu_sdk import XgpuClient

client = XgpuClient(base_url="https://xgpu.00x097.com/api", token=os.environ["XGPU_TOKEN"])
plan = client.optimize_plan(ai_model_id=6)
print(plan["recommended_params"])

arena = client.run_eval_arena(
    name="Nightly Regression",
    endpoint_ids=[1, 2],
    prompts=["Summarize CUDA streams"],
    rubric="reasoning",
)
print(arena["leaderboard"])
```

## Reusable GitHub Action

```yaml
- name: Run XGPU Eval Arena on PR
  uses: TBS093A/xgpu-backend/sdk/action@master
  with:
    xgpu_url: https://xgpu.00x097.com/api
    xgpu_token: ${{ secrets.XGPU_TOKEN }}
    mode: eval-arena
    endpoints: "1,2"
    judge_endpoint_id: "3"
    rubric: coding
    prompts_json: '["Implement binary search", "Explain GIL"]'
```
