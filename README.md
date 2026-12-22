# Cascade-3-30B-A3B — Hyperflare on DGX Spark (GB10 / SM121)

Ready-to-run launcher, `recipe.env`, and benchmark harness for serving
[`Xylolabs/Nemotron-Labs-Cascade-3-30B-A3B-NVFP4`](https://huggingface.co/Xylolabs/Nemotron-Labs-Cascade-3-30B-A3B-NVFP4)
(quantized from [`nvidia/Nemotron-Labs-Cascade-3-30B-A3B`](https://huggingface.co/nvidia/Nemotron-Labs-Cascade-3-30B-A3B))
on a single **NVIDIA DGX Spark** (GB10, `sm_121`, 121.6 GiB unified memory) using
[Hyperflare](https://github.com/NVIDIA/hyperflare-inference) (`ignition` + `helios`/`flare`)
and the [`leventct/Nemotron-Labs-Cascade-3-30B-A3B-DFlash2`](https://huggingface.co/leventct/Nemotron-Labs-Cascade-3-30B-A3B-DFlash2) drafter.

## Performance (DGX Spark, GB10 / SM121, TP1)

All runs below use `--memory-limit=-24G`, `err=0`, and pass logic + tool-call correctness gates with `>= 21 GiB` free unified RAM.

| Config | Boot | `c1_code` | `C=1` | `C=2` | `C=4` | `C=8` (peak) | Prefill | MinMem |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **Naked NVFP4 (`T007`, full)** | `10.5s` | `47.1 t/s` | `50.5 t/s` | `84.2 t/s` | **`126.8 t/s`** | `183.1 t/s` | `7,652.7 t/s` | `21.3 GiB` |
| **+ DFlash-2 `draft=7` (`T018`, full)** | **`11.6s`** | **`59.3 t/s`** | **`58.2 t/s`** | **`88.0 t/s`** | `124.8 t/s` | **`192.7 t/s`** | **`7,778.4 t/s`** | **`21.5 GiB`** |

> **Note on DFlash-2 gains:** Gains from the current day-1 community DFlash-2 drafter are **modest** (`+25.9%` on `c1_code`, `+15.2%` on `C=1`, `+5.2%` at `C=8`, roughly flat on prose). This recipe will be updated when a stronger drafter for Cascade-3 is released.

## Key Settings (`recipe.env`)

- `IGNITION_SPEC_METHOD=dflash2`, `IGNITION_MAX_CONCURRENCY=8`, `FLARE_MTP_DRAFT_TOKENS=7`
- `FLARE_EXTRA_ARGS="--memory-limit=-24G"` *(keeps ~21.5 GiB free at zero throughput cost)*
- `FLARE_SCHEDULER_POLICY=throughput`, `FLARE_PREFIX_CACHE_MEMORY=16G`, `FLARE_EMBEDDING_STORAGE=ram`

## Quick Start

```bash
# 1. Inspect resolved build-time (ignition) and serve-time (flare) commands
./start.sh --dry-run

# 2. Build/export a Hyperflare runtime core once (slow upfront; ~11s boots afterward)
./engines/hyperflare.sh export

# 3. Serve, smoke test, benchmark, and stop
./start.sh && ./smoke.sh
uv run bench/bench.py --mode full
./stop.sh
```

> **Tip:** If you're running other services or MCP containers alongside Cascade-3, lower `FLARE_PREFIX_CACHE_MEMORY` (e.g. `4G` or `0`) and/or tighten `--memory-limit` (e.g. `-32G` or `--kv-cache-limit context`).

## Credits

- Base model: [`nvidia/Nemotron-Labs-Cascade-3-30B-A3B`](https://huggingface.co/nvidia/Nemotron-Labs-Cascade-3-30B-A3B) (OpenMDW 1.1)
- NVFP4 checkpoint: [`Xylolabs/Nemotron-Labs-Cascade-3-30B-A3B-NVFP4`](https://huggingface.co/Xylolabs/Nemotron-Labs-Cascade-3-30B-A3B-NVFP4)
- DFlash-2 drafter: [`leventct/Nemotron-Labs-Cascade-3-30B-A3B-DFlash2`](https://huggingface.co/leventct/Nemotron-Labs-Cascade-3-30B-A3B-DFlash2)
- Engine & recipes: [NVIDIA/hyperflare-inference](https://github.com/NVIDIA/hyperflare-inference) & [local-inference-lab/hyperflare-recipes](https://github.com/local-inference-lab/hyperflare-recipes)
