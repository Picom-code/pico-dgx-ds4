# GLM-5.3-Flash on 4× DGX Spark (`glm53f-4xgx10-switchless`)

Native C++/CUDA TP=4 inference engine for **[`nvidia/GLM-5.3-Flash-NVFP4`](https://huggingface.co/nvidia/GLM-5.3-Flash-NVFP4)** (`Glm5NextForConditionalGeneration`: 45-layer hybrid 34× KDA linear attention + 11× DSA sparse MLA + 128-expert NVFP4 MoE + native CUDA DFlash2 speculative decoding + BF16 vision encoder sidecar) on **four switchless 200G ConnectX-7 RoCE DGX Sparks (NVIDIA GB10 / SM121a)**.

No vLLM, no Ray, no PyTorch in the inference loop — one converted `.glw` file per rank, native RoCEv2 RingBus collectives, 1M-token Block-16 FP4 KV pool, lossless batch-vs-solo identity, ~43–47 GiB free unified RAM per Spark, and **42–44 s cold boot**.

## Weights to Use

| Component | Hugging Face Checkpoint | How It Is Used |
|---|---|---|
| **Base Model (required)** | [`nvidia/GLM-5.3-Flash-NVFP4`](https://huggingface.co/nvidia/GLM-5.3-Flash-NVFP4) | Official NVIDIA NVFP4 checkpoint (`Glm5NextForConditionalGeneration`). Convert to per-rank `rank{0..3}.w4.glw` via `glw_convert --dense w4` (keeps NVFP4 MoE bit-exact, packs dense projections to `NVFP4_B16`/`FP8_ROW`, and exports `vision.safetensors` + `tokenizer.json` for rank 0). |
| **DFlash2 Drafter (recommended)** | [`incoai/GLM-5.3-Flash-DFlash2`](https://huggingface.co/incoai/GLM-5.3-Flash-DFlash2) (validated rev `bf582e4e`) | Speculative block drafter for `--dflash2`. Pack to per-rank `dflash2_rank{0..3}.glw` via `dflash2_pack --dense w4`. |

```bash
huggingface-cli download nvidia/GLM-5.3-Flash-NVFP4 --local-dir /path/to/GLM-5.3-Flash-NVFP4
huggingface-cli download incoai/GLM-5.3-Flash-DFlash2 --revision bf582e4e --local-dir /path/to/GLM-5.3-Flash-DFlash2
```

---

## Measured Performance (4× DGX Spark, Switchless 200G RoCE Ring, Vision Encoder Loaded Idle)

All end-to-end numbers measured through the TLS OpenAI frontend (`:8888`) with the vision encoder sidecar loaded idle (`16 slots`, `1M context`, `--dense w4 --dflash2 --chunk 32768 --keep-gib 8 --interleave-pct 50`, `GLM53F_OEA=4,14,9`).

| Metric | vLLM Stack (`kindlingai` TP=4 Ring) | **`glm53f-4xgx10-switchless`** | Change |
|---|---:|---:|---:|
| **Cold Boot Time** | 717 s first / ~120–184 s snapshot | **42–44 s** (cold start) | **3–4× faster** |
| **Free Unified RAM (Head / Workers)** | 6.3 GiB idle (3.2 GiB @ 1M) / 6.5–9.7 GiB | **42.9 GiB / 46.5–46.8 GiB** | **6.8× headroom** |
| **Decode — `ab-bench` C1 Count** | 177.9–180.2 tok/s | **185.0 tok/s** | **+2.7–4.0%** |
| **Decode — `ab-bench` C1 Code** | 126.6–138.8 tok/s | **137.9 tok/s** | **At par / +8.9%** |
| **Decode — `ab-bench` C1 Prose (EN / ES)** | 68.6–70.3 / 71.7–72.3 tok/s | **71.8 / 75.7 tok/s** | **+2.1–5.6%** |
| **Decode — `bench-suite` C1 (9-prompt median)** | — | **71.2 chat / 105.1 code tok/s** | — |
| **Decode — Sampled `T=1.0, top_p=1.0` (21.4K tok)** | — | **~81–88 tok/s · 0 foreign runs** (`0.00/1K`) | **PASS** |
| **Decode — 16 Users Distinct / Copies** | — | **159.2 / 186.7 tok/s** agg (11.4 / 13.4/user) | — |
| **Decode — Copy-Draft Rewrite (`--prediction`)** | — | **246.4 tok/s** (`exact_match=True`) | — |
| **Cold Prefill — 21.9K–32.8K (`cached=0`)** | 4,499 tok/s (2,679 first after boot) | **4,692–4,782 tok/s** wall · **5,061 tok/s** @ 32K engine | **+6–12% (no warmup)** |
| **Cold Prefill — 54.7K / 111K / 168K** | — | **4,942 / 4,825 / 4,780 tok/s** engine | **~4.8–5.0K sustained** |
| **Cold Prefill — 430K / 685K** | — | **4,284 / 3,860 tok/s** engine | — |
| **Cold Needle — ~87K (`cached=0`)** | — | **FOUND** (`4,831 tok/s` prefill, 18.1 s TTFT, `58.8 tok/s` decode) | **PASS** |
| **Cold Needle — ~283K (`cached=0`)** | 312.6K found in 83.3 s (3,753 tok/s) | **FOUND** (`4,527 tok/s` prefill, 62.6 s TTFT, `35.8 tok/s` decode) | **+21% faster** |
| **Cold Needle — ~562K (`cached=0`)** | 644.0K found in 190.2 s (3,386 tok/s) | **FOUND** (`4,052 tok/s` prefill, 138.6 s TTFT, `23.9 tok/s` decode) | **+20% faster** |
| **Cold Needle — 1.03M (`cached=0`)** | 1,032.1K found in 316.4 s (3,262 tok/s, 3.2 GiB free) | **FOUND** (`3,323 tok/s` prefill, 310.7 s TTFT, `19.2 tok/s` decode, >40 GiB free) | **Faster + 13× RAM** |
| **Lossless Batch-vs-Solo Identity (`2×3`, `4×2`)** | — | **14/14 exact match (`PASS`)** | **Bit-exact** |
| **Vision `smoke_100.py` + Prefix Reuse** | max 16 images | **100 images OCR in 38.2 s**, Turn-2 prefix hit `92.3%` in `0.34 s` | **6.25× image cap** |

Recommended default sampling (configured as the server default in `glm53ffront`): **`temperature = 1.00, top_p = 0.95`**, `reasoning_effort = max`.

---

> [!CAUTION]
> ### NEVER Use Wi-Fi for Inference Traffic — ALWAYS Use Direct 200G ConnectX-7 RoCE Cables!
>
> All inter-rank inference collectives (`RingBus` RDMA all-reduce / reduce-scatter / all-gather) **and** control/weight transfers between the 4 DGX Sparks **MUST** run exclusively over the direct 200 Gbps QSFP112 ConnectX-7 RoCEv2 cables (configured in `fleet.conf` with explicit per-link RDMA HCA devices and direct cable IPs).
>
> **Never** bind `fleet.conf` control IPs, RDMA devices, or multi-node weight staging to Wi-Fi or management LAN:
> - A single 45-layer forward pass performs ~90 collectives per decode step; Wi-Fi latency/jitter kills token throughput by >10× and causes RDMA queue-pair timeouts.
> - Always verify with `ring_test` (`0` mismatched words, `~12–15 us` 8 KB all-reduce) before serving.

---

## Architecture & Feature Highlights

- **Weights (`.glw` per rank)**:
  - Routed MoE (`128` experts, `top-8`, `H=4096`, `I_local=384` per rank): **NVFP4** (`nvfp4_b16` nibbles + FP8 E4M3 per-16 scales + global FP32 `scale2`), zero re-quantization loss.
  - Dense projections (`--dense w4`): **NVFP4_B16** for KDA projections, DSA `o_proj`, and shared experts; **FP8_ROW** for DSA Q/K/indexer projections and `lm_head`.
  - KV Cache (11 DSA layers): **Block-16 FP4 KV** (`16,384` pages × `64` tokens = **1,048,576 tokens** in just **3.7 GiB/rank**).
  - Native CUDA **DFlash2** drafter (`dflash2_rank<r>.glw`, W4 NVFP4_B16, block size 16) with per-step confidence **Adaptive-K** (`{2, 3, 4, 5, 7}`), Gumbel-coupled rejection sampling (`log1pf` 32-bit exact tail), and lossless **copy-drafting** (`GLM53F_COPY=1` + OpenAI `prediction`).
- **Prefix Caching & Interleaving**:
  - Automatic page-aligned host KDA+DSA prefix checkpointing at `((prompt_len - 1) / 64) * 64` for every prompt ≥ 256 tokens (with hash deduplication) — preserves >92–99.9% prefix hits on multi-turn text and multimodal conversations even when prior `<think>` blocks are stripped.
  - 50/50 prefill/decode interleaving (`--interleave-pct 50`) and early stream completion (`GLM53F_END_EARLY=1`).
- **Multimodal Sidecar (`tools/vision/vision_encoder.py`)**:
  - Runs the checkpoint's `Glm5NextVisionModel` in BF16 on rank 0 with a 1024 MiB SHA-256 row LRU cache, supporting up to **100 images** per request (`110,000` image rows) plus video-to-timed-frames rewriting.

---

## 4× DGX Spark (GB10 / SM121a) Optimization Playbook — What Worked & What Didn't

This section captures every concrete kernel, collective, and systems lesson learned optimizing GLM-5.3-Flash from **26.6 → 86.7 tok/s decode** and **1,573 → 5,061 tok/s cold prefill** on 4× NVIDIA GB10 (`~273 GB/s` unified LPDDR5X per box, 48 SMs, 200G switchless RoCE ring). Use this playbook directly when porting future hybrid linear+sparse MoE architectures (e.g., Qwen 3.8 Flash Next) to 4× DGX Spark.

### Prefill Progression (16K–32K Cold Prompt, 4× GB10)

| Stage / Optimization | Cold Prefill Speed | Key Bottleneck Removed |
|---|---:|---|
| Baseline (BF16/FP8 dense, naive MoE/KDA/DSA) | ~1,573 tok/s | Unfused BF16 projections, slow triangular WY, naive MoE |
| W4 dense (`NVFP4_B16`) + SP BF16 mHC + NVFP4 prefill MMA | ~4,080 tok/s | 4× dense DRAM reduction + SM121a `mma.sync.aligned.m16n8k64.nvf4` |
| Fused `comm::moe_combine_rs_fp8_128` + flattened RS (`piece=3072`) | ~4,410 tok/s | `-141 ms / 16K`: warp-per-row combine + FP8 block-128 RDMA reduce-scatter |
| Native SM121a `mma_nvf4_m16n8k64` FlashMLA QK + BF16 `idx_wq_b` + fused DSA BF16 proj | ~4,615 tok/s | `-90.3 ms / 16K`: 4× Tensor Core QK peak + single fused projection launch |
| Blocked 16→32→64 Tensor-Core KDA WY inversion + 160-thread diag tiles | ~4,815 tok/s | `-80.2 ms / 16K`: 124 barriers → 4 barriers, zero-divergence diag tiles |
| `BK=512` double-buffered `k_moe_up_nvf4_ds` | ~4,910 tok/s | `-36.7 ms / 16K`: 128 barriers → 16 barriers (`91.6 TFLOPS`) |
| **`--chunk 32768` + startup scratch prewarming (`cudaMemset` / cuBLAS / indexer)** | **5,061 tok/s** | Halves weight reads per 32K + eliminates `470 ms` first-request page-fault spike |

### What Worked (High-ROI Wins on GB10)

1. **Aggressive W4 (`NVFP4_B16`) + FP8 Quantization of Decode-Bound Dense Weights**:
   - GB10 decode is 100% LPDDR5X bandwidth-bound (`~273 GB/s/box`). Moving KDA, DSA `o_proj`, shared experts, and DFlash2 to `NVFP4_B16` (0.5625 B/param) cut decode step time >2.5× with zero measurable quality loss (`0` foreign runs in 21.4K sampled tokens).
2. **Native SM121a `mma_nvf4_m16n8k64` for MoE, Dense Prefill, AND FlashMLA QK**:
   - Quantizing `Q[16, 256]` once per query row into 20 registers (`qa[4][4] + sfa[4]`) inside `k_nope_mla_ds_p` unlocked 4× Tensor Core throughput on Block-16 FP4 KV with zero dequantization unpacks.
3. **Fused MoE Combine + FP8 Block-128 Ring Reduce-Scatter (`comm::moe_combine_rs_fp8_128`)**:
   - Sorting `ex[8], pos[8]` once per row per warp, loading scales via `float4`, streaming `dout8` with `__ldcs`, and flattening `(k, lr)` across 48 blocks × 16 warps (`piece_units = 3072` = exact 2.0 rows/warp) eliminated both a full DRAM round-trip and ring stall bubbles (`-141 ms / 16K`).
4. **Blocked Tensor-Core Triangular Matrix Inversion in Linear Attention (`k_kda_wy_intra`)**:
   - Linear attention (KDA / DeltaNet / Gated DeltaNet) WY chunkwise prefill spends massive time in sequential triangular inversion if written row-by-row (`124` `__syncthreads()`). Factoring into blocked 4×4 (160 zero-divergence threads) → 16×16 → 32×32 → 64×64 Tensor Core inversions cut barriers from `124 → 4` and saved `-80.2 ms / 16K`.
5. **Larger `BK=512` Double-Buffered MoE Up-Projection + `--chunk 32768`**:
   - Staging `BK=512` (`36.5 KB` SMEM, 2 CTAs/SM) slashed `__syncthreads()` from `128 → 16` (`91.6 TFLOPS`). Doubling chunk size `16384 → 32768` halved routed-expert weight DRAM reads per 32K tokens and reduced partial-tile tail waste.
6. **Prewarming All Scratch Buffers + cuBLAS Handles at Startup**:
   - Unified memory on Grace-Blackwell GB10 faults pages lazily on first touch (`~470 ms` stall on the first 32K prefill!). Calling `cudaMemset` on MoE/KDA/indexer scratch buffers and initializing cuBLAS handles at startup made the **very first cold request** hit full `5,061 tok/s`.
7. **OEA Batch Threshold `M >= 9` (`GLM53F_OEA=4,14,9`)**:
   - Setting the lossy OEA threshold to `M >= 9` (never `M >= 8`!) guarantees solo DFlash2 verify (`K <= 7`, `M <= 8`) and small batches (`B <= 8`) stay **100% strictly lossless and bit-for-bit identical** (`batch-identity.py` 14/14 PASS) while still accelerating large batches (`C=16`).
8. **Page-Aligned Prefix Checkpointing (`((prompt_len - 1) / 64) * 64`)**:
   - For hybrid linear-attention models (KDA / DeltaNet), you cannot roll back recurrent state mid-slot without a saved checkpoint. Splitting the final prefill chunk at `((prompt_len - 1) / 64) * 64` for every prompt ≥ 256 tokens lifts multi-turn prefix reuse from ~1.5% (only exact multiples of 64) to **>92–99.9%** across both text and vision turns.

### What Didn't Work (Traps to Avoid on 4× GB10)

1. **`red.global.add.f32` Atomics for MoE Down-Projection**:
   - Replacing FP8 `dout8` + fused combine with direct `red.global.add.f32` collapsed MoE down throughput from `91.2 TFLOPS` (`6.03 ms`) down to `28.8 TFLOPS` (`19.1 ms`). Scattered 4-byte FP32 global atomics saturate GB10's L2 atomic pipelines.
2. **Low-Occupancy Fused mHC Boundary Kernel (`BM=16, 128 threads, 1 CTA/SM`)**:
   - Regressed `202 → 266 ms` due to low warp occupancy (4 warps/SM) and double reads of `fn_full`. Keeping the 2-CTA/SM 256-thread split (`k_post_and_pre_partial_sp_tc` + `k_pre_finish_norm_nvf4_sp_bf16`) was clearly faster.
3. **Forcing 2 CTAs/SM on Register-Heavy FlashMLA (`k_nope_mla_ds_p`)**:
   - Both `kBlk=32` and removing `sQ` SMEM to force 2 CTAs/SM caused register spills to local memory and regressed `+26.5 ms`. `1 CTA/SM` with `kBlk=64` and `sQ` in SMEM won decisively.
4. **Fusing KDA `Q + K + V` Prefill Projections into 1 Launch with `gm=8`**:
   - Regressed `+12.6 ms` because 3× wider `bx` striding evicted weight tiles from GB10's L2 cache. Keeping separate Q, K, V GEMM launches preserved L2 locality (whereas fusing small BF16 DSA `{kv_a, idx_wk, idx_gate, idx_wproj}` DID win because they share one tiny NVFP4 input activation).
5. **Single-Shot `comm::allgather` on Large Prefill Taps**:
   - With `--chunk >= 8192`, DFlash2 taps (`Q * 5 * 4096 * 2` bytes) exceed `ch.cap` and abort single-shot `comm::allgather`. Always use `comm::allgather_multi` for chunk-proportional buffers.
6. **Counting SSE Chunks Instead of Tokens for Speculative-Decoding Telemetry**:
   - With DFlash2 accepting 2.5–7 tokens per verify step, counting SSE `delta` chunks undercounts live streaming throughput by ~3×. Always read exact token counters from the frontend `/metrics` and emit per-chunk prefill progress for multi-chunk prompts.

---

## Build, Test & Run

### 1. Build Engine & Frontend (on Rank 0)

```bash
# C++/CUDA engine (requires CUDA 13+, SM121a / GB10)
cmake -S engine -B engine/build -DCMAKE_BUILD_TYPE=Release
cmake --build engine/build -j8

# Rust OpenAI frontend
cargo build --release --manifest-path frontend/Cargo.toml
```

### 2. Run Unit Tests

```bash
./engine/build/mhc/test_mhc
./engine/build/attn/test_dsa_layer3
./engine/build/experts/test_experts
./engine/build/kda/bench_kda_layer0
cargo test --release --manifest-path frontend/Cargo.toml
```

### 3. Convert Checkpoint (`glw_convert` + `dflash2_pack`)

```bash
for R in 0 1 2 3; do
  ./engine/build/weights/glw_convert --ckpt /path/to/GLM-5.3-Flash-NVFP4 --out /path/to/glw/rank${R}.w4.glw --rank $R --world 4 --dense w4
  ./engine/build/dflash2/dflash2_pack --ckpt /path/to/GLM-5.3-Flash-DFlash2 --out /path/to/glw/dflash2_rank${R}.glw --rank $R --world 4 --dense w4
done
```

Stage `rank<r>.w4.glw`, `dflash2_rank<r>.glw`, `glm53f_rank`, and `fleet.conf` to each Spark **over the 200G ConnectX-7 links**, then start `glm53f_rank` on ranks `0..3` and `glm53ffront` (+ optional `tools/vision/vision_encoder.py`) on rank 0.
