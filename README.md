# Qwen4-35B-A3B (`GSQ-RCO`) on Dual AMD `gfx906` (MI50 / MI60) with Strata

Run **[Qwen4-35B-A3B-GSQ-RCO (`IQ3_XXS`)](https://huggingface.co/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF)** at **100% VRAM residency** (all 10,240 experts + MTP drafter + **512K total `int8` KV cache**) on **2× 16 GB AMD Vega 20 (`gfx906`)** GPUs using **[Niko1221/Strata](https://github.com/Niko1221/Strata)** (`v0.2.29`, commit `3c18849`) and **TheRock ROCm**.

---

## Why This Patch Exists

Upstream Strata already includes both a `gfx906` HIP backend and Qwen4 (`q4_lite` + GSQ-RCO) support, **but combining them on modern ROCm (TheRock / Clang 24 / GCC 16) fails to build and crashes at runtime on `gfx906`:**

1. **Build & link fixes** — Resolves HIP/CUDA compatibility header gaps, a `__noinline__` macro clash with GCC 16 `libstdc++`, HIP inline macro ordering, and missing `#if` link guards for 4 grouped/deferred kernels.
2. **Fixes a hard GPU page-fault crash (`VM_L2_PROTECTION_FAULT`)** — On `gfx906` (which lacks XNACK), Strata reliably hung right before turn checkpoints and crashed after 100 s whenever it copied directly between VRAM and pageable host heap memory (even with `HSA_ENABLE_SDMA=0`). Staging Device↔Host transfers through a pinned bounce buffer in `conversation_copy.hpp` eliminates the fault completely.

**Bottom line:** With this 6-file patch ([`patches/strata-gfx906-q4lite.patch`](patches/strata-gfx906-q4lite.patch)), a pair of inexpensive 16 GB HBM2 cards delivers **89–141 tok/s** solo decode, **112.5 tok/s** 2-way parallel throughput, **~170 ms** warm cache hits at 103K context, **3.3% host CPU usage**, and **zero crashes** across 9+ hours of heavy agentic coding sessions.

---

## Target Hardware & Software

| Component | Target / Tested Baseline |
| --- | --- |
| **GPUs** | **2× 16 GB AMD Vega 20 (`gfx906`)** — Instinct **MI50**, **MI60**, or **Radeon Pro VII** (32 GB total HBM2, wave64, no WMMA, no XNACK) |
| **Host System** | x86_64 Linux, 16-core CPU, **128 GB RAM** (Strata pins the 21.76 GB PLE n-gram table in host RAM, so 64 GB+ RAM is recommended) |
| **ROCm Stack** | **TheRock** nightly ROCm at `/opt/rocm` (`10.3.0a20261129`, HIP `7.18`, Clang `24.0`, GCC 16 `libstdc++`) |
| **Model** | `Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS` (3.25 bpw, 15.54 GB, **100.2% BF16** 5-benchmark recovery) + `Qwen4-35B-A3B-ngram-Q8_0.gguf` (21.76 GB PLE table) |

---

## Performance Overview

Measured on **2× 16 GB `gfx906`** with `"parallel": 2`, `2 × 256K` (`512K` total) `int8` KV cache, and 100% of all 10,240 experts resident in VRAM (`4.14 GiB` free on GPU 0, `1.85 GiB` free on GPU 1):

| Metric | Measured Result | Notes |
| --- | --- | --- |
| **Solo decode (MTP `--spec 3`)** | **89–141 tok/s** | Coding/thinking hits **140.6 tok/s** (78% draft accept); 103K live context runs **94–123 tok/s** |
| **2-way parallel decode** | **112.5 tok/s** | Pipelined groups (`--batch-groups 2`), **+19% faster** than batched MTP (`94.5 tok/s`) |
| **4-way parallel decode (`k8v4`)** | **145.0 engine tok/s** | `86.1` effective tok/s; enabling 4 per-slot MTP drafters OOMs GPU 1 |
| **Cold prompt prefill** | **~621–750 tok/s** | 4.5K–136K tokens (limited by Vega 20 lacking matrix cores / WMMA) |
| **Warm multi-turn prompt cache** | **99.7%–99.98% hit rate** | `7.2K` prompt: `9.22 s → 137 ms`; `103K` prompt: `171 ms`; survives interleaved side requests |
| **Host CPU load (100% VRAM)** | **3.3%** | All 15 `strata-pool` threads idle (`0.0%`), down from **44–48% (~80+ W)** at 90% VRAM (`parallel: 3`) |
| **Stability** | **0 faults / 0 crashes** | Verified across 9+ hours of 60K–136K context OpenCode sessions |

---

## Why the MTP Drafter Isn't Used During 2-Way Parallelism

This is the most common question about the dual-GPU config, so here is the short version:

- **The MTP drafter *is* loaded and active for solo requests.** When 1 request is running, Strata uses the in-file `blk.40` MTP drafter (`--spec 3`) plus 2-stage pipelining (`--pipeline-windows 2`) to speculate 3 tokens ahead and reach **89–141 tok/s**.
- **For 2 concurrent requests, Strata's pipelined batching (`--batch-groups 2`) and batched MTP (`--batch-mtp`) are mutually exclusive on a layer-split 2-GPU setup:**
  - **Pipelined groups (`--batch-groups 2`, no batch MTP):** Splits the 2 requests across the 2 GPUs so **GPU 0 and GPU 1 stay busy simultaneously** (GPU 0 runs layers for Request A while GPU 1 runs layers for Request B).
  - **Batched MTP (`--batch-groups 1 --batch-mtp`):** Forces **serial execution** across the layer split — both requests move through GPU 0 together, then GPU 1 together, leaving one GPU idle on every half-pass — and allocates extra VRAM per slot for draft state.
- **Pipelining wins head-to-head:**
  - At **2-way parallelism**, keeping both GPUs fed without the drafter delivers **112.5 tok/s** vs. **94.5 tok/s** with batched MTP (**+19%**).
  - At **4-way parallelism**, pipelining scales to **145.0 engine tok/s**, while 4 per-slot drafters **OOM GPU 1**.

By passing `--mtp ... --spec 3` while leaving `--batch-mtp` **off** (using default `--batch-groups 2`), you automatically get **speculative decoding when solo** and **pipelined multi-GPU throughput when concurrent**.

---

## How to Get There (Quick Path)

1. **Patch & build Strata** — Clone `Niko1221/Strata`, apply [`patches/strata-gfx906-q4lite.patch`](patches/strata-gfx906-q4lite.patch), and build with `-DSTRATA_HIP_GFX906=ON -DSTRATA_GEOMETRY=q4_lite -DSTRATA_NATIVE_EXPERTS=ON` using TheRock Clang.
2. **Prepare the model** — Split the 40-layer trunk (`qwen4_split_gguf.py`), build the IQ pack (`iq_pack.py --compat-bf16`), extract the `blk.40` MTP drafter (`qwen4_mtp_rt.py`), and generate the 40×256 expert profile (`make_profile.py`).
3. **Configure for 100% VRAM residency** — Start from [`configs/strata-qwen4-2xmi50.example.json`](configs/strata-qwen4-2xmi50.example.json) (`"parallel": 2`, `--max-context 262144 --kv int8`, `--prefill 2048 --no-prefill-borrow`, `--mtp ... --spec 3 --pipeline-windows 2`, `"env_to_user": true`).
4. **Run as a service & connect a client** — Deploy with [`configs/strata-qwen4.service.example`](configs/strata-qwen4.service.example) and connect OpenCode using [`configs/opencode.example.json`](configs/opencode.example.json).

---

## Further Reading

- **[`BUILD_GUIDE.md`](BUILD_GUIDE.md)** — Complete step-by-step build, model preparation, configuration, systemd service, and OpenCode setup instructions.
- **[`DETAILED_OVERVIEW.md`](DETAILED_OVERVIEW.md)** — Deep dive into the 4 source patches (including the `VM_L2_PROTECTION_FAULT` root cause and fix), VRAM/CPU residency trade-offs, batch pipelining vs. MTP benchmarks, and prompt cache tuning.

---

## Credits & License

- Inference engine: [Niko1221/Strata](https://github.com/Niko1221/Strata) (MIT)
- Model quantization: [ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF](https://huggingface.co/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF) (Apache-2.0; GSQ `arXiv:2604.18556`, RCO `arXiv:2605.00649`)
- Patches and documentation in this repository: MIT License (see [`LICENSE`](LICENSE))
