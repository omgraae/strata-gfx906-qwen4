# Detailed Technical Overview (`gfx906` + Strata + Qwen4-35B-A3B `GSQ-RCO`)

Deep-dive reference covering the exact software/hardware baseline, the root causes behind all four source patches in [`patches/strata-gfx906-q4lite.patch`](patches/strata-gfx906-q4lite.patch), and the benchmarked tuning decisions behind the dual-MI50 configuration.

For the high-level summary, see [`README.md`](README.md). For step-by-step installation, see [`BUILD_GUIDE.md`](BUILD_GUIDE.md).

---

## 1. Tested Hardware & Software Baseline

- **GPUs:** 2× AMD Vega 20 `gfx906` (16 GB HBM2 each, 32 GB total VRAM, wave64, no WMMA / matrix cores, no XNACK) — Instinct MI50, Instinct MI60, or Radeon Pro VII.
- **Host:** 16-core x86_64 CPU, 128 GB system RAM, Linux (GCC 16 `libstdc++`).
- **ROCm:** **TheRock** nightly at `/opt/rocm` (`10.3.0a20261129`, HIP `7.18`, `librocblas 5.9`, `libhipblas 3.9`, `/opt/rocm/llvm/bin/clang++` Clang `24.0`).
- **Engine:** Upstream **[Niko1221/Strata](https://github.com/Niko1221/Strata)** `v0.2.29` (engine `0.1.78`, base commit `3c18849`).
- **Model:**
  - Trunk: [`Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf`](https://huggingface.co/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF) — 3.25 bpw, 15.54 GB, **100.2% BF16** 5-benchmark recovery (40 layers × 256 experts = 10,240 experts, plus in-file `blk.40` MTP drafter).
  - PLE table: `ngram/Qwen4-35B-A3B-ngram-Q8_0.gguf` — 21.76 GB pinned in host RAM.

---

## 2. Source Patch Breakdown (`patches/strata-gfx906-q4lite.patch`)

Upstream Strata (`3c18849`) already implements both `STRATA_HIP_GFX906=ON` and `STRATA_GEOMETRY=q4_lite` + GSQ-RCO kernels, but combining them on Clang 24 / GCC 16 / `gfx906` requires four surgical fixes across 6 files:

### 2.1 HIP Compatibility Header Gaps (`engine/include/strata/platform/hip_compat/strata_hip.h`)

- **`#undef __noinline__` right after `<hip/hip_runtime.h>`:** HIP defines a legacy `__noinline__` macro that corrupts GCC 16 `libstdc++` `<format>` attribute syntax (`[[__gnu__::__noinline__]]`). Undefining it immediately after including the HIP headers restores clean compilation.
- **Missing CUDA-to-HIP symbol mappings:** Adds 11 mappings referenced by `qsa_select.cu`, `session.cpp`, and `peer_experts.cpp`:
  - `cudaDevAttrIntegrated`
  - `cudaMemset2D`, `cudaMemset2DAsync`
  - `cudaMemcpy2D`
  - `cudaDeviceGetPCIBusId`
  - `cudaDeviceGetP2PAttribute`, `cudaDevP2PAttrNativeAtomicSupported`
  - `cudaErrorInvalidValue`, `cudaErrorNotSupported`, `cudaErrorUnknown`
  - `cudaOccupancyMaxActiveBlocksPerMultiprocessor`

### 2.2 HIP Inline Macro Ordering (`engine/include/strata/kernels/kv_fp8.hpp`)

- Under `__HIPCC__`, defines `STRATA_KVF8_HD` as `__host__ __device__ __attribute__((always_inline)) inline` instead of `__host__ __device__ __forceinline__`.
- In Clang HIP, `__forceinline__` is a macro provided by `hip_runtime.h` rather than a built-in compiler keyword, so header inclusion order caused compile failures when `kv_fp8.hpp` was parsed before `hip_runtime.h`.

### 2.3 Grouped/Deferred Kernel Link Guards (`kv_q8.cu`, `native_qsa_indexer.cu`, `verify_kernels.cu`)

- Updates `#if !defined(__HIPCC__)` guards to `#if !defined(__HIPCC__) || defined(STRATA_HIP_GFX906)` (and `#if defined(__HIPCC__) && !defined(STRATA_HIP_GFX906)` in `kv_q8.cu`).
- Without this change, the 4 grouped/deferred entry points called by `session.cpp` and `verify.cpp` were omitted from `libstrata_kernels.a` during HIP builds, failing at link time:
  1. `kv_append_q8_groups` (`engine/src/kernels/cuda/kv_q8.cu`)
  2. `native_qsa_indexer_append_groups` (`engine/src/kernels/cuda/native_qsa_indexer.cu`)
  3. `gdn_step_norm_groups_deferred` (`engine/src/kernels/cuda/verify_kernels.cu`)
  4. `gdn_deferred_flush` (`engine/src/kernels/cuda/verify_kernels.cu`)

### 2.4 Runtime Crash Fix — `VM_L2_PROTECTION_FAULT` (`engine/src/core/conversation_copy.hpp`)

- **Symptom:** On `gfx906` (which does not support XNACK page-fault recovery), Strata reliably hung at `N - 4` tokens — right before `<|im_start|>assistant\n<think>\n`, the turn-checkpoint save boundary — and aborted after 100 s with:
  ```text
  VM_L2_PROTECTION_FAULT (PERMISSION_FAULTS: 0x5, RW: 0x1)
  ```
  The faulting virtual addresses were always unregistered pageable host heap allocations (`std::vector` at `0x000055...`). Disabling SDMA did **not** solve it:
  - With `HSA_ENABLE_SDMA=1`, the fault occurred on `XDMA`.
  - With `HSA_ENABLE_SDMA=0`, the fault simply moved to `TCP` blit kernels.
- **Root Cause:** `conversation_detail::copy_nonblocking()` issued `cudaMemcpyAsync(..., cudaMemcpyDefault, s)` directly between GPU VRAM and unregistered pageable host heap memory during turn checkpoints and RAM-cache copies. On `gfx906` without XNACK, direct GPU/DMA access to those pageable addresses triggers a fatal VM L2 protection fault.
- **Fix:** Under `#if defined(STRATA_HIP_GFX906)` in `conversation_detail::copy_nonblocking()`:
  1. Query `hipPointerGetAttributes()` on both `dst` and `src` (clearing `hipGetLastError()` for unregistered host pointers).
  2. If neither pointer is device memory, fall back to a plain `std::memcpy()` + `core::progress_beat()`.
  3. If the transfer crosses Device↔Host, stage it in `4 MiB` slices through a mutex-protected `hipHostMalloc(..., hipHostMallocPortable)` bounce buffer, synchronizing each slice so the GPU never touches pageable host heap memory directly.
- **Result:** Zero `amdgpu` page faults and zero crashes across 9+ hours of 60K–136K context OpenCode sessions, and `HSA_ENABLE_SDMA=0` is no longer needed.

---

## 3. Tuning Deep Dive & Benchmark Analysis

### 3.1 Solo MTP vs. Multi-Request Pipelining (`--batch-groups 2` vs. `--batch-groups 1 --batch-mtp`)

When running a model layer-split across 2 GPUs, Strata handles **solo** requests and **concurrent** requests differently:

- **Solo request (1 active slot):**
  - Uses the extracted `blk.40` MTP drafter (`--mtp ... --spec 3 --spec-min-p 0.5`) combined with 2-stage pipeline windows (`--pipeline-windows 2`).
  - Speculating 3 tokens ahead reaches **78% draft acceptance** on coding/thinking workloads, yielding **89–141 tok/s** (peaking at **140.6 tok/s** on coding/thinking, and sustaining **94–123 tok/s** even at **103K** live session context).
- **Concurrent requests (2+ active slots):**
  - On a layer-split multi-GPU topology, Strata's **pipelined batch groups (`--batch-groups 2`, default)** and **batched MTP (`--batch-mtp`)** cannot run simultaneously:
    - **Pipelined batch groups (`--batch-groups 2`):** Divides active requests into 2 groups that travel through GPU 0 and GPU 1 in overlapped stages — keeping both GPUs computing simultaneously. This path does not run per-slot MTP drafters.
    - **Batched MTP (`--batch-groups 1 --batch-mtp`):** Enables per-slot MTP draft verification for concurrent requests, but requires **serial execution (`--batch-groups 1`)** across the layer split (GPU 1 sits idle while GPU 0 runs the batch, and vice versa) and allocates additional per-slot VRAM for each drafter's buffers.

Head-to-head measurements on 2× 16 GB `gfx906`:

| Concurrency | Pipelined Groups (`--batch-groups 2`, no batch MTP) | Batched MTP (`--batch-groups 1 --batch-mtp`) | Outcome |
| --- | --- | --- | --- |
| **2-way parallel** | **112.5 engine tok/s** | `94.5` engine tok/s | Pipelined groups wins by **+19%** |
| **4-way parallel (`k8v4`)** | **145.0 engine tok/s** (`86.1` effective) | **OOM on GPU 1** (4 per-slot drafters) | Pipelined groups scales cleanly; batched MTP OOMs |

**Conclusion:** Keep `--mtp ... --spec 3 --spec-min-p 0.5 --pipeline-windows 2` enabled and leave `--batch-mtp` **off** (using default `--batch-groups 2`). Solo traffic automatically gets full MTP speedups, while overlapping requests automatically get faster pipelined dual-GPU throughput without per-slot drafter VRAM overhead.

---

### 3.2 100% VRAM Residency vs. 90% (`parallel: 2` vs. `parallel: 3`)

With `Qwen4-35B-A3B` (`40 layers × 256 experts = 10,240 experts`) and `262144`-token `int8` KV slots (`KL 0.0070` vs. FP16):

| Config | Resident Experts in VRAM | Free VRAM (GPU 0 / GPU 1) | `strata-pool` CPU Threads | Active Host CPU Load |
| --- | --- | --- | --- | --- |
| `"parallel": 3` (3× 256K `int8` KV) | `9,204 / 10,240` (~90%) | Tight (10% CPU expert offload) | 15 threads actively churning | **44–48% (~80+ W)** |
| `"parallel": 2` (2× 256K `int8` KV) | **`10,240 / 10,240` (100%)** | **`4.14 GiB` / `1.85 GiB`** | All 15 threads parked at `0.0%` (`futex_wait`) | **3.3%** |

Even offloading just ~10% of MoE experts to system RAM kept all 15 `strata-pool` worker threads burning ~80+ W of CPU power. Dropping from 3 slots to 2 slots (`512K` total `int8` KV) crosses the 100% VRAM residency threshold with comfortable headroom on both GPUs (`4.14 GiB` and `1.85 GiB` free), eliminating CPU offload entirely.

To ensure concurrency never breaks 100% residency, `--prefill 2048 --no-prefill-borrow` prevents prefill scratch buffers from borrowing VRAM away from the expert cache during concurrent requests.

---

### 3.3 Prompt Caching & OpenCode Prefix Stability

Vega 20 (`gfx906`) has high HBM2 bandwidth (making MoE decode fast) but **no matrix cores (WMMA)**, so cold prompt prefill runs at **~621–750 tok/s** across 4.5K–136K tokens. High prompt cache hit rates are therefore crucial for snappy multi-turn coding sessions:

- **Warm multi-turn cache hit rate:** **99.7%–99.98%**, surviving interleaved side requests.
  - `7.2K`-token prompt: **`9.22 s` → `137 ms`**
  - `103K`-token prompt: **`171 ms`**
- **`"env_to_user": true`:** OpenCode injects a per-session `<env>` metadata block into the system prompt by default, which would otherwise bust the KV prefix cache whenever a new session starts. Setting `"env_to_user": true` moves that block out of the system prompt so the **~6.8K system + tools prefix** stays cached across sessions.

---

### 3.4 Complete Benchmark Summary

| Workload / Config | Measured Result |
| --- | --- |
| **Solo decode (MTP `--spec 3`)** | **89–141 tok/s** (coding/thinking `140.6 tok/s`, 78% draft accept; 103K live session `94–123 tok/s`) |
| **Cold prompt prefill** | **~621–750 tok/s** (4.5K–136K tokens; Vega 20 lacks matrix cores) |
| **Warm multi-turn prompt cache** | **99.7%–99.98% hit rate** (`7.2K` prompt `9.22 s` → `137 ms`; `103K` prompt `171 ms`), survives interleaved side requests |
| **Parallelism (`--batch-groups 2` vs. `--batch-groups 1 --batch-mtp`)** | 2-way: **112.5** vs. `94.5` engine tok/s (**+19%**); 4-way (`k8v4`): **145.0** engine tok/s (`86.1` eff) vs. OOM on GPU 1 with 4 slot drafters |
| **VRAM residency (`parallel: 2` vs. `3`, `int8` KV)** | `10,240/10,240` experts in VRAM parks all 15 `strata-pool` threads at `0.0%` (`futex_wait`), dropping CPU load from **44–48% (~80+ W)** to **3.3%** |
| **Long-run stability (post `conversation_copy.hpp` fix)** | Zero `amdgpu` page faults and zero engine crashes across 9+ hours of 60K–136K context OpenCode sessions |
