# Strata `gfx906` + Qwen4-35B-A3B (`GSQ-RCO`) Setup & Patches

Terse build, patch, and tuning guide for running **[ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF](https://huggingface.co/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF)** (`IQ3_XXS`) on **2× 16 GB AMD Vega 20 (`gfx906`: Instinct MI50 / MI60 / Radeon Pro VII)** using upstream **[Niko1221/Strata](https://github.com/Niko1221/Strata)** (`v0.2.29`, engine `0.1.78`, base commit `3c18849`) and **TheRock** ROCm (`10.3.0a20261129`, HIP `7.18`, Clang `24.0`).

---

## 1. Hardware & Software Baseline

- **GPUs**: 2× AMD Vega 20 `gfx906` (16 GB HBM2 each, 32 GB total VRAM, wave64, no WMMA, no XNACK)
- **Host**: 16-core x86_64 CPU, 128 GB RAM, Linux (GCC 16 libstdc++)
- **ROCm**: TheRock nightly at `/opt/rocm` (`librocblas 5.9`, `libhipblas 3.9`, `/opt/rocm/llvm/bin/clang++`)
- **Model**: `Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf` (3.25 bpw, 15.54 GB — 100.2% BF16 5-benchmark recovery) + `ngram/Qwen4-35B-A3B-ngram-Q8_0.gguf` (21.76 GB, Strata's pinned PLE table)

---

## 2. Required Source Patches (`patches/strata-gfx906-q4lite.patch`)

Upstream Strata (`3c18849`) includes both `STRATA_HIP_GFX906=ON` and `STRATA_GEOMETRY=q4_lite` + GSQ-RCO kernels, but combining them on Clang 24 / GCC 16 / `gfx906` requires four surgical fixes across 6 files:

1. **HIP compat header gaps (`engine/include/strata/platform/hip_compat/strata_hip.h`)**
   - `#undef __noinline__` right after `<hip/hip_runtime.h>` — prevents HIP's legacy macro from breaking GCC 16 libstdc++ `<format>` (`[[__gnu__::__noinline__]]`).
   - Add missing CUDA-to-HIP mappings used by `qsa_select.cu`, `session.cpp`, and `peer_experts.cpp`:
     `cudaDevAttrIntegrated`, `cudaMemset2D`, `cudaMemset2DAsync`, `cudaDeviceGetPCIBusId`, `cudaDeviceGetP2PAttribute`, `cudaDevP2PAttrNativeAtomicSupported`, `cudaErrorInvalidValue`, `cudaErrorNotSupported`, `cudaErrorUnknown`, `cudaMemcpy2D`, `cudaOccupancyMaxActiveBlocksPerMultiprocessor`.
2. **HIP inline macro ordering (`engine/include/strata/kernels/kv_fp8.hpp`)**
   - Under `__HIPCC__`, define `STRATA_KVF8_HD` as `__host__ __device__ __attribute__((always_inline)) inline` (in Clang HIP, `__forceinline__` is a macro from `hip_runtime.h`, not a compiler keyword).
3. **Grouped/deferred kernel link guards (`kv_q8.cu`, `native_qsa_indexer.cu`, `verify_kernels.cu`)**
   - Change `#if !defined(__HIPCC__)` -> `#if !defined(__HIPCC__) || defined(STRATA_HIP_GFX906)` (and `#if defined(__HIPCC__) && !defined(STRATA_HIP_GFX906)` in `kv_q8.cu`) so the 4 entry points called by `session.cpp`/`verify.cpp` (`kv_append_q8_groups`, `native_qsa_indexer_append_groups`, `gdn_step_norm_groups_deferred`, `gdn_deferred_flush`) are compiled into `libstrata_kernels.a`.
4. **Runtime crash fix — `VM_L2_PROTECTION_FAULT` on turn checkpoints & RAM cache (`engine/src/core/conversation_copy.hpp`)**
   - **Symptom**: On `gfx906` without XNACK, Strata reliably hung at `N - 4` tokens (right before `<|im_start|>assistant\n<think>\n`, the turn-checkpoint save boundary) and aborted after 100 s with `VM_L2_PROTECTION_FAULT (PERMISSION_FAULTS: 0x5, RW: 0x1)` on pageable `std::vector` heap addresses (`0x000055...`) — faulting on `XDMA` with `HSA_ENABLE_SDMA=1` and on `TCP` blit kernels with `HSA_ENABLE_SDMA=0`.
   - **Fix**: In `conversation_detail::copy_nonblocking()` under `#if defined(STRATA_HIP_GFX906)`, detect Device↔Host transfers via `hipPointerGetAttributes()` (clearing `hipGetLastError()` for unregistered host pointers) and stage them in `4 MiB` slices through a mutex-protected `hipHostMalloc(..., hipHostMallocPortable)` buffer so the GPU never touches pageable heap memory directly.

---

## 3. Build & Model Preparation

```bash
# 1. Clone Strata, apply patch, and build (disable unrelated strata-inkling which invokes enable_language(CUDA))
git clone --depth 1 https://github.com/Niko1221/Strata.git
git -C Strata apply ../patches/strata-gfx906-q4lite.patch

cmake -S Strata/engine -B Strata/build-906-q4lite -G Ninja \
  -DCMAKE_BUILD_TYPE=Release \
  -DSTRATA_HIP_GFX906=ON \
  -DCMAKE_HIP_ARCHITECTURES=gfx906 \
  -DSTRATA_GEOMETRY=q4_lite \
  -DSTRATA_NATIVE_EXPERTS=ON \
  -DSTRATA_BUILD_TESTS=OFF \
  -DSTRATA_BUILD_INKLING=OFF \
  -DCMAKE_PREFIX_PATH=/opt/rocm \
  -DCMAKE_C_COMPILER=/opt/rocm/llvm/bin/clang \
  -DCMAKE_CXX_COMPILER=/opt/rocm/llvm/bin/clang++ \
  -DCMAKE_HIP_COMPILER=/opt/rocm/llvm/bin/clang++
ninja -C Strata/build-906-q4lite strata -j "$(nproc)"

# 2. Create Python venv for Strata tools and server
python3 -m venv Strata/.venv
Strata/.venv/bin/pip install -r Strata/terminal/requirements.txt

# 3. Prepare trunk GGUF, IQ pack, in-file blk.40 MTP drafter, and 40x256 expert profile
Strata/.venv/bin/python3 Strata/terminal/tools/qwen4_split_gguf.py \
  --gguf models/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf \
  --out  prepared/qwen4-35b-a3b-iq3_xxs-trunk40.gguf

Strata/.venv/bin/python3 Strata/terminal/tools/iq_pack.py \
  --gguf prepared/qwen4-35b-a3b-iq3_xxs-trunk40.gguf \
  --out  prepared/pack-iq3_xxs-trunk40 --compat-bf16

Strata/.venv/bin/python3 Strata/terminal/tools/qwen4_mtp_rt.py \
  --gguf models/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf \
  --out  prepared/mtp-rt-blk40 --experts native
cp Strata/terminal/data/draft_vocab.bin prepared/mtp-rt-blk40/

Strata/.venv/bin/python3 Strata/terminal/tools/make_profile.py \
  --no-base --n-layer 40 --n-expert 256 --out prepared/expert-profile.bin
```

---

## 4. Optimal Dual-MI50 Configuration

Example templates are provided in `configs/`:
- `configs/strata-qwen4-2xmi50.example.json` — Strata engine config
- `configs/strata-qwen4.service.example` — systemd service unit
- `configs/opencode.example.json` — OpenCode v2 default model config

Key settings:
- **`"parallel": 2` + `--max-context 262144 --kv int8`**: Fits **100% of all 10,240 experts** + MTP drafter + **2 × 256K (`512K` total) `int8` KV** (KL `0.0070` vs. FP16) inside 32 GB VRAM (`4.14 GiB` free on GPU 0, `1.85 GiB` free on GPU 1).
- **`--prefill 2048 --no-prefill-borrow`**: Prevents prefill scratch from borrowing expert-cache VRAM during concurrent requests.
- **`--mtp ... --spec 3 --spec-min-p 0.5 --pipeline-windows 2`**: Solo requests use MTP + 2-stage pipelining; concurrent requests use default pipelined batch groups (`--batch-groups 2`).
- **`"env_to_user": true`**: Moves OpenCode's per-session `<env>` block out of the system prompt so the ~6.8K system+tools prefix stays cached across sessions.
- **Env**: `HSA_ENABLE_COREDUMP=0`, `STRATA_NO_ARENA_THP=1` (`HSA_ENABLE_SDMA=0` is **not** needed once `conversation_copy.hpp` is patched).

---

## 5. Key Tuning Findings & Measured Performance

| Workload / Config | Measured Result |
| --- | --- |
| **Solo decode (MTP `--spec 3`)** | **89–141 tok/s** (coding/thinking `140.6 tok/s`, 78% draft accept; 103K live session `94–123 tok/s`) |
| **Cold prompt prefill** | **~621–750 tok/s** (4.5K–136K tokens; Vega 20 lacks matrix cores) |
| **Warm multi-turn prompt cache** | **99.7%–99.98% hit rate** (`7.2K` prompt `9.22 s` -> `137 ms`; `103K` prompt `171 ms`), survives interleaved side requests |
| **Parallelism (`--batch-groups 2` vs `--batch-groups 1 --batch-mtp`)** | Pipelined groups wins decisively: 2-way **112.5** vs `94.5` engine tok/s (+19%); 4-way (`k8v4`) **145.0** engine tok/s (`86.1` eff) vs OOM on GPU 1 with 4 slot drafters |
| **100% VRAM residency vs 90% (`parallel: 2` vs `3`, `int8` KV)** | Moving from `9,204/10,240` to `10,240/10,240` experts in VRAM parks all 15 `strata-pool` CPU threads at `0.0%` (`futex_wait`), cutting active CPU load from **44–48% (~80+ W)** to **3.3%** |
| **Stability (post `conversation_copy.hpp` fix)** | Zero `amdgpu` page faults and zero engine crashes across 9+ hours of 60K–136K context OpenCode sessions |

---

## Credits & License

- Inference engine: [Niko1221/Strata](https://github.com/Niko1221/Strata) (MIT)
- Model quantization: [ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF](https://huggingface.co/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF) (Apache-2.0; GSQ `arXiv:2604.18556`, RCO `arXiv:2605.00649`)
- Patches and documentation in this repository: MIT License (see `LICENSE`).
