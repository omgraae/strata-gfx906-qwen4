# Build & Setup Guide (`gfx906` + Strata + Qwen4-35B-A3B `GSQ-RCO`)

Step-by-step instructions for patching and building **[Niko1221/Strata](https://github.com/Niko1221/Strata)** (`v0.2.29`, engine `0.1.78`, base commit `3c18849`) for **2× 16 GB AMD Vega 20 (`gfx906`)** GPUs, preparing **[Qwen4-35B-A3B-GSQ-RCO (`IQ3_XXS`)](https://huggingface.co/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF)**, and running it as a local inference server.

For a high-level summary of results, see [`README.md`](README.md). For patch internals and tuning benchmarks, see [`DETAILED_OVERVIEW.md`](DETAILED_OVERVIEW.md).

---

## Prerequisites

- **GPUs:** 2× 16 GB AMD `gfx906` (Instinct MI50, MI60, or Radeon Pro VII; 32 GB total VRAM).
- **Host RAM:** Enough system memory to hold Strata's pinned 21.76 GB PLE n-gram table plus OS/host buffers (tested on 128 GB RAM; 64 GB+ recommended).
- **ROCm:** **TheRock** ROCm installed at `/opt/rocm` (tested with nightly `10.3.0a20261129`, HIP `7.18`, Clang `24.0`, `librocblas 5.9`, `libhipblas 3.9`, GCC 16 `libstdc++`).
- **Build tools:** `git`, `cmake`, `ninja`, `python3` (`venv` + `pip`).
- **Model files** downloaded from [ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF](https://huggingface.co/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF):
  - `models/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf` (and `-00002-of-00002.gguf`, 15.54 GB total)
  - `models/ngram/Qwen4-35B-A3B-ngram-Q8_0.gguf` (21.76 GB, Strata's pinned PLE table)

> **Directory layout assumption:** The example configs in [`configs/`](configs/) assume a working root of `/opt/strata-qwen4` containing `Strata/`, `models/`, and `prepared/`. Adjust paths in the commands and JSON/service files if you install elsewhere.

---

## 1. Clone, Patch, and Build Strata

Clone upstream Strata, apply [`patches/strata-gfx906-q4lite.patch`](patches/strata-gfx906-q4lite.patch), and build the `strata` binary with `gfx906` HIP + `q4_lite` geometry enabled:

```bash
git clone --depth 1 https://github.com/Niko1221/Strata.git
git -C Strata apply /path/to/patches/strata-gfx906-q4lite.patch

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
```

> **Why `-DSTRATA_BUILD_INKLING=OFF`?** The unrelated `strata-inkling` target invokes `enable_language(CUDA)`, which fails in a pure ROCm/HIP environment.

---

## 2. Create the Python Virtual Environment

Install the dependencies required by Strata's model preparation scripts and OpenAI-compatible HTTP server:

```bash
python3 -m venv Strata/.venv
Strata/.venv/bin/pip install -r Strata/terminal/requirements.txt
```

---

## 3. Prepare Model Artifacts

Run the four preparation steps to produce the 40-layer trunk GGUF, IQ pack, extracted `blk.40` MTP drafter, and 40×256 expert profile:

```bash
mkdir -p prepared

# 1. Split out the 40-layer trunk GGUF
Strata/.venv/bin/python3 Strata/terminal/tools/qwen4_split_gguf.py \
  --gguf models/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf \
  --out  prepared/qwen4-35b-a3b-iq3_xxs-trunk40.gguf

# 2. Build the IQ pack (with BF16 compatibility)
Strata/.venv/bin/python3 Strata/terminal/tools/iq_pack.py \
  --gguf prepared/qwen4-35b-a3b-iq3_xxs-trunk40.gguf \
  --out  prepared/pack-iq3_xxs-trunk40 --compat-bf16

# 3. Extract the in-file blk.40 MTP drafter and copy its draft vocab
Strata/.venv/bin/python3 Strata/terminal/tools/qwen4_mtp_rt.py \
  --gguf models/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf \
  --out  prepared/mtp-rt-blk40 --experts native
cp Strata/terminal/data/draft_vocab.bin prepared/mtp-rt-blk40/

# 4. Generate the 40-layer x 256-expert profile
Strata/.venv/bin/python3 Strata/terminal/tools/make_profile.py \
  --no-base --n-layer 40 --n-expert 256 --out prepared/expert-profile.bin
```

---

## 4. Configure the Strata Server

Copy [`configs/strata-qwen4-2xmi50.example.json`](configs/strata-qwen4-2xmi50.example.json) to `/opt/strata-qwen4/strata-qwen4-2xmi50.json` and update paths if needed.

### Key Configuration Flags Explained

| Setting | Purpose |
| --- | --- |
| `"parallel": 2`, `--max-context 262144 --kv int8` | Fits **100% of all 10,240 experts** + MTP drafter + **2 × 256K (`512K` total) `int8` KV** (KL `0.0070` vs. FP16) inside 32 GB VRAM (`4.14 GiB` free on GPU 0, `1.85 GiB` free on GPU 1), keeping all 15 CPU offload threads parked at `0.0%`. |
| `--prefill 2048 --no-prefill-borrow` | Prevents prefill scratch allocations from evicting/borrowing expert-cache VRAM during concurrent requests. |
| `--mtp ... --spec 3 --spec-min-p 0.5 --pipeline-windows 2` | Enables MTP speculative decoding + 2-stage pipelining for **solo** requests. Leaving `--batch-mtp` **off** keeps Strata's default `--batch-groups 2` pipelining active for concurrent requests (19% faster at 2-way than batched MTP). |
| `--vram-reserve-mib 512`, `"gpu": [0, 1]`, `"layer_split": "auto"` | Reserves 512 MiB headroom per GPU and splits layers automatically across both `gfx906` cards. |
| `"env_to_user": true` | Moves OpenCode's per-session `<env>` block out of the system prompt so the ~6.8K system+tools prefix remains cached across sessions. |
| `HSA_ENABLE_COREDUMP=0`, `STRATA_NO_ARENA_THP=1` | Disables GPU coredump stalls and transparent hugepages on Strata's arena. Note that **`HSA_ENABLE_SDMA=0` is no longer needed** once `conversation_copy.hpp` is patched. |

### Quick Foreground Smoke Test

Before installing the systemd service, you can start the server directly to verify startup, VRAM residency, and both GPUs:

```bash
cd /opt/strata-qwen4
PYTHONPATH=/opt/strata-qwen4/Strata/terminal \
HSA_ENABLE_COREDUMP=0 \
STRATA_NO_ARENA_THP=1 \
PATH=/opt/rocm/bin:$PATH \
  /opt/strata-qwen4/Strata/.venv/bin/python3 -m serve.server \
    --engine strata \
    --config /opt/strata-qwen4/strata-qwen4-2xmi50.json \
    --host 0.0.0.0 --port 8080 --no-api-key
```

---

## 5. Run as a `systemd` Service (Optional)

1. Copy [`configs/strata-qwen4.service.example`](configs/strata-qwen4.service.example) to `/etc/systemd/system/strata-qwen4.service`.
2. Replace `YOUR_USER` in `User=` and `Group=` with your local user (make sure that user can access `/dev/kfd` and `/dev/dri` via the `video` and `render` supplementary groups).
3. Keep `LimitMEMLOCK=infinity` so Strata can pin the 21.76 GB PLE table and pinned staging buffers in host RAM.
4. Enable and start the service:

```bash
sudo systemctl daemon-reload
sudo systemctl enable --now strata-qwen4
sudo journalctl -u strata-qwen4 -f
```

---

## 6. Connect OpenCode v2 (Optional)

Copy [`configs/opencode.example.json`](configs/opencode.example.json) into your OpenCode configuration location (adjusting `baseURL` if OpenCode runs on a different host). It configures:

- Provider endpoint `http://127.0.0.1:8080/v1` (OpenAI-compatible)
- Reasoning field compatibility (`"reasoningField": "reasoning_content"`) with `low`, `none`, and `budget` (4096-token) variants
- Context limits (`262144` total, `229376` input, `32768` output) with automatic compaction at a `32768`-token buffer
