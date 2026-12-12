# DHD-MedImage: MedGemma 2 26B text encoder through PolyStrata (`DualHeadStrataEncode`)

- Node (this repository): https://github.com/pottokao-dotcom/ComfyUI-DualHead-Dragon (branch `med-v091`)
- Weights (8-step DiT, entry / projection layer): https://huggingface.co/pottokao/DHD-MedImage
- Release notes, documentation and workflows: https://github.com/pottokao-dotcom/DHD-MedImage

## Quick install

Total time: about 5 minutes of building, plus downloading about 24 GB of model files (17.0 GB GGUF, about 6.5 GB
DiT, plus the projection and the VAE), plus the first image (see step 3). Nothing else needs to be compiled for this path.

0. **Put the node into ComfyUI's `custom_nodes/` folder** (the folder name must stay `ComfyUI-DualHead-Dragon`):

   ```
   cd ComfyUI/custom_nodes
   git clone -b med-v091 https://github.com/pottokao-dotcom/ComfyUI-DualHead-Dragon
   cd ComfyUI-DualHead-Dragon
   ```

   For this MedGemma 2 path you do **not** need `--recursive`, the `vendor/llama.cpp` submodule or `python build.py`.
   Those build the embedded llama.cpp that only the other Dual-Head Dragon nodes use (`DualHeadDragonLoader`, and
   `TextEncodeQwenImage21DualHead` / `DualHeadRewrite`, which need its CLIP). Without it ComfyUI prints one warning
   (`DualHeadDragonLoader is unavailable ...; DualHeadStrataEncode and DHDMedModelPatch work without it ...`) and the
   MedGemma 2 nodes load normally. To enable the other nodes later, run in this folder
   `git submodule update --init vendor/llama.cpp` and then `python build.py` with ComfyUI's Python (needs `nvcc` on
   `PATH`; about 6.5 minutes and 0.5 GB on the test machine; see `README.md`).

1. **Build the text-encoder tools (one command, about 5 minutes), from the node folder:**

   ```
   bash tools/poly_serve/install_polystrata.sh
   ```

   It checks the prerequisites below, downloads PolyStrata into `tools/poly_serve/PolyStrata` (git-ignored),
   checks out the tested commit `0d73bb294`, applies `tools/poly_serve/patches/0001-dh-hidden-dump.patch`, builds
   `poly_hidden_dump`, the resident server `poly_hidden_dump_serve` and the tokenizer `poly_tok`, runs a self-check and
   writes `tools/poly_serve/polystrata.env.sh`. The node reads that file by itself, so you do not have to set
   `POLYSTRATA_DIR`, `POLY_TOK`, `POLY_TOK_LIB` or `POLY_HD_SERVE` (variables you do set still win).
   Options: `--dir <where to put PolyStrata>`, `--cuda <CUDA toolkit dir>`, `--cuda-arch 120`, `--jobs N` (default 6),
   `--llama-dir <your llama.cpp>`, `--force` (rebuild); `--help` lists them. Running it again skips finished steps.

2. **Put the model files in ComfyUI's `models/` folders** (exact names; the workflow refers to them):

   | file | folder |
   |---|---|
   | `medgemma-2-26B-A4B-it-UD-Q4_K_XL.gguf` (text model, 17.0 GB) from [`unsloth/medgemma-2-26B-A4B-it-GGUF`](https://huggingface.co/unsloth/medgemma-2-26B-A4B-it-GGUF); use of MedGemma is governed by Google's [Health AI Developer Foundations (HAI-DEF) terms](https://developers.google.com/health-ai-developer-foundations/terms) | `models/text_encoders/` |
   | `medgemma2_proccoral_fullmed_v2.pt` (projection / entry layer, from [DHD-MedImage](https://huggingface.co/pottokao/DHD-MedImage)) | `models/text_encoders/` |
   | `dhd_med_v091_8step_mxfp8.safetensors` (8-step DiT, mxfp8, 6.5 GB, from [DHD-MedImage](https://huggingface.co/pottokao/DHD-MedImage)) | `models/diffusion_models/` |
   | `ae.safetensors` (standard Z-Image / FLUX VAE) from [`Comfy-Org/Z-Image-Turbo`](https://huggingface.co/Comfy-Org/Z-Image-Turbo), file `split_files/vae/ae.safetensors` | `models/vae/` |

3. **Start ComfyUI and load the workflow** [`workflows/medgemma2/dhd_med_v091_8step_16gb.json`](../workflows/medgemma2/dhd_med_v091_8step_16gb.json)
   (the same file is in the [release](https://github.com/pottokao-dotcom/DHD-MedImage)'s `workflows/` folder; notes in [`workflows/medgemma2/USAGE.md`](../workflows/medgemma2/USAGE.md)).
   The node's `model_path` input names the GGUF, so no environment variable is needed.

   **The first image is slow; it is loading, not hung.** The first run starts the 26B engine and reads about 17 GB
   (GGUF) plus about 6.5 GB (DiT). Only when the model files are on a fast local disk and already in the system file
   cache does the first image take about 8–12 s; from a slow disk, USB drive or network share it can take several
   minutes (measured: 170 s and 335 s from a network-mounted hard disk). From the second image on it is about 2.5–2.8 s
   on an RTX 5070 Ti 16 GB.

### Prerequisites (versions verified on the test machine)

| what | needed | verified with | how to get it |
|---|---|---|---|
| OS | Linux (x86-64) | Ubuntu 26.04 LTS, kernel 7.0 | Windows: WSL2 (untested) |
| ComfyUI | a version with `comfy_kitchen` mxfp8 support (the DiT file is mxfp8) and `comfy.text_encoders.qwen_image21`; older versions are untested | 0.41.0 | update ComfyUI |
| system RAM | about 20 GB used while generating (10.4 GB of it pinned memory for the experts outside VRAM); 32 GB is the minimum (untested), 64 GB recommended | 93 GB machine | |
| GPU VRAM | 16 GB with the tested settings | RTX 5070 Ti 16 GB (peak 15.3 GB) | lower `gpu_experts` on less VRAM (untested) |
| git | any recent | 2.53.0 | `sudo apt install git` |
| CMake | >= 3.24 | 4.4.3 | `pip install --user cmake ninja` or distro package |
| Ninja | required (the serve build reads `build.ninja`; make is not enough) | 1.13.2 | `pip install --user ninja` or `sudo apt install ninja-build` |
| C++ compiler | C++20 (GCC 11+) | GCC 15.2.0 | `sudo apt install build-essential` |
| CUDA toolkit (`nvcc`, cuBLAS) | >= 12.8; >= 13.0 for RTX 50 (sm_120) | 13.0 (V13.0.88) | developer.nvidia.com/cuda-downloads (the driver alone is not enough) |
| GPU architecture | detected with `nvidia-smi`, or `--cuda-arch` | sm_120 (RTX 5070 Ti, driver 595.71) | RTX 50 = 120, RTX 40 = 89, RTX 30 = 86 |
| free disk | about 0.5 GB (the script asks for 2 GB) | 508 MB after install | |
| llama.cpp (for `poly_tok`) | **nothing extra**: built from the llama.cpp copy PolyStrata ships (`engine/third_party/strata-llama`), CPU only, linked statically | same | `--llama-dir` uses your own llama.cpp build instead |
| network | `https://github.com/VecSzn/PolyStrata` (once) | | `--repo-url` for a mirror or local clone |

Measured on the test machine (12 CPU threads, `--jobs 6`): first install 4 min 42 s wall (of which `poly_hidden_dump`
238 s), peak memory of one build process 2.6 GB; second run 2 s (everything skipped); `--force` rebuild 4 min 28 s.

**Tested on:** one machine, one GPU model (NVIDIA GeForce RTX 5070 Ti 16 GB, sm_120), Ubuntu 26.04 Linux, CUDA 13.0,
GCC 15.2. Other operating systems, CUDA versions, compilers and GPU architectures have not been tested. The
end-to-end check (fresh clone of this branch, installer, no `build.py`, ComfyUI 0.41.0, the API workflow) gave images
pixel-identical to an earlier ComfyUI run of the same release.

### Troubleshooting (messages printed by `install_polystrata.sh`)

Every failure ends with a `Next:` line. The common ones:

| message starts with | what to do |
|---|---|
| `this installer supports Linux only` | use WSL2 (Ubuntu) with the CUDA toolkit for WSL, or build by hand (appendix) |
| `git not found` | `sudo apt install git` |
| `cmake not found` / `cmake X is too old` | `pip install --user --upgrade cmake ninja`, make sure `~/.local/bin` is on `PATH` |
| `ninja not found` | `pip install --user ninja` or `sudo apt install ninja-build` |
| `no C++ compiler found` / `cannot compile C++20` | install GCC 11+ (`build-essential`); pick one with `CXX=g++-13 bash tools/poly_serve/install_polystrata.sh` |
| `CUDA toolkit (nvcc) not found` | install the CUDA toolkit; pass `--cuda /usr/local/cuda-13.0` or set `CUDA_HOME` |
| `CUDA X is too old` / `CUDA X with sm_120 (RTX 50)` | install CUDA 13.0 or newer and pass `--cuda` |
| `cuBLAS (libcublas.so) not found` | install the full toolkit, not only the compiler package |
| `cannot detect the GPU architecture` / `nvidia-smi did not report a GPU` | pass `--cuda-arch 120` (RTX 50), `89` (RTX 40), `86` (RTX 30) |
| `nvcc X cannot compile for sm_N with ...` | your GCC is newer than your CUDA supports: `CXX=g++-13 ...`, or a newer CUDA |
| `only N GB free` | free space, or `--dir /path/with/space` |
| `... exists and is not a git checkout` / `is at ..., not the base commit` / `has local changes` | use a fresh `--dir` (or delete that folder) |
| `could not fetch` | check internet / proxy; or clone PolyStrata yourself and pass `--repo-url /path/to/clone` |
| `the patch does not apply` | the folder is not a clean `0d73bb294` checkout: use a fresh `--dir` |
| `CMake configure failed` | read `<dir>/install-configure.log`; usually CUDA/compiler mismatch; fix, then `--force` |
| `building poly_hidden_dump failed` | read `<dir>/install-build.log`; `Killed` means out of memory: `--jobs 2` |
| `building poly_hidden_dump_serve failed` | read `<dir>/install-serve.log`; `mode=oneshot` still works without it |
| `building the bundled llama.cpp library` / `linking poly_tok failed` | read `<dir>/install-tok.log`; or `--llama-dir /path/to/llama.cpp` |
| `self-check failed` | see the `FAIL` lines (missing file, unresolved library, no usage text); run again with `--force` |

After the install, if the node says `poly_tok failed` or `poly_hidden_dump_serve exited`, check that
`tools/poly_serve/polystrata.env.sh` points at existing files (re-run the installer) and read ComfyUI's console.

---

This path encodes the prompt with a 26B MoE text model (MedGemma 2 26B / Gemma 4 26B, GGUF Q4) run by
[PolyStrata](https://github.com/VecSzn/PolyStrata), projects the tapped hidden states with the Dual-Head
projection (`W_out`), and feeds them to the Z-Image DiT. Nodes:

- **DualHeadStrataEncode**: engine `polystrata_gemma4` (the only engine this release supports; the other choices,
  `polystrata_qwen4` and `strata_nvfp4`, need external scripts that are not part of this public release), `model_path` (absolute path or a file name in
  `models/text_encoders`), `projection_path` (absolute path or a file name in `models/diffusion_models`, `unet`,
  `checkpoints` or `text_encoders`), `layers` `2,23`, `gpu_experts`, `max_context`, `mode` (`resident` / `oneshot`),
  `vram_reserve_mib`.
- **DHD Med Model Patch (skip cap_embedder)**: put it between the DiT loader and the sampler; the projection
  already outputs the DiT hidden size, so the DiT's own `cap_embedder` is replaced by identity for that model clone.

**Prompt expansion (the PE / rewrite step) is not wired into this path yet**: the prompt you type is encoded as is.

## Required settings

After the Quick install you only need the GGUF (the node's `model_path`, or `POLY_GGUF`). The installer writes
`POLYSTRATA_DIR`, `POLY_TOK`, `POLY_TOK_LIB` and `POLY_HD_SERVE` to `tools/poly_serve/polystrata.env.sh`, which the node
reads when those variables are not set in the environment (a variable you set always wins). Without that file nothing has
a built-in default: a missing required setting raises an error that names the variable or input. For a manual setup see
[`env.example.sh`](../env.example.sh) (not sourced automatically; copy, fill in, `source` before starting ComfyUI).

| Variable | Needed for | Meaning |
|---|---|---|
| `POLYSTRATA_DIR` | `mode=oneshot`; building `tools/poly_serve` | PolyStrata checkout with the dh-hidden-dump patch, built in `build-poly/` |
| `POLY_GGUF` | when `model_path` is empty | text model GGUF (`model_path` wins when filled) |
| `POLY_TOK` | always (tokenizer) | `poly_tok` binary; optional if it is at `$POLYSTRATA_DIR/tools/dh_hidden_dump/poly_tok` |
| `POLY_TOK_LIB` | optional | lib dirs for `poly_tok` (llama.cpp `build/bin`, CUDA `lib64`), prepended to `LD_LIBRARY_PATH` |
| `POLY_HD_SERVE` | optional | resident server binary; default `tools/poly_serve/poly_hidden_dump_serve` in this node |
| `POLYSTRATA_BUILD_DIR` | optional, build only | PolyStrata build dir if not `$POLYSTRATA_DIR/build-poly` |
| `STRATA_GPU_EXPERTS` | set by the node | from the `gpu_experts` input; export only to run the wrapper by hand |
| `POLYSTRATA_Q4_DIR`, `STRATA_TE_DIR`, `POLY_PY` | other engines only | `polystrata_qwen4`, `strata_nvfp4` (not part of DHD-MedImage) |

In `oneshot` mode the node always passes the resolved model file to the PolyStrata wrapper as `POLY_GGUF`
(the public wrapper requires it), so an empty environment variable does not break it as long as `model_path` is set.

## Tested settings (16 GB GPU)

- Text model: MedGemma 2 26B A4B, GGUF Q4 (UD-Q4_K_XL); `layers` `2,23`; `max_context` 1024.
- `gpu_experts` **930** with the mxfp8 DiT at 768x768 on 16 GB (about 1 GB margin). Features are bit-identical
  for any expert count; only speed and VRAM change. 2400 only fits when the text model runs alone (`oneshot`).
- DiT: `dhd_med_v091_8step_mxfp8.safetensors` (mxfp8) + DHD Med Model Patch; VAE `ae.safetensors`.
- 768x768, `ModelSamplingAuraFlow` shift 3, `KSampler` `res_multistep` / `simple`, 8 steps, cfg 1.0
  (negative = `ConditioningZeroOut`).

## Appendix A: manual install (what the installer does)

### A.1 PolyStrata patch

The node needs PolyStrata's `poly_hidden_dump` (per-layer hidden-state exit) and `poly_tok`, from
`tools/poly_serve/patches/0001-dh-hidden-dump.patch` (in this node; the same file as the [release](https://github.com/pottokao-dotcom/DHD-MedImage)'s `patches/`), applied on upstream commit `0d73bb294`:

```
git clone https://github.com/VecSzn/PolyStrata.git && cd PolyStrata
git checkout 0d73bb2946e2d2276cd92cffdd2c65c7505931c1
git am /path/to/ComfyUI-DualHead-Dragon/tools/poly_serve/patches/0001-dh-hidden-dump.patch
cmake -S engine -B build-poly -G Ninja -DCMAKE_BUILD_TYPE=Release \
      -DCMAKE_CUDA_COMPILER=/path/to/cuda/bin/nvcc -DCMAKE_CUDA_ARCHITECTURES=120 \
      -DSTRATA_ENABLE_CUDA=ON -DSTRATA_BUILD_POLY=ON -DSTRATA_NATIVE_EXPERTS=ON \
      -DSTRATA_Q6K_EXPERTS=ON -DSTRATA_OWN_CPU_QUANT=ON -DSTRATA_GEOMETRY=flash_next -DSTRATA_BUILD_TESTS=OFF
cmake --build build-poly --target poly_hidden_dump
```

`poly_tok` (tokenizer only) can be built from the llama.cpp copy inside PolyStrata, CPU only and static, which is
what the installer does (tokens checked identical to a llama.cpp `749f688` build on 6 prompts):

```
L=engine/third_party/strata-llama
cmake -S $L -B build-tok -G Ninja -DCMAKE_BUILD_TYPE=Release -DBUILD_SHARED_LIBS=OFF -DGGML_CUDA=OFF \
      -DGGML_NATIVE=OFF -DGGML_OPENMP=OFF -DGGML_BLAS=OFF -DLLAMA_OPENSSL=OFF -DLLAMA_BUILD_COMMON=OFF \
      -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_TOOLS=OFF -DLLAMA_BUILD_EXAMPLES=OFF -DLLAMA_BUILD_SERVER=OFF -DLLAMA_BUILD_APP=OFF
cmake --build build-tok --target llama -j6
c++ -O2 -std=c++17 tools/dh_hidden_dump/poly_tok.cpp -o tools/dh_hidden_dump/poly_tok -I$L/include -I$L/ggml/include \
    -Wl,--start-group $(find build-tok -name 'libllama.a' -o -name 'libggml*.a') -Wl,--end-group -lpthread -ldl -lm
```

Building it against a separate shared llama.cpp is described in the patch's `tools/dh_hidden_dump/README.md`
(then set `POLY_TOK_LIB` to its lib dirs).
Only tested on RTX 50 series (`sm_120`) with CUDA 13.

### A.2 Building `tools/poly_serve` (resident mode)

`mode=resident` keeps the 26B loaded next to the DiT between images. It uses `poly_hidden_dump_serve`
(`hidden_dump_serve.cpp` = `poly_hidden_dump` + `--serve`), compiled against your existing PolyStrata build tree:

```
export POLYSTRATA_DIR=/path/to/PolyStrata      # or POLYSTRATA_BUILD_DIR=/path/to/build-poly
tools/poly_serve/build_poly_serve.sh           # -> tools/poly_serve/poly_hidden_dump_serve
```

The script compiles one file and links the tree's objects read-only. The compiler, defines (including
`STRATA_VERSION`), include dirs, CUDA paths and libraries are read from that tree's `build.ninja` / `CMakeCache.txt`,
so it must be a Ninja build that already built `poly_hidden_dump`. Without the binary, use `mode=oneshot`.
