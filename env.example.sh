# Example environment for the DualHeadStrataEncode node (DHD-MedImage / PolyStrata path).
# NOT sourced automatically: copy it somewhere private, fill in your paths, and `source` it before starting ComfyUI.
# Easier: bash tools/poly_serve/install_polystrata.sh builds everything and writes tools/poly_serve/polystrata.env.sh,
# which the node reads by itself (then only POLY_GGUF / the node's model_path is needed).
# Nothing in the node has a built-in default for these; a missing required one raises an error naming it.

# --- polystrata_gemma4 engine (Gemma 4 26B / MedGemma 2 26B) -------------------------------------------
# PolyStrata checkout with patches/0001-dh-hidden-dump.patch applied (base 0d73bb294) and target
# poly_hidden_dump built in $POLYSTRATA_DIR/build-poly. Required for mode=oneshot and for build_poly_serve.sh.
export POLYSTRATA_DIR=/path/to/PolyStrata
# Text model GGUF used when the node's model_path input is empty (model_path wins when filled).
export POLY_GGUF=/path/to/models/text_encoders/medgemma-2-26B-A4B-it-UD-Q4_K_XL.gguf
# poly_tok tokenizer binary (built from PolyStrata's tools/dh_hidden_dump/poly_tok.cpp against llama.cpp).
# Optional if it sits at $POLYSTRATA_DIR/tools/dh_hidden_dump/poly_tok.
export POLY_TOK=/path/to/PolyStrata/tools/dh_hidden_dump/poly_tok
# Optional: lib dirs poly_tok needs at run time (llama.cpp's build/bin, plus CUDA's lib64 for a CUDA llama.cpp),
# prepended to LD_LIBRARY_PATH for poly_tok only. Leave unset if poly_tok finds them on its own (rpath).
export POLY_TOK_LIB=/path/to/llama.cpp/build/bin:/path/to/cuda/lib64
# Optional: resident server binary. Default: tools/poly_serve/poly_hidden_dump_serve inside this node
# (built by tools/poly_serve/build_poly_serve.sh).
# export POLY_HD_SERVE=/path/to/poly_hidden_dump_serve
# Optional, build only: PolyStrata build dir if it is not $POLYSTRATA_DIR/build-poly.
# export POLYSTRATA_BUILD_DIR=/path/to/PolyStrata/build-poly
# STRATA_GPU_EXPERTS is set by the node from its gpu_experts input; export it only to run the wrapper by hand.
# export STRATA_GPU_EXPERTS=930

# --- other engines (not part of the DHD-MedImage path; only if you select them) ---------------------------
# polystrata_qwen4: checkout providing tools/dh_hidden_dump/poly_te_dump_q4.sh
# export POLYSTRATA_Q4_DIR=/path/to/PolyStrata-qwen4
# strata_nvfp4: checkout providing tools/te_dump/te_dump.py, and the Python that runs it
# export STRATA_TE_DIR=/path/to/strata-nvfp4-te
# export POLY_PY=/path/to/venv/bin/python
