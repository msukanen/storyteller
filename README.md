# Storyteller

**status:** experimental — things *will* break.

Rust + LLM ... storyteller/GM.

## Tech

- Rust
- Llama-cpp-2
- NVIDIA CUDA Toolkit

## Model(s)

The model files are **not** in this repo (they're several GB; `*.gguf` is gitignored).
Download one from the sources in [models/MAPPING.md](models/MAPPING.md):

| Quant | Size | Notes |
|-------|------|-------|
| Q4_K_M | ~4.9 GB | default; save as `models/model.gguf` |
| Q5_K_M | ~5.7 GB | slightly better narration, ~13% slower; pass `--model models/model-q5km.gguf` |

Both fit on an 8 GB GPU with the default context.
