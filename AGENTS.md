# scuti_tts_kitten2

KittenTTS 2 text-to-speech library on the GPU with voice cloning: `download()` + `Kitten2.load()` /
`synthesize()` / `unload()`. No web server, admin page, tokens, settings files or Docker. Other
projects install it and call it.

## Layout

- `pyproject.toml` — hatchling, `requires-python = ">=3.12"`, version `0.1.0`, src layout; only the
  dependencies this task names: `kittenml==0.9.4`, `numpy>=1.26`, `torch==2.7.1`, `torchaudio==2.7.1`,
  `transformers==5.22.1`, `huggingface-hub`. Torch comes from the CUDA 12.6 index (`[[tool.uv.index]]`
  and `[tool.uv.sources]` are in `pyproject.toml` and shown in the README).
- `src/scuti_tts_kitten2/__init__.py` — exports the public names (`__all__`); code lives in `kitten2.py`
  beside it
- `README.md` — what it does, how to install with `uv add`, one runnable asyncio example
- `AGENTS.md` and `CLAUDE.md` (exactly `@AGENTS.md`); `CHANGELOG.md` with the `0.1.0` entry
- `LICENSE` and `.gitignore` stay as they are

## Rules

- Public calls that load, infer or download are `async`; blocking work runs with `asyncio.to_thread`
- A `Kitten2` instance guards inference with one `asyncio.Lock`, so calls on it run one at a time
- Import heavy model packages (`kittenml`, `torch`) inside functions, so importing the package stays fast
- Errors are standard: `ValueError` bad input, `FileNotFoundError` missing weights, `RuntimeError`
  engine failure; messages hold no secrets and chain the cause
- No shared base package and no imports from LocalRouter
- `unload()` drops the model and frees GPU memory (`torch.cuda.empty_cache()`); calls after it raise
  `RuntimeError`. No NVIDIA GPU where one is needed: `RuntimeError` from `load()`

## download()

`download(folder, build=DEFAULT_BUILD)` has no `client` argument. It downloads the pinned
`KittenML/kitten-tts-2` revision into `folder` with `huggingface_hub.snapshot_download` inside
`asyncio.to_thread`, skipping files already present. It also seeds the kittenml decoder:
`ResembleAI/chatterbox-turbo` file `s3gen_meanflow.safetensors` at revision
`749d1c1a46eb10492095d68fbcf55691ccf137cd` into the normal Hugging Face cache, writing that revision
to the cache's `refs/main` only if it does not already exist — never overwritten. `build` must be one
of `BUILDS` (else `ValueError`). Returns `Path(folder)`.

## Do not

Do not write or run tests, commit, create a branch or worktree, or touch files outside this library.
Do not install the dependencies or download any weights.
