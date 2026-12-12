# scuti_tts_kitten2

KittenTTS 2 text-to-speech (1.7B speech language model, 115 built-in voices, zero-shot voice cloning)
as a GPU library. `download()` fetches the pinned `KittenML/kitten-tts-2` revision into a folder,
`Kitten2.load()` loads one build onto an NVIDIA GPU through the `kittenml` package, and
`Kitten2.synthesize()` returns 16-bit mono WAV bytes. No web server, admin page, tokens, settings
files or Docker — other projects install it and call it. Weights are never downloaded at runtime;
call `download()` once.

## Install

```bash
uv add "scuti-tts-kitten2 @ git+https://github.com/ModelLibraries/scuti_tts_kitten2.git"
```

Kitten2 runs on the GPU, so `torch` and `torchaudio` must come from the CUDA 12.6 index; PyPI ships
CPU-only torch. Add the two blocks below to the *installing* project's `pyproject.toml` — they do
not carry over into a library's dependencies, so a project that omits them resolves CPU-only torch:

```toml
[[tool.uv.index]]
name = "pytorch-cu126"
url = "https://download.pytorch.org/whl/cu126"
explicit = true

[tool.uv.sources]
torch = { index = "pytorch-cu126" }
torchaudio = { index = "pytorch-cu126" }
```

## Windows: turn on UTF-8 mode

Set `PYTHONUTF8=1` before starting Python. The `kittenml` package reads its files without naming an
encoding, so `load()` raises `RuntimeError` on a Windows legacy code page without it.

```powershell
$env:PYTHONUTF8 = "1"
```

## Example

```python
import asyncio

from scuti_tts_kitten2 import DEFAULT_BUILD, Kitten2, download

async def main() -> None:
    await download("kitten2-weights", DEFAULT_BUILD)
    tts = await Kitten2.load("kitten2-weights", DEFAULT_BUILD)
    wav = await tts.synthesize("Hello, world.", voice="Bruno", speed=1.0)
    print(len(wav), "bytes of mono 16-bit WAV audio")
    await tts.unload()

asyncio.run(main())
```

## Interface

`BUILDS = ("packed", "emb4", "full")` and `DEFAULT_BUILD = "packed"`.

```python
await download(folder, build=DEFAULT_BUILD)
```

Downloads the pinned `KittenML/kitten-tts-2` revision
`c93cb7c271baa51d9ae8204d5277988906f235a2` into `folder`: `config.json`, `speaker/*`, `voices/*`,
`lm/*.json`, `lm/merges.txt` and the build's weight file (`lm/model-ternary.safetensors` for
`packed`, `lm/model-tl2-emb4.safetensors` for `emb4`, `lm/model.safetensors` for `full`). Files
already present are skipped. `build` must be one of `BUILDS` (else `ValueError`). Returns
`Path(folder)`.

**Decoder.** kittenml also needs the `ResembleAI/chatterbox-turbo` decoder. `download()` fetches
`s3gen_meanflow.safetensors` at revision `749d1c1a46eb10492095d68fbcf55691ccf137cd` into the normal
Hugging Face cache, and writes that revision to the cache's `refs/main` only if `refs/main` does not
already exist — it never overwrites an existing `refs/main`, so a differently-pinned decoder already
in the cache keeps working.

```python
tts = await Kitten2.load(folder, build=DEFAULT_BUILD)
tts.voices  # -> tuple of built-in voice names
wav = await tts.synthesize(text, *, voice=None, speed=1.0, reference=None, reference_text=None)
```

`load()` raises `FileNotFoundError` when the weights for `build` are not in `folder`, and
`RuntimeError` when no NVIDIA GPU is visible or the engine fails to load. `voices` is the tuple of
built-in voice names the loaded model offers.

`synthesize()` returns mono 16-bit WAV bytes at the model's sample rate (24 kHz). Give exactly one
of `voice` or `reference`:

- `voice` must be a name in `tts.voices` (else `ValueError`).
- `reference` is WAV audio (at most 10 MB) and needs `reference_text` (1 to 2,000 characters, the
  exact words the clip says; the transcript is given so the model never loads Whisper). The clip is
  written to a temp folder that exists only for the call and is deleted when it ends.

`text` must be 1 to 5,000 non-blank characters; `speed` must be exactly 1.0 (booleans refused),
else `ValueError`. Calls on one instance run one at a time. `unload()` drops the model and frees
GPU memory; calls after it raise `RuntimeError`. Errors: `ValueError` bad input,
`FileNotFoundError` missing weights, `RuntimeError` engine failure.
