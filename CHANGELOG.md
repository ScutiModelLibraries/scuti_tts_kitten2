# Changelog

## 0.1.0

- Loads on Windows without `PYTHONUTF8=1`: `kittenml`'s own modules read text files as UTF-8.

The `TTS_Kitten2_Model` service became the `scuti_tts_kitten2` library: no web server, tokens or
settings; just `Kitten2.load()` and `Kitten2.synthesize()` (with one-call voice cloning) plus
`download()` for the model weights and the kittenml decoder. Voice cloning takes `reference` (WAV
bytes) and `reference_text`; the clip lives in a temp folder only for the call. The service lives on
at git tag `service-final`; this repo keeps only the library, `pyproject.toml`, `README.md`,
`AGENTS.md`, `CLAUDE.md`, `LICENSE` and `.gitignore`.
