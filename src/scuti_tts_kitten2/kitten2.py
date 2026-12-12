"""KittenTTS 2 text-to-speech on the GPU, with zero-shot voice cloning.

Loads the pinned `KittenML/kitten-tts-2` weights from a folder and synthesizes mono 16-bit WAV audio.
No web server, admin page, tokens, settings files or Docker — other projects install it and call it.
Weights are never downloaded at runtime; call `download()` once to fetch them from Hugging Face.
"""

from __future__ import annotations

import asyncio
import importlib
import io
import os
import sys
import tempfile
import wave
from pathlib import Path
from typing import Any

BUILDS = ("packed", "emb4", "full")
DEFAULT_BUILD = "packed"

MODEL_ID = "KittenML/kitten-tts-2"
MODEL_REVISION = "c93cb7c271baa51d9ae8204d5277988906f235a2"
DECODER_REPO = "ResembleAI/chatterbox-turbo"
DECODER_FILE = "s3gen_meanflow.safetensors"
DECODER_REVISION = "749d1c1a46eb10492095d68fbcf55691ccf137cd"

WEIGHT_FILES = {
    "packed": "lm/model-ternary.safetensors",
    "emb4": "lm/model-tl2-emb4.safetensors",
    "full": "lm/model.safetensors",
}

MAX_TEXT = 5000
MAX_REFERENCE_BYTES = 10_000_000
MIN_REFERENCE_TEXT = 1
MAX_REFERENCE_TEXT = 2000

_REQUIRED_FILES = ("config.json", "voices/voices.json")


async def download(folder: str | os.PathLike, build: str = DEFAULT_BUILD) -> Path:
    """Download the pinned KittenML/kitten-tts-2 revision for `build` into `folder`.

    `build` must be one of `BUILDS` (else `ValueError`). Files already present are skipped.
    Also seeds the kittenml decoder (`ResembleAI/chatterbox-turbo`,
    `s3gen_meanflow.safetensors` at `DECODER_REVISION`) into the normal Hugging Face cache, writing the
    revision to the cache's `refs/main` only if it does not already exist — it is never overwritten.
    Returns `Path(folder)`.
    """
    if build not in BUILDS:
        raise ValueError(f"build must be one of {BUILDS!r}, not {build!r}")
    root = Path(folder)
    try:
        await asyncio.to_thread(_download_weights, root, build)
        await asyncio.to_thread(_seed_decoder_cache)
    except RuntimeError:
        raise
    except Exception as exc:
        raise RuntimeError(f"failed to download Kitten2 build {build!r}") from exc
    return root


def _download_weights(root: Path, build: str) -> None:
    from huggingface_hub import snapshot_download

    root.mkdir(parents=True, exist_ok=True)
    patterns = list(_REQUIRED_FILES) + [
        "speaker/*",
        "voices/*",
        "lm/*.json",
        "lm/merges.txt",
        WEIGHT_FILES[build],
    ]
    try:
        snapshot_download(
            MODEL_ID,
            revision=MODEL_REVISION,
            local_dir=root,
            allow_patterns=patterns,
        )
    except Exception as exc:
        raise RuntimeError(f"failed to download Kitten2 weights for build {build!r}") from exc


def _seed_decoder_cache() -> None:
    from huggingface_hub import hf_hub_download

    try:
        decoder = Path(hf_hub_download(DECODER_REPO, DECODER_FILE, revision=DECODER_REVISION))
    except Exception as exc:
        raise RuntimeError("failed to download the KittenML decoder") from exc
    ref = decoder.parents[2] / "refs" / "main"
    if not ref.exists():
        ref.parent.mkdir(parents=True, exist_ok=True)
        ref.write_text(DECODER_REVISION, encoding="utf-8")


def _utf8_open(file: Any, mode: str = "r", buffering: int = -1, encoding: str | None = None,
               *args: Any, **kwargs: Any) -> Any:
    """`open` whose text modes default to UTF-8."""
    if "b" not in mode and encoding is None:
        encoding = "utf-8"
    return io.open(file, mode, buffering, encoding, *args, **kwargs)


def _read_kittenml_files_as_utf8() -> None:
    """kittenml opens text files without an encoding, which fails on a Windows legacy code page.
    Give its modules, and only those, an `open` that defaults to UTF-8."""
    # shortcut: covers open() calls only; if kittenml adds Path.read_text(), PYTHONUTF8=1 is the fallback.
    importlib.import_module("kittenml.kittentts2.model")  # loaded late by kittenml itself
    for name, module in list(sys.modules.items()):
        if name == "kittenml" or name.startswith("kittenml."):
            module.open = _utf8_open


class Kitten2:
    """One loaded KittenTTS 2 model on the GPU.

    Calls on an instance run one at a time, guarded by one asyncio lock.
    """

    def __init__(self, folder: Path, build: str, model: Any, voices: tuple[str, ...]) -> None:
        self._folder = folder
        self._build = build
        self._model = model
        self._voices = voices
        self._lock = asyncio.Lock()
        self._closed = False

    @classmethod
    async def load(cls, folder: str | os.PathLike, build: str = DEFAULT_BUILD) -> "Kitten2":
        """Load the weights for `build` from `folder` on the GPU.

        Raises `FileNotFoundError` when the weights are missing and `RuntimeError` when no NVIDIA GPU
        is visible or the engine fails to load.
        """
        if build not in BUILDS:
            raise ValueError(f"build must be one of {BUILDS!r}, not {build!r}")
        root = Path(folder)
        missing = [
            name
            for name in (*_REQUIRED_FILES, WEIGHT_FILES[build])
            if not (root / name).is_file()
        ]
        if missing:
            raise FileNotFoundError(
                f"Kitten2 weights missing for build {build!r} in {folder}: {', '.join(missing)}"
            )
        import torch

        if not torch.cuda.is_available():
            raise RuntimeError("Kitten2 needs an NVIDIA GPU")
        def build_model() -> Any:
            from kittenml import KittenTTS

            _read_kittenml_files_as_utf8()
            return KittenTTS(str(root), device="cuda", weights=build, decoder="default")

        try:
            model = await asyncio.to_thread(build_model)
        except Exception as exc:
            raise RuntimeError("kittenml failed to load the Kitten2 model") from exc
        voices = tuple(sorted(model.available_voices))
        if not voices:
            raise RuntimeError("Kitten2 loaded without built-in voices")
        return cls(root, build, model, voices)

    @property
    def voices(self) -> tuple[str, ...]:
        """The built-in voice names this instance can synthesize."""
        return self._voices

    async def unload(self) -> None:
        """Drop the model and free GPU memory. Calls on this instance after this raise `RuntimeError`."""
        import torch

        async with self._lock:  # wait for a running generation
            self._closed = True
            self._model = None
        torch.cuda.empty_cache()

    def _require_loaded(self) -> None:
        if self._closed or self._model is None:
            raise RuntimeError("the Kitten2 model is not loaded")

    async def synthesize(
        self,
        text: str,
        *,
        voice: str | None = None,
        speed: float = 1.0,
        reference: bytes | None = None,
        reference_text: str | None = None,
    ) -> bytes:
        """Synthesize `text` to mono 16-bit WAV bytes.

        Give exactly one of `voice` (a built-in name from `voices`) or `reference` (WAV audio with its
        transcript `reference_text`). `text` is 1 to 5,000 non-blank characters and `speed` is exactly
        1.0 (booleans refused). The reference clip lives in a temp folder only for this call.
        """
        if not isinstance(text, str) or len(text) > MAX_TEXT or not text.strip():
            raise ValueError("text must be a non-blank string with 1 to 5,000 characters")
        if isinstance(speed, bool) or not isinstance(speed, (int, float)) or speed != 1.0:
            raise ValueError("speed must be exactly 1.0")
        if voice is not None and reference is not None:
            raise ValueError("give exactly one of voice or reference, not both")
        if voice is None and reference is None:
            raise ValueError("give exactly one of voice or reference")
        if voice is not None:
            if not isinstance(voice, str) or voice not in self._voices:
                raise ValueError(f"unknown voice {voice!r}")
        if reference is not None:
            if not isinstance(reference, (bytes, bytearray)):
                raise ValueError("reference must be WAV audio bytes")
            if not 1 <= len(reference) <= MAX_REFERENCE_BYTES:
                raise ValueError(f"reference must be 1 byte to {MAX_REFERENCE_BYTES} bytes")
            if (
                not isinstance(reference_text, str)
                or not MIN_REFERENCE_TEXT <= len(reference_text) <= MAX_REFERENCE_TEXT
                or not reference_text.strip()
            ):
                raise ValueError(
                    f"reference_text must be {MIN_REFERENCE_TEXT} to {MAX_REFERENCE_TEXT} characters"
                )

        async with self._lock:
            self._require_loaded()
            try:
                pcm = await asyncio.to_thread(
                    self._generate,
                    text,
                    voice,
                    bytes(reference) if reference is not None else None,
                    reference_text,
                )
            except ValueError:
                raise
            except Exception as exc:
                raise RuntimeError("Kitten2 could not synthesize speech from that input") from exc
            return self._wav(pcm)

    def _generate(
        self,
        text: str,
        voice: str | None,
        reference: bytes | None,
        reference_text: str | None,
    ) -> bytes:
        import numpy as np

        if reference is None:
            samples = self._model.generate(text, voice=voice)
        else:
            # The model reads the reference from a file; it lives only for this call. The transcript is
            # given, so the model never loads Whisper.
            with tempfile.TemporaryDirectory(prefix="kitten2-ref-") as folder:
                reference_path = Path(folder) / "reference.wav"
                reference_path.write_bytes(reference)
                samples = self._model.generate(
                    text, reference=str(reference_path), reference_text=reference_text
                )
        if getattr(samples, "size", 0) == 0:
            raise ValueError("no speech could be made from that input")
        pcm = (np.clip(samples, -1.0, 1.0) * 32767).astype("<i2")
        return pcm.tobytes()

    def _wav(self, pcm: bytes) -> bytes:
        buffer = io.BytesIO()
        with wave.open(buffer, "wb") as wav:
            wav.setparams((1, 2, int(self._model.sample_rate), 0, "NONE", "not compressed"))
            wav.writeframes(pcm)
        return buffer.getvalue()
