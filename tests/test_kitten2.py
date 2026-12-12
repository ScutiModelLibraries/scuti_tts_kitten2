import asyncio
import sys
import types
from pathlib import Path

import numpy as np
import pytest

from scuti_tts_kitten2 import Kitten2, download


@pytest.fixture(autouse=True)
def fakes(monkeypatch, tmp_path):
    cache = tmp_path / "cache" / "models--decoder"
    seen = {}

    def snapshot_download(repo, *, local_dir, allow_patterns, **kw):
        seen["patterns"] = allow_patterns
        for name in allow_patterns:
            if "*" not in name:
                target = Path(local_dir) / name
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_bytes(b"x")

    def hf_hub_download(repo, name, *, revision):
        target = cache / "snapshots" / revision / name
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(b"x")
        return str(target)

    class KittenTTS:
        sample_rate = 24000
        available_voices = {"b", "a"}

        def __init__(self, *a, **kw):
            pass

        def generate(self, text, *, voice=None, reference=None, reference_text=None):
            if text == "boom":
                raise KeyError("engine")
            if reference:
                seen["clip"] = (reference, Path(reference).read_bytes(), reference_text)
            return np.zeros(0 if text == "silent" else 4)

    monkeypatch.setitem(sys.modules, "huggingface_hub", types.SimpleNamespace(
        snapshot_download=snapshot_download, hf_hub_download=hf_hub_download))
    monkeypatch.setitem(sys.modules, "torch", types.SimpleNamespace(
        cuda=types.SimpleNamespace(is_available=lambda: True, empty_cache=lambda: None)))
    monkeypatch.setitem(sys.modules, "kittenml", types.SimpleNamespace(KittenTTS=KittenTTS))
    seen["module"] = types.ModuleType("kittenml.kittentts2.model")
    monkeypatch.setitem(sys.modules, "kittenml.kittentts2.model", seen["module"])
    seen["ref"] = cache / "refs" / "main"
    return seen


def test_decoder_ref_is_never_overwritten(fakes, tmp_path):
    asyncio.run(download(tmp_path / "w"))
    assert fakes["ref"].read_text().startswith("749d")
    assert "lm/model-ternary.safetensors" in fakes["patterns"]
    fakes["ref"].write_text("mine")
    asyncio.run(download(tmp_path / "w"))
    assert fakes["ref"].read_text() == "mine"


def test_speak_clone_and_unload(fakes, tmp_path):
    async def go():
        with pytest.raises(FileNotFoundError):
            await Kitten2.load(tmp_path / "w")
        model = await Kitten2.load(await download(tmp_path / "w"))
        assert model.voices == ("a", "b")
        assert (await model.synthesize("hi", voice="a"))[:4] == b"RIFF"
        await model.synthesize("hi", reference=b"clip", reference_text="said")
        path, content, said = fakes["clip"]
        assert (content, said) == (b"clip", "said") and not Path(path).exists()
        for kwargs in ({"text": "hi"}, {"text": "hi", "voice": "z"}, {"text": "hi", "voice": "a", "speed": 2},
                       {"text": "hi", "reference": b"c"}, {"text": "silent", "voice": "a"},
                       {"text": "hi", "voice": "a", "reference": b"c", "reference_text": "t"}):
            with pytest.raises(ValueError):
                await model.synthesize(kwargs.pop("text"), **kwargs)
        with pytest.raises(RuntimeError):
            await model.synthesize("boom", voice="a")
        await model.unload()
        with pytest.raises(RuntimeError):
            await model.synthesize("hi", voice="a")

    asyncio.run(go())


def test_only_kittenml_modules_read_text_as_utf8(fakes, tmp_path):
    asyncio.run(_load(tmp_path))
    opener = fakes["module"].open
    path = tmp_path / "voices.json"
    path.write_bytes("é ā".encode("utf-8"))
    with opener(path) as file:
        assert file.encoding == "utf-8" and file.read() == "é ā"
    with opener(path, "rb") as file:
        assert file.read() == "é ā".encode("utf-8")
    assert "open" not in vars(sys.modules[__name__])


async def _load(tmp_path):
    await Kitten2.load(await download(tmp_path / "w"))
