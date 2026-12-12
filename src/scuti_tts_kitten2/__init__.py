"""scuti_tts_kitten2 — KittenTTS 2 text-to-speech on the GPU with voice cloning.

Load pinned KittenML/kitten-tts-2 weights from a folder and synthesize mono 16-bit WAV audio.
No web server; other projects install it and call it.
"""

from .kitten2 import BUILDS, DEFAULT_BUILD, Kitten2, download

__all__ = ["BUILDS", "DEFAULT_BUILD", "Kitten2", "download"]
__version__ = "0.1.0"
