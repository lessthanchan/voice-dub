"""TTS engine registry. Add a model = add one class + one REGISTRY entry."""
import torch

_load = torch.load  # Chatterbox checkpoints are CUDA-pickled; remap so they load on MPS/CPU
torch.load = lambda *a, **k: _load(*a, **{**k, "map_location": torch.device("cpu")})
DEVICE = "mps" if torch.backends.mps.is_available() else "cuda" if torch.cuda.is_available() else "cpu"


class ChatterboxMTL:
    label = "Chatterbox Multilingual (23 languages, voice clone)"
    params = {"exaggeration": (0.0, 1.0, 0.5, "감정 세기"), "cfg_weight": (0.0, 1.0, 0.5, "속도/말투 (낮을수록 차분)")}

    def __init__(self):
        from chatterbox.mtl_tts import ChatterboxMultilingualTTS, SUPPORTED_LANGUAGES
        self.languages = dict(SUPPORTED_LANGUAGES)
        self.model = ChatterboxMultilingualTTS.from_pretrained(torch.device(DEVICE))
        self.sr = self.model.sr

    def synth(self, text, lang, ref, **p):
        wav = self.model.generate(text, language_id=lang, audio_prompt_path=ref, **p)
        return wav.squeeze().cpu().numpy()


REGISTRY = {"chatterbox-mtl": ChatterboxMTL}  # XTTS-v2 removed: CPML bars even indirect commercial use
_loaded = {}


def get(name):
    if name not in _loaded:
        _loaded.clear()  # keep one model in RAM (16 GB machine)
        _loaded[name] = REGISTRY[name]()
    return _loaded[name]
