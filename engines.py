"""TTS engine registry. Add a model = add one class + one REGISTRY entry."""
import torch, numpy as np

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


class XTTS:
    label = "Coqui XTTS-v2 (17 languages, voice clone, non-commercial license)"
    params = {"temperature": (0.1, 1.0, 0.65, "다양성"), "speed": (0.5, 2.0, 1.0, "속도")}
    languages = {k: v for k, v in {
        "en": "English", "es": "Spanish", "fr": "French", "de": "German", "it": "Italian", "pt": "Portuguese",
        "pl": "Polish", "tr": "Turkish", "ru": "Russian", "nl": "Dutch", "cs": "Czech", "ar": "Arabic",
        "zh": "Chinese", "ja": "Japanese", "hu": "Hungarian", "ko": "Korean", "hi": "Hindi"}.items()}

    def __init__(self):
        from TTS.api import TTS  # pip install coqui-tts (optional)
        self.model = TTS("tts_models/multilingual/multi-dataset/xtts_v2").to("cpu")  # MPS unsupported by XTTS
        self.sr = 24000

    def synth(self, text, lang, ref, **p):
        lang = "zh-cn" if lang == "zh" else lang
        return np.asarray(self.model.tts(text=text, speaker_wav=ref, language=lang, **p), dtype=np.float32)


REGISTRY = {"chatterbox-mtl": ChatterboxMTL, "xtts-v2": XTTS}
_loaded = {}


def get(name):
    if name not in _loaded:
        _loaded.clear()  # keep one model in RAM (16 GB machine)
        _loaded[name] = REGISTRY[name]()
    return _loaded[name]
