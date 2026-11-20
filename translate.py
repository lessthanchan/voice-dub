"""Local translation: NLLB-200 distilled 600M (one model, all target languages)."""
import torch
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

NLLB = {"ar": "arb_Arab", "da": "dan_Latn", "de": "deu_Latn", "el": "ell_Grek", "en": "eng_Latn", "es": "spa_Latn",
        "fi": "fin_Latn", "fr": "fra_Latn", "he": "heb_Hebr", "hi": "hin_Deva", "it": "ita_Latn", "ja": "jpn_Jpan",
        "ko": "kor_Hang", "ms": "zsm_Latn", "nl": "nld_Latn", "no": "nob_Latn", "pl": "pol_Latn", "pt": "por_Latn",
        "ru": "rus_Cyrl", "sv": "swe_Latn", "sw": "swh_Latn", "tr": "tur_Latn", "zh": "zho_Hans", "cs": "ces_Latn",
        "hu": "hun_Latn"}
_m = {}


def unload():
    """Free ~2.5 GB so the TTS model has the RAM (16 GB machine)."""
    import gc
    _m.clear(); gc.collect()


def translate(text, src, tgt):
    if src == tgt:
        return text
    if not _m:
        n = "facebook/nllb-200-distilled-600M"
        _m["tok"], _m["model"] = AutoTokenizer.from_pretrained(n), AutoModelForSeq2SeqLM.from_pretrained(n).eval()
    tok, model = _m["tok"], _m["model"]
    tok.src_lang = NLLB[src]
    out = []
    for line in filter(str.strip, text.splitlines()):  # line-by-line keeps NLLB inside its length limit
        x = tok(line, return_tensors="pt", truncation=True, max_length=256)
        with torch.no_grad():
            y = model.generate(**x, forced_bos_token_id=tok.convert_tokens_to_ids(NLLB[tgt]), max_new_tokens=300)
        out.append(tok.batch_decode(y, skip_special_tokens=True)[0])
    return "\n".join(out)
