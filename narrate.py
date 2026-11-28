"""Headless narration for agents/scripts: text -> wav in a cloned voice.
Usage: HF_HOME=/Volumes/NXGames/.hf .venv/bin/python narrate.py --ref voice.wav --lang ko --out out.wav (--text "..." | --file in.txt)
"""
import argparse, sys
import numpy as np, soundfile as sf
import engines
from app import chunks

ap = argparse.ArgumentParser()
ap.add_argument("--ref", required=True, help="voice sample wav/mp3, 10-30 s")
ap.add_argument("--lang", default="ko")
ap.add_argument("--out", required=True)
ap.add_argument("--text"); ap.add_argument("--file")
ap.add_argument("--model", default="chatterbox-mtl", choices=list(engines.REGISTRY))
a = ap.parse_args()
text = a.text if a.text is not None else open(a.file, encoding="utf-8").read() if a.file else sys.exit("--text or --file required")
eng = engines.get(a.model)
if a.lang not in eng.languages:
    sys.exit(f"{a.lang}: unsupported by {a.model}; supported: {', '.join(eng.languages)}")
gap = np.zeros(int(eng.sr * 0.25), dtype=np.float32)
parts = chunks(text)
if not parts:
    sys.exit("empty text")
wavs = []
for i, c in enumerate(parts, 1):
    print(f"[{i}/{len(parts)}] {c[:40]}", file=sys.stderr)
    wavs += [eng.synth(c, a.lang, a.ref), gap]
sf.write(a.out, np.concatenate(wavs[:-1]), eng.sr)
print(a.out)
