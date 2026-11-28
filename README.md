# Voice Dub
One voice sample → recordings in many languages, fully local.
```
uv venv --python 3.11 .venv && uv pip install --python .venv/bin/python chatterbox-tts sentencepiece "setuptools<81"
HF_HOME=/Volumes/NXGames/.hf .venv/bin/python app.py   # model cache lives on NXGames, not the internal SSD; http://127.0.0.1:7860
```
Flow: pick TTS model → upload/record 10–30 s sample → source text → ① translate (NLLB-200, editable table) → ② generate (wav per language + zip).
Add a model: class in `engines.py` + `REGISTRY` entry. `xtts-v2` needs `uv pip install coqui-tts` (untested; non-commercial license).
Self-check: `python selftest.py` (macOS `say` voice as sample).

## Colab (free GPU, much faster)
Upload `colab/voice_dub.ipynb` at colab.research.google.com, set runtime to T4 GPU, run all cells, open the printed gradio.live URL. (Not yet run on real Colab.)

## Headless (agents/scripts)
`HF_HOME=/Volumes/NXGames/.hf .venv/bin/python narrate.py --ref voice.wav --lang ko --text "..." --out out.wav` (or `--file in.txt`). Prints the output path. Don't run while the web UI is generating (memory).
