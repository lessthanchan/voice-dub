# Voice Dub
One voice sample → recordings in many languages, fully local.

**Use only your own voice, or a voice whose owner consented.** Voice Dub makes speech with generative AI; every output carries an inaudible Perth AI watermark. Say it is AI-generated when you publish it. Terms of use: [TERMS.md](TERMS.md).

| Part | License |
|---|---|
| This code | MIT ([LICENSE](LICENSE)) |
| Chatterbox Multilingual (TTS) | MIT, Resemble AI |
| NLLB-200 (translation) | CC BY-NC 4.0 — non-commercial only; for commercial use, type the translation yourself |
```
uv venv --python 3.11 .venv && uv pip install --python .venv/bin/python chatterbox-tts sentencepiece "setuptools<81"
HF_HOME=/Volumes/NXGames/.hf .venv/bin/python app.py   # model cache lives on NXGames, not the internal SSD; http://127.0.0.1:7860
```
Flow: pick TTS model → upload/record 10–30 s sample → source text → ① translate (NLLB-200, editable table) → ② generate (wav per language + zip).
Add a model: class in `engines.py` + `REGISTRY` entry.
Self-check: `python selftest.py` (macOS `say` voice as sample).

## Colab (free GPU, much faster)
[Open in Colab](https://colab.research.google.com/github/lessthanchan/voice-dub/blob/main/colab/voice_dub.ipynb) → Runtime → Run all (T4 GPU preset) → open the printed gradio.live URL. The notebook clones this repo, so it always runs the latest code.

## Headless (agents/scripts)
`HF_HOME=/Volumes/NXGames/.hf .venv/bin/python narrate.py --ref voice.wav --lang ko --text "..." --out out.wav` (or `--file in.txt`). Prints the output path. Don't run while the web UI is generating (memory).
