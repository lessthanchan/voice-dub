import re, zipfile, tempfile, os
import numpy as np, soundfile as sf, gradio as gr
import engines, translate


def chunks(text, n=200):
    """Split into sentence groups <= n chars; TTS models degrade on long inputs."""
    parts, cur = [], ""
    for s in re.split(r"(?<=[.!?。！？])\s*|\n+", text):
        if not s.strip():
            continue
        if cur and len(cur) + len(s) > n:
            parts.append(cur); cur = ""
        cur += (" " if cur else "") + s.strip()
    return parts + ([cur] if cur else [])


def do_translate(text, src, langs, progress=gr.Progress()):
    rows = []
    for l in progress.tqdm(langs):
        rows.append([l, translate.translate(text, src, l)])
    return rows


def do_synth(rows, ref, model, params_json, progress=gr.Progress()):
    if not ref:
        raise gr.Error("목소리 샘플(10~30초)을 올리거나 녹음하세요.")
    eng = engines.get(model)
    p = dict(zip(eng.params, params_json))
    d = tempfile.mkdtemp(prefix="voicedub_")
    paths = []
    for lang, text in progress.tqdm(rows.values.tolist()):
        if lang not in eng.languages:
            gr.Warning(f"{lang}: 이 모델은 미지원 → 건너뜀"); continue
        wavs = [eng.synth(c, lang, ref, **p) for c in chunks(str(text))]
        if not wavs:
            continue
        gap = np.zeros(int(eng.sr * 0.25), dtype=np.float32)
        out = np.concatenate([x for w in wavs for x in (w, gap)][:-1])
        f = os.path.join(d, f"{lang}.wav"); sf.write(f, out, eng.sr); paths.append(f)
    z = os.path.join(d, "dub.zip")
    with zipfile.ZipFile(z, "w") as zf:
        [zf.write(f, os.path.basename(f)) for f in paths]
    return paths, z


def sliders(model):
    return [gr.update(minimum=lo, maximum=hi, value=v, label=lab) for lo, hi, v, lab in engines.REGISTRY[model].params.values()]


def synth(rows, ref, model, a, b, progress=gr.Progress()):
    return do_synth(rows, ref, model, [a, b], progress)


with gr.Blocks(title="Voice Dub") as ui:
    gr.Markdown("# 내 목소리 하나로 여러 언어 녹음 (로컬, 무료)")
    with gr.Row():
        model = gr.Dropdown([(c.label, k) for k, c in engines.REGISTRY.items()], value="chatterbox-mtl", label="TTS 모델")
        ref = gr.Audio(sources=["upload", "microphone"], type="filepath", label="내 목소리 샘플 (조용한 곳, 10~30초)")
    src = gr.Dropdown(list(translate.NLLB), value="ko", label="원문 언어")
    text = gr.Textbox(lines=5, label="원문")
    names = {**engines.XTTS.languages, **{"no": "Norwegian"}}
    alllangs = {k: v for k, v in sorted({**names, **dict(__import__("chatterbox.mtl_tts", fromlist=["x"]).SUPPORTED_LANGUAGES)}.items())}
    langs = gr.CheckboxGroup([(f"{n} ({k})", k) for k, n in alllangs.items()], value=["en", "ja", "es"], label="만들 언어 (모델이 미지원이면 건너뜀)")
    tbtn = gr.Button("① 번역 (결과 편집 가능)")
    table = gr.Dataframe(headers=["lang", "text"], datatype=["str", "str"], interactive=True, wrap=True,
                         label="언어별 텍스트 — 직접 수정/입력 가능")
    with gr.Row():
        a, b = gr.Slider(), gr.Slider()
    model.change(sliders, model, [a, b]); ui.load(sliders, model, [a, b])
    sbtn = gr.Button("② 녹음 생성", variant="primary")
    outs, zf = gr.File(file_count="multiple", label="언어별 wav"), gr.File(label="zip")
    tbtn.click(do_translate, [text, src, langs], table)
    sbtn.click(synth, [table, ref, model, a, b], [outs, zf])

if __name__ == "__main__":
    ui.launch(server_name="127.0.0.1")
