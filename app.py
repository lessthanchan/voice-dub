import re, zipfile, tempfile, os
import numpy as np, soundfile as sf, gradio as gr
import engines, translate, procs

REMOTE = bool(os.environ.get("VOICEDUB_REMOTE"))  # Colab etc.: no local-process panel


def synth_safe(eng, text, lang, ref, **p):
    """One retry after freeing GPU cache on out-of-memory; otherwise a readable error."""
    import gc, torch
    for attempt in (1, 2):
        try:
            return eng.synth(text, lang, ref, **p)
        except RuntimeError as e:
            oom = "out of memory" in str(e).lower() or "MPS" in str(e)
            if oom and attempt == 1:
                gc.collect(); torch.mps.empty_cache() if torch.backends.mps.is_available() else None
                continue
            raise gr.Error(f"합성 실패({'메모리 부족: 다른 프로그램을 닫고 다시 시도' if oom else 'RuntimeError'}): {e}"[:400])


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
    translate.unload()
    return rows


def do_synth(rows, ref, model, params_json, progress=gr.Progress()):
    if not ref:
        raise gr.Error("목소리 샘플(10~30초)을 올리거나 녹음하세요.")
    rows = [(str(l).strip(), str(t)) for l, t in rows.values.tolist() if str(l).strip() and str(t).strip() not in ("", "nan")]
    if not rows:
        raise gr.Error("언어별 텍스트 표가 비어 있습니다. ① 번역을 먼저 누르거나 표에 직접 입력하세요.")
    eng = engines.get(model)
    p = dict(zip(eng.params, params_json))
    gr.Info("모델이 무겁습니다: 짧은 문장도 수십 초, 긴 글은 분 단위입니다. 창을 닫지 말고 진행 표시를 보세요.")
    d = tempfile.mkdtemp(prefix="voicedub_")
    paths = []
    for lang, text in progress.tqdm(rows):
        if lang not in eng.languages:
            gr.Warning(f"{lang}: 이 모델은 미지원 → 건너뜀"); continue
        wavs = [synth_safe(eng, c, lang, ref, **p) for c in chunks(str(text))]
        if not wavs:
            continue
        gap = np.zeros(int(eng.sr * 0.25), dtype=np.float32)
        out = np.concatenate([x for w in wavs for x in (w, gap)][:-1])
        f = os.path.join(d, f"{lang}.wav"); sf.write(f, out, eng.sr); paths.append(f)
    if not paths:
        raise gr.Error("생성된 파일이 없습니다. 선택한 언어를 이 모델이 지원하지 않습니다.")
    z = os.path.join(d, "dub.zip")
    with zipfile.ZipFile(z, "w") as zf:
        [zf.write(f, os.path.basename(f)) for f in paths]
    return paths, z


def sliders(model):
    return [gr.update(minimum=lo, maximum=hi, value=v, label=lab) for lo, hi, v, lab in engines.REGISTRY[model].params.values()]


def need_consent(ok):
    if not ok:
        raise gr.Error("목소리 사용 동의에 체크해야 생성할 수 있습니다.")


def synth(rows, ref, model, a, b, ok, progress=gr.Progress()):
    need_consent(ok)
    return do_synth(rows, ref, model, [a, b], progress)


def narrate(text, lang, ref, model, a, b, ok, progress=gr.Progress()):
    need_consent(ok)
    if not ref:
        raise gr.Error("목소리 샘플(10~30초)을 올리거나 녹음하세요.")
    if not text.strip():
        raise gr.Error("읽을 텍스트를 입력하세요.")
    eng = engines.get(model)
    if lang not in eng.languages:
        raise gr.Error(f"{lang}: 이 모델은 지원하지 않는 언어입니다.")
    p = dict(zip(eng.params, [a, b]))
    gap = np.zeros(int(eng.sr * 0.25), dtype=np.float32)
    wavs = []
    for c in progress.tqdm(chunks(text)):
        wavs += [synth_safe(eng, c, lang, ref, **p), gap]
    f = os.path.join(tempfile.mkdtemp(prefix="voicedub_"), "narration.wav")
    sf.write(f, np.concatenate(wavs[:-1]), eng.sr)
    return f


def refresh():
    rows = procs.listing()
    return gr.update(choices=[(f"{n} — {mb:,} MB ({k}개 프로세스)", n) for n, mb, k, _ in rows], value=[])


def quit_sel(names):
    if not names:
        raise gr.Error("종료할 프로그램을 선택하세요.")
    msg = procs.quit_programs(set(names))
    import time; time.sleep(2)
    return msg, refresh()


CONSENT = "이 목소리는 제 목소리이거나, 목소리 주인에게서 이 용도로 쓰는 데 동의를 받았습니다. 다른 사람을 속이거나 성적·명예훼손적 음성을 만드는 데 쓰지 않겠습니다. (이용 조건: https://github.com/lessthanchan/voice-dub/blob/main/TERMS.md)"
AI_NOTE = "이 음성은 AI가 생성했습니다. 들리지 않는 워터마크(Perth)가 들어 있습니다. 공개할 때는 AI 생성 음성임을 밝혀 주세요."
CSS = ".gradio-container {max-width: 920px !important; margin: 0 auto !important;}"
# duckcy.pages.dev palette: duck yellow on navy/parchment, system fonts
FONT = ["-apple-system", "BlinkMacSystemFont", "Apple SD Gothic Neo", "Pretendard", "Malgun Gothic", "Noto Sans KR", "system-ui", "sans-serif"]
THEME = gr.themes.Base(primary_hue=gr.themes.colors.amber, neutral_hue=gr.themes.colors.slate, radius_size=gr.themes.sizes.radius_lg, font=FONT).set(
    body_background_fill="#FFFFFF", body_background_fill_dark="#0B1426",
    body_text_color="#14213D", body_text_color_dark="#FFFFFF",
    body_text_color_subdued="#5B6478", body_text_color_subdued_dark="#A3ABBD",
    background_fill_primary="#FFFFFF", background_fill_primary_dark="#1A2947",
    background_fill_secondary="#F7F6F2", background_fill_secondary_dark="#14213D",
    block_background_fill="#FFFFFF", block_background_fill_dark="#1A2947",
    border_color_primary="rgba(20,33,61,.10)", border_color_primary_dark="rgba(255,255,255,.10)",
    button_primary_background_fill="#FFC93C", button_primary_background_fill_hover="#FFD25C",
    button_primary_background_fill_dark="#FFC93C", button_primary_background_fill_hover_dark="#FFD25C",
    button_primary_text_color="#14213D", button_primary_text_color_dark="#14213D",
    color_accent="#FFC93C", color_accent_soft="#FFF4D6", color_accent_soft_dark="#14213D",
    slider_color="#FFC93C", slider_color_dark="#FFC93C",
)

with gr.Blocks(title="Voice Dub") as ui:
    gr.Markdown("# 내 목소리로 나레이션 · 다국어 녹음 (로컬, 무료)\nVoice Dub은 생성형 AI로 음성을 만듭니다.")
    if not REMOTE:
        with gr.Accordion("메모리를 많이 쓰는 프로그램 (닫으면 생성이 빨라집니다)", open=True):
            gr.Markdown("선택한 프로그램에 **정상 종료(SIGTERM)** 요청을 보냅니다. 저장 안 한 작업은 사라질 수 있으니 먼저 저장하세요. "
                        "표시 용량은 실제 점유보다 작게 보일 수 있습니다(압축·스왑 제외). Finder·터미널·Claude 등은 보호됩니다.")
            plist = gr.CheckboxGroup(label="종료할 프로그램 선택")
            with gr.Row():
                rbtn, kbtn = gr.Button("새로고침"), gr.Button("선택한 프로그램 종료", variant="stop")
            pmsg = gr.Textbox(label="결과", interactive=False)
            rbtn.click(refresh, None, plist); kbtn.click(quit_sel, plist, [pmsg, plist]); ui.load(refresh, None, plist)
    with gr.Row():
        model = gr.Dropdown([(c.label, k) for k, c in engines.REGISTRY.items()], value="chatterbox-mtl", label="TTS 모델")
        ref = gr.Audio(sources=["upload", "microphone"], type="filepath", label="내 목소리 샘플 (조용한 곳, 10~30초)")
    with gr.Row():
        a, b = gr.Slider(), gr.Slider()
    ok = gr.Checkbox(label=CONSENT, value=False)
    model.change(sliders, model, [a, b]); ui.load(sliders, model, [a, b])
    alllangs = dict(sorted(__import__("chatterbox.mtl_tts", fromlist=["x"]).SUPPORTED_LANGUAGES.items()))
    choices = [(f"{n} ({k})", k) for k, n in alllangs.items()]

    with gr.Tab("나레이션"):
        ntext = gr.Textbox(lines=8, label="읽을 텍스트 (긴 글은 문장 단위로 자동 분할)")
        nlang = gr.Dropdown(choices, value="ko", label="텍스트 언어")
        nbtn = gr.Button("음성 생성", variant="primary")
        nout = gr.Audio(label="결과", type="filepath")
        gr.Markdown(AI_NOTE)
        nbtn.click(narrate, [ntext, nlang, ref, model, a, b, ok], nout)

    with gr.Tab("다국어 더빙"):
        src = gr.Dropdown(list(translate.NLLB), value="ko", label="원문 언어")
        text = gr.Textbox(lines=5, label="원문")
        langs = gr.CheckboxGroup(choices, value=["en", "ja", "es"], label="만들 언어 (모델이 미지원이면 건너뜀)")
        tbtn = gr.Button("① 번역 (결과 편집 가능)")
        table = gr.Dataframe(headers=["lang", "text"], datatype=["str", "str"], interactive=True, wrap=True,
                             label="언어별 텍스트 — 직접 수정/입력 가능. 비어 있으면 ②가 오류를 냅니다")
        sbtn = gr.Button("② 녹음 생성", variant="primary")
        outs, zf = gr.File(file_count="multiple", label="언어별 wav"), gr.File(label="zip")
        gr.Markdown(AI_NOTE)
        tbtn.click(do_translate, [text, src, langs], table)
        sbtn.click(synth, [table, ref, model, a, b, ok], [outs, zf])

if __name__ == "__main__":
    ui.launch(server_name="0.0.0.0" if REMOTE else "127.0.0.1", share=REMOTE, show_error=True, css=CSS, theme=THEME)
