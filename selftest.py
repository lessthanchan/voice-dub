import subprocess, numpy as np, soundfile as sf, sys
import app, engines, translate
assert app.chunks("가. 나다! 라마?") == ["가. 나다! 라마?"]
assert len(app.chunks("a. " * 200)) > 1
ref = "/tmp/ref.wav"
subprocess.run(["say", "-v", "Yuna", "-o", "/tmp/ref.aiff", "안녕하세요, 저는 테스트 목소리입니다. 반갑습니다. 오늘 날씨가 좋네요."], check=True)
subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", "/tmp/ref.aiff", "-ar", "24000", ref], check=True)
t = translate.translate("안녕하세요. 만나서 반갑습니다.", "ko", "en"); print("TR:", t); assert t
e = engines.get("chatterbox-mtl"); w = e.synth(t, "en", ref); print("WAV", len(w) / e.sr, "s"); assert len(w) > e.sr
