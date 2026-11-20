#!/bin/bash
# Double-click to start Voice Dub; opens the browser when ready.
cd "$(dirname "$0")"
lsof -ti :7860 | xargs -r kill 2>/dev/null
(sleep 25; open http://127.0.0.1:7860) &
HF_HOME=/Volumes/NXGames/.hf .venv/bin/python app.py 2>&1 | tee -a voicedub.log
