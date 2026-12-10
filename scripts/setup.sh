#!/bin/bash
# Create .venv and install the pinned requirements.
set -e
cd "$(dirname "$0")/.."
python3 -m venv .venv
.venv/bin/pip install --upgrade pip
.venv/bin/pip install -r requirements.txt
command -v ffmpeg >/dev/null || echo "ffmpeg not found: it is needed by 'benchmarks/aloha.py prep' (brew install ffmpeg / apt install ffmpeg)"
echo "On python.org macOS builds, if a download fails with an SSL error, run:"
echo "  export SSL_CERT_FILE=\$(.venv/bin/python -c 'import certifi;print(certifi.where())')"
echo "On headless Linux, render with:  export MUJOCO_GL=egl"
