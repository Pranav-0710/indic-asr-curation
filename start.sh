#!/usr/bin/env sh
# One-step start on macOS and Linux:  sh start.sh
# Installs uv and ffmpeg if they are missing, then walks you through keys, audio and results.
set -e
cd "$(dirname "$0")"

if ! command -v uv >/dev/null 2>&1; then
    echo "Installing uv (installs Python and the project's packages)..."
    curl -LsSf https://astral.sh/uv/install.sh | sh
    PATH="$HOME/.local/bin:$PATH"
    export PATH
fi
if ! command -v ffmpeg >/dev/null 2>&1; then
    echo "Installing ffmpeg (reads every audio format)..."
    if command -v brew >/dev/null 2>&1; then
        brew install ffmpeg
    elif command -v apt-get >/dev/null 2>&1; then
        sudo apt-get install -y ffmpeg
    else
        echo "Please install ffmpeg with your package manager, then run sh start.sh again."
        exit 1
    fi
fi

echo "Installing the project's packages (first time: a few minutes)..."
uv sync
uv run python -m curate start
