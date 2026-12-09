#!/bin/zsh
# Double-click to run the hand pixelator.
cd "$(dirname "$0")" || exit 1
clear
.venv/bin/python app.py
