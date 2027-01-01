#!/bin/bash
# Builds the launcher. Usage: build.sh [output file]   It needs a C++17 compiler and SDL3.
set -e
cd "$(dirname "$(readlink -f "$0")")"
out="${1:-neverhood-hd-launcher}"
"${CXX:-g++}" -std=c++17 -O2 -ffast-math -Wall -Wextra -o "$out" main.cpp game.cpp upscaler.cpp clay.cpp letters.cpp \
	$(pkg-config --cflags --libs sdl3) -pthread
echo "Built $out"
