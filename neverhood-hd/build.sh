#!/bin/bash
# Builds ScummVM with only the Neverhood engine and the small Windows backend.
# Run from Git Bash with a MinGW-w64 GCC in the PATH.
set -e
cd "$(dirname "$0")/.."

if [ ! -f config.mk ]; then
	./configure --backend=null --host=x86_64-w64-mingw32 \
		--disable-all-engines --enable-engine=neverhood --disable-detection-full \
		--enable-release-mode --enable-optimizations --disable-debug \
		--disable-taskbar --disable-system-dialogs \
		--disable-mt32emu --disable-nuked-opl --disable-lua --disable-fluidsynth \
		--disable-eventrecorder --disable-tts --disable-updates --disable-cloud \
		--disable-libcurl --disable-sdlnet --disable-hq-scalers --disable-edge-scalers \
		--disable-aspect --disable-bink --disable-tinygl
fi

# The Windows icon resource isn't needed here, link an empty object instead
mkdir -p dists
[ -f dists/scummvm.o ] || echo 'int no_resources;' | gcc -x c -c - -o dists/scummvm.o

mingw32-make -j"$(nproc)" SHELL="$(cygpath -m /usr/bin/bash)" \
	AR="ar cr" RANLIB=ranlib STRIP=strip -o dists/scummvm.o
echo "Built scummvm.exe"
