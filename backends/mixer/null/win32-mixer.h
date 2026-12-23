/* ScummVM - Graphic Adventure Engine
 *
 * This program is free software: you can redistribute it and/or modify
 * it under the terms of the GNU General Public License as published by
 * the Free Software Foundation, either version 3 of the License, or
 * (at your option) any later version.
 */

// waveOut mixer and real mutexes for the null backend on Windows

#ifndef BACKENDS_MIXER_WIN32_H
#define BACKENDS_MIXER_WIN32_H

#include <mmsystem.h>
#include "backends/mixer/mixer.h"
#include "common/mutex.h"

class Win32MutexInternal final : public Common::MutexInternal {
	CRITICAL_SECTION _section;
public:
	Win32MutexInternal() { InitializeCriticalSection(&_section); }
	~Win32MutexInternal() override { DeleteCriticalSection(&_section); }
	bool lock() override { EnterCriticalSection(&_section); return true; }
	bool unlock() override { LeaveCriticalSection(&_section); return true; }
};

class Win32MixerManager : public MixerManager {
	enum { kRate = 44100, kFrames = 1024, kBuffers = 4 };
	HWAVEOUT _out;
	HANDLE _event, _thread;
	volatile bool _quit;
	bool _silent;
	WAVEHDR _headers[kBuffers];
	int16 _data[kBuffers][kFrames * 2];

	static DWORD WINAPI run(void *arg) { ((Win32MixerManager *)arg)->loop(); return 0; }
	void loop() {
		int next = 0;
		while (!_quit) {
			WAVEHDR &h = _headers[next];
			if (_out && (h.dwFlags & WHDR_INQUEUE)) {
				WaitForSingleObject(_event, 100);
				continue;
			}
			if (_audioSuspended)
				memset(_data[next], 0, sizeof(_data[next]));
			else
				_mixer->mixCallback((byte *)_data[next], sizeof(_data[next]));
			if (_silent)
				memset(_data[next], 0, sizeof(_data[next]));
			if (_out)
				waveOutWrite(_out, &h, sizeof(h));
			else
				Sleep(kFrames * 1000 / kRate);
			next = (next + 1) % kBuffers;
		}
	}
public:
	Win32MixerManager() : _out(nullptr), _event(nullptr), _thread(nullptr), _quit(false), _silent(getenv("NH_HIDDEN") != nullptr) {
		memset(_headers, 0, sizeof(_headers));
	}
	~Win32MixerManager() override {
		_quit = true;
		SetEvent(_event);
		WaitForSingleObject(_thread, INFINITE);
		CloseHandle(_thread);
		if (_out) {
			waveOutReset(_out);
			for (int i = 0; i < kBuffers; i++)
				waveOutUnprepareHeader(_out, &_headers[i], sizeof(WAVEHDR));
			waveOutClose(_out);
		}
		CloseHandle(_event);
	}
	void init() override {
		_mixer = new Audio::MixerImpl(kRate, true, kFrames);
		_event = CreateEvent(nullptr, FALSE, FALSE, nullptr);
		WAVEFORMATEX f = { WAVE_FORMAT_PCM, 2, kRate, kRate * 4, 4, 16, 0 };
		if (waveOutOpen(&_out, WAVE_MAPPER, &f, (DWORD_PTR)_event, 0, CALLBACK_EVENT) != MMSYSERR_NOERROR)
			_out = nullptr;
		for (int i = 0; i < kBuffers; i++) {
			_headers[i].lpData = (LPSTR)_data[i];
			_headers[i].dwBufferLength = sizeof(_data[i]);
			if (_out)
				waveOutPrepareHeader(_out, &_headers[i], sizeof(WAVEHDR));
		}
		_mixer->setReady(true);
		_thread = CreateThread(nullptr, 0, run, this, 0, nullptr);
	}
	void suspendAudio() override { _audioSuspended = true; }
	int resumeAudio() override { _audioSuspended = false; return 0; }
};

#endif
