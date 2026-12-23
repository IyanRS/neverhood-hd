/* ScummVM - Graphic Adventure Engine
 *
 * This program is free software: you can redistribute it and/or modify
 * it under the terms of the GNU General Public License as published by
 * the Free Software Foundation, either version 3 of the License, or
 * (at your option) any later version.
 */

// Minimal GDI window for the null backend, for prototyping without SDL.
// NH_SCRIPT=<file> replays "<ms> move|click|key|shot|quit <args>" lines, NH_HIDDEN=1 hides the window.

#ifndef BACKENDS_GRAPHICS_NULL_WIN32_H
#define BACKENDS_GRAPHICS_NULL_WIN32_H

#include <stdio.h>
#include <stdlib.h>
#include <windowsx.h>
#include "backends/graphics/null/null-graphics.h"
#include "common/queue.h"
#include "common/array.h"
#include "graphics/surface.h"

class Win32GraphicsManager : public NullGraphicsManager {
	HWND _wnd;
	Graphics::Surface _screen, _overlay, _present;
	uint32 _pal[256], _cursorPal[256];
	Common::Array<uint32> _cursor;
	int _curW, _curH, _hotX, _hotY, _mx, _my;
	bool _cursorOn, _dirty, _overlayOn, _fullscreen, _hidden;
	WINDOWPLACEMENT _placement;
	struct Step { uint32 time; char cmd[16]; char arg[256]; };
	Common::Array<Step> _steps;
	uint _step;
	DWORD _start;
public:
	Common::Queue<Common::Event> _events;

	Win32GraphicsManager() : _wnd(nullptr), _curW(0), _curH(0), _hotX(0), _hotY(0), _mx(0), _my(0), _cursorOn(false),
		_dirty(true), _overlayOn(false), _fullscreen(false), _step(0) {
		memset(_pal, 0, sizeof(_pal));
		memset(_cursorPal, 0, sizeof(_cursorPal));
		_hidden = getenv("NH_HIDDEN") != nullptr;
		_start = GetTickCount();
		SetProcessDPIAware();
		WNDCLASSA wc = {};
		wc.lpfnWndProc = proc;
		wc.hInstance = GetModuleHandle(nullptr);
		wc.hCursor = nullptr;
		wc.lpszClassName = "NeverhoodHD";
		wc.hbrBackground = (HBRUSH)GetStockObject(BLACK_BRUSH);
		RegisterClassA(&wc);
		RECT r = { 0, 0, 1280, 960 };
		AdjustWindowRect(&r, WS_OVERLAPPEDWINDOW, FALSE);
		_wnd = CreateWindowA("NeverhoodHD", "The Neverhood - HD prototype (F8: HD on/off, Alt+Enter: fullscreen)", WS_OVERLAPPEDWINDOW,
			CW_USEDEFAULT, CW_USEDEFAULT, r.right - r.left, r.bottom - r.top, nullptr, nullptr, wc.hInstance, nullptr);
		SetWindowLongPtr(_wnd, GWLP_USERDATA, (LONG_PTR)this);
		if (!_hidden)
			ShowWindow(_wnd, SW_SHOW);
		if (const char *name = getenv("NH_SCRIPT")) {
			if (FILE *f = fopen(name, "r")) {
				char line[400];
				while (fgets(line, sizeof(line), f)) {
					Step s;
					s.arg[0] = 0;
					if (sscanf(line, "%u %15s %255[^\r\n]", &s.time, s.cmd, s.arg) >= 2)
						_steps.push_back(s);
				}
				fclose(f);
			}
		}
	}

	Common::List<Graphics::PixelFormat> getSupportedFormats() const override {
		Common::List<Graphics::PixelFormat> list;
		list.push_back(Graphics::PixelFormat(4, 8, 8, 8, 8, 16, 8, 0, 24));
		list.push_back(Graphics::PixelFormat::createFormatCLUT8());
		return list;
	}
	bool hasFeature(OSystem::Feature f) const override { return f == OSystem::kFeatureCursorAlpha; }
	void initSize(uint width, uint height, const Graphics::PixelFormat *format) override {
		NullGraphicsManager::initSize(width, height, format);
		_screen.free();
		_screen.create(width, height, getScreenFormat());
		_dirty = true;
	}
	void setPalette(const byte *c, uint start, uint num) override { fill(_pal, c, start, num); _dirty = true; }
	void grabPalette(byte *c, uint start, uint num) const override {
		for (uint i = start; i < start + num; i++) {
			*c++ = _pal[i] >> 16; *c++ = _pal[i] >> 8; *c++ = _pal[i];
		}
	}
	void setCursorPalette(const byte *c, uint start, uint num) override { fill(_cursorPal, c, start, num); }
	void copyRectToScreen(const void *buf, int pitch, int x, int y, int w, int h) override {
		_screen.copyRectToSurface(buf, pitch, x, y, w, h);
		_dirty = true;
	}
	Graphics::Surface *lockScreen() override { return &_screen; }
	void unlockScreen() override { _dirty = true; }
	void fillScreen(uint32 col) override { _screen.fillRect(Common::Rect(_screen.w, _screen.h), col); _dirty = true; }
	void showOverlay(bool inGUI) override { _overlayOn = true; ensureOverlay(); _dirty = true; }
	void hideOverlay() override { _overlayOn = false; _dirty = true; }
	bool isOverlayVisible() const override { return _overlayOn; }
	int16 getOverlayWidth() const override { return 1280; }
	int16 getOverlayHeight() const override { return 960; }
	void clearOverlay() override { ensureOverlay(); _overlay.fillRect(Common::Rect(1280, 960), 0); _dirty = true; }
	void grabOverlay(Graphics::Surface &s) const override { if (_overlay.getPixels()) s.copyRectToSurface(_overlay, 0, 0, Common::Rect(1280, 960)); }
	void copyRectToOverlay(const void *buf, int pitch, int x, int y, int w, int h) override { ensureOverlay(); _overlay.copyRectToSurface(buf, pitch, x, y, w, h); _dirty = true; }
	bool showMouse(bool v) override { bool old = _cursorOn; _cursorOn = v; _dirty = true; return old; }
	void setMouseCursor(const void *buf, uint w, uint h, int hx, int hy, uint32 key, const Graphics::PixelFormat *format, const byte *mask, frac_t, frac_t) override {
		_cursor.resize(w * h);
		const bool rgb = format && format->bytesPerPixel == 4;
		for (uint i = 0; i < w * h; i++) {
			if (rgb) {
				byte a, r, g, b;
				format->colorToARGB(((const uint32 *)buf)[i], a, r, g, b);
				_cursor[i] = (a << 24) | (r << 16) | (g << 8) | b;
			} else {
				byte p = ((const byte *)buf)[i];
				_cursor[i] = p == key ? 0 : _pal[p];
			}
		}
		_curW = w; _curH = h; _hotX = hx; _hotY = hy;
		_dirty = true;
	}
	void updateScreen() override {
		if (!_dirty || !_screen.getPixels())
			return;
		_dirty = false;
		compose();
		if (!_hidden)
			paint();
	}

	void pump() {
		MSG m;
		while (PeekMessage(&m, nullptr, 0, 0, PM_REMOVE)) {
			TranslateMessage(&m);
			DispatchMessage(&m);
		}
		while (_step < _steps.size() && GetTickCount() - _start >= _steps[_step].time)
			run(_steps[_step++]);
	}

private:
	void ensureOverlay() { if (!_overlay.getPixels()) _overlay.create(1280, 960, getOverlayFormat()); }
	static void fill(uint32 *dst, const byte *c, uint start, uint num) {
		for (uint i = start; i < start + num; i++, c += 3)
			dst[i] = 0xFF000000 | (c[0] << 16) | (c[1] << 8) | c[2];
	}
	void compose() {
		const Graphics::Surface &src = _overlayOn ? _overlay : _screen;
		if (_present.w != src.w || _present.h != src.h) {
			_present.free();
			_present.create(src.w, src.h, Graphics::PixelFormat(4, 8, 8, 8, 8, 16, 8, 0, 24));
		}
		for (int y = 0; y < src.h; y++) {
			uint32 *d = (uint32 *)_present.getBasePtr(0, y);
			if (src.format.bytesPerPixel == 4) {
				memcpy(d, src.getBasePtr(0, y), src.w * 4);
			} else if (src.format.bytesPerPixel == 1) {
				const byte *s = (const byte *)src.getBasePtr(0, y);
				for (int x = 0; x < src.w; x++) d[x] = _pal[s[x]];
			} else {
				const uint16 *s = (const uint16 *)src.getBasePtr(0, y);
				for (int x = 0; x < src.w; x++) {
					byte r, g, b;
					src.format.colorToRGB(s[x], r, g, b);
					d[x] = (r << 16) | (g << 8) | b;
				}
			}
		}
		if (!_cursorOn)
			return;
		for (int y = 0; y < _curH; y++)
			for (int x = 0; x < _curW; x++) {
				const uint32 c = _cursor[y * _curW + x], a = c >> 24;
				const int px = _mx - _hotX + x, py = _my - _hotY + y;
				if (!a || px < 0 || py < 0 || px >= _present.w || py >= _present.h) continue;
				uint32 &d = *(uint32 *)_present.getBasePtr(px, py), o = 0;
				for (int s = 0; s < 24; s += 8)
					o |= ((((c >> s) & 255) * a + ((d >> s) & 255) * (255 - a)) / 255) << s;
				d = o;
			}
	}
	RECT dest() {
		RECT c;
		GetClientRect(_wnd, &c);
		int w = c.right, h = c.bottom;
		if (w * 3 > h * 4) w = h * 4 / 3; else h = w * 3 / 4;
		RECT r = { (c.right - w) / 2, (c.bottom - h) / 2, w, h };
		return r;
	}
	void paint() {
		if (!_present.getPixels()) return;
		HDC dc = GetDC(_wnd);
		BITMAPINFO bi = {};
		bi.bmiHeader.biSize = sizeof(bi.bmiHeader);
		bi.bmiHeader.biWidth = _present.w;
		bi.bmiHeader.biHeight = -_present.h;
		bi.bmiHeader.biPlanes = 1;
		bi.bmiHeader.biBitCount = 32;
		RECT r = dest();
		// Clear the bands around the picture, they keep their old contents otherwise
		RECT c;
		GetClientRect(_wnd, &c);
		PatBlt(dc, 0, 0, r.left, c.bottom, BLACKNESS);
		PatBlt(dc, r.left + r.right, 0, c.right - r.left - r.right, c.bottom, BLACKNESS);
		PatBlt(dc, 0, 0, c.right, r.top, BLACKNESS);
		PatBlt(dc, 0, r.top + r.bottom, c.right, c.bottom - r.top - r.bottom, BLACKNESS);
		SetStretchBltMode(dc, HALFTONE);
		SetBrushOrgEx(dc, 0, 0, nullptr);
		StretchDIBits(dc, r.left, r.top, r.right, r.bottom, 0, 0, _present.w, _present.h, _present.getPixels(), &bi, DIB_RGB_COLORS, SRCCOPY);
		ReleaseDC(_wnd, dc);
	}
	void mouse(Common::EventType type, int x, int y) {
		Common::Event e;
		e.type = type;
		_mx = e.mouse.x = CLIP<int>(x, 0, _present.w - 1);
		_my = e.mouse.y = CLIP<int>(y, 0, _present.h - 1);
		_events.push(e);
		_dirty = true;
	}
	void key(Common::EventType type, int code, int ascii) {
		Common::Event e;
		e.type = type;
		e.kbd.keycode = (Common::KeyCode)code;
		e.kbd.ascii = ascii;
		_events.push(e);
	}
	void run(const Step &s) {
		int a = 0, b = 0;
		sscanf(s.arg, "%d %d", &a, &b);
		const int f = _screen.w / 640;
		if (!strcmp(s.cmd, "move")) mouse(Common::EVENT_MOUSEMOVE, a * f, b * f);
		else if (!strcmp(s.cmd, "click")) {
			mouse(Common::EVENT_MOUSEMOVE, a * f, b * f);
			mouse(Common::EVENT_LBUTTONDOWN, a * f, b * f);
			mouse(Common::EVENT_LBUTTONUP, a * f, b * f);
		} else if (!strcmp(s.cmd, "key")) { key(Common::EVENT_KEYDOWN, a, a); key(Common::EVENT_KEYUP, a, a); }
		else if (!strcmp(s.cmd, "shot")) shot(s.arg);
		else if (!strcmp(s.cmd, "quit")) { Common::Event e; e.type = Common::EVENT_QUIT; _events.push(e); }
	}
	void shot(const char *name) {
		compose();
		FILE *f = fopen(name, "wb");
		if (!f) return;
		const uint32 size = _present.w * _present.h * 4;
		BITMAPFILEHEADER h = { 0x4D42, (DWORD)(54 + size), 0, 0, 54 };
		BITMAPINFOHEADER i = { 40, _present.w, -_present.h, 1, 32, 0, size, 0, 0, 0, 0 };
		fwrite(&h, 1, 14, f);
		fwrite(&i, 1, 40, f);
		fwrite(_present.getPixels(), 1, size, f);
		fclose(f);
	}
	void toggleFullscreen() {
		_fullscreen = !_fullscreen;
		if (_fullscreen) {
			_placement.length = sizeof(_placement);
			GetWindowPlacement(_wnd, &_placement);
			MONITORINFO mi = { sizeof(mi) };
			GetMonitorInfo(MonitorFromWindow(_wnd, MONITOR_DEFAULTTONEAREST), &mi);
			SetWindowLongPtr(_wnd, GWL_STYLE, WS_POPUP | WS_VISIBLE);
			SetWindowPos(_wnd, HWND_TOP, mi.rcMonitor.left, mi.rcMonitor.top, mi.rcMonitor.right - mi.rcMonitor.left, mi.rcMonitor.bottom - mi.rcMonitor.top, SWP_FRAMECHANGED);
		} else {
			SetWindowLongPtr(_wnd, GWL_STYLE, WS_OVERLAPPEDWINDOW | WS_VISIBLE);
			SetWindowPlacement(_wnd, &_placement);
			SetWindowPos(_wnd, nullptr, 0, 0, 0, 0, SWP_NOMOVE | SWP_NOSIZE | SWP_NOZORDER | SWP_FRAMECHANGED);
		}
	}
	LRESULT handle(UINT m, WPARAM w, LPARAM l) {
		switch (m) {
		case WM_CLOSE: { Common::Event e; e.type = Common::EVENT_QUIT; _events.push(e); return 0; }
		case WM_PAINT: { PAINTSTRUCT ps; BeginPaint(_wnd, &ps); EndPaint(_wnd, &ps); paint(); return 0; }
		case WM_SETCURSOR:
			if (LOWORD(l) == HTCLIENT) { SetCursor(_overlayOn ? LoadCursor(nullptr, IDC_ARROW) : nullptr); return TRUE; }
			break;
		case WM_MOUSEMOVE: case WM_LBUTTONDOWN: case WM_LBUTTONUP: case WM_RBUTTONDOWN: case WM_RBUTTONUP: {
			RECT r = dest();
			if (r.right <= 0 || r.bottom <= 0 || !_present.w) return 0;
			mouse(m == WM_MOUSEMOVE ? Common::EVENT_MOUSEMOVE : m == WM_LBUTTONDOWN ? Common::EVENT_LBUTTONDOWN : m == WM_LBUTTONUP ? Common::EVENT_LBUTTONUP :
				m == WM_RBUTTONDOWN ? Common::EVENT_RBUTTONDOWN : Common::EVENT_RBUTTONUP,
				(GET_X_LPARAM(l) - r.left) * _present.w / r.right, (GET_Y_LPARAM(l) - r.top) * _present.h / r.bottom);
			return 0;
		}
		case WM_SYSKEYDOWN:
			if (w == VK_RETURN) { toggleFullscreen(); return 0; }
			break;
		case WM_SYSCHAR: return 0;
		case WM_KEYDOWN: case WM_KEYUP: {
			int code = 0, ascii = 0;
			if (w >= 'A' && w <= 'Z') code = ascii = w + 32;
			else if ((w >= '0' && w <= '9') || w == VK_SPACE) code = ascii = w;
			else if (w == VK_ESCAPE || w == VK_RETURN || w == VK_BACK || w == VK_TAB) code = ascii = w;
			else if (w >= VK_F1 && w <= VK_F12) code = Common::KEYCODE_F1 + (w - VK_F1);
			if (code) key(m == WM_KEYDOWN ? Common::EVENT_KEYDOWN : Common::EVENT_KEYUP, code, ascii);
			return 0;
		}
		}
		return DefWindowProcA(_wnd, m, w, l);
	}
	static LRESULT CALLBACK proc(HWND h, UINT m, WPARAM w, LPARAM l) {
		Win32GraphicsManager *g = (Win32GraphicsManager *)GetWindowLongPtr(h, GWLP_USERDATA);
		return g ? g->handle(m, w, l) : DefWindowProcA(h, m, w, l);
	}
};

#endif
