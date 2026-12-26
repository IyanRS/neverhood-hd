/* ScummVM - Graphic Adventure Engine
 *
 * This program is free software: you can redistribute it and/or modify
 * it under the terms of the GNU General Public License as published by
 * the Free Software Foundation, either version 3 of the License, or
 * (at your option) any later version.
 */

// Minimal GDI window for the null backend, for prototyping without SDL.
// NH_HIDDEN=1 hides it, see scripted-graphics.h for the scripts.

#ifndef BACKENDS_GRAPHICS_NULL_WIN32_H
#define BACKENDS_GRAPHICS_NULL_WIN32_H

#include <windowsx.h>
#include "backends/graphics/null/scripted-graphics.h"

class Win32GraphicsManager : public ScriptedGraphicsManager {
	HWND _wnd;
	bool _fullscreen, _hidden;
	WINDOWPLACEMENT _placement;
public:
	Win32GraphicsManager() : _wnd(nullptr), _fullscreen(false) {
		_hidden = getenv("NH_HIDDEN") != nullptr;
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
	}

	void updateScreen() override {
		if (!_dirty || !_screen.getPixels())
			return;
		_dirty = false;
		compose();
		if (!_hidden)
			paint();
	}

	void pump() override {
		MSG m;
		while (PeekMessage(&m, nullptr, 0, 0, PM_REMOVE)) {
			TranslateMessage(&m);
			DispatchMessage(&m);
		}
		ScriptedGraphicsManager::pump();
	}

private:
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
