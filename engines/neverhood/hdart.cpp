/* ScummVM - Graphic Adventure Engine
 *
 * This program is free software: you can redistribute it and/or modify
 * it under the terms of the GNU General Public License as published by
 * the Free Software Foundation, either version 3 of the License, or
 * (at your option) any later version.
 */

#include "common/compression/deflate.h"
#include "common/debug.h"
#include "common/file.h"
#include "common/fs.h"
#include "common/textconsole.h"
#include "graphics/cursorman.h"
#include "neverhood/hdart.h"
#include "neverhood/screen.h"

namespace Neverhood {

static const uint32 kMaxCacheSize = 512 * 1024 * 1024;

HdArt::HdArt() : _enabled(false), _cacheSize(0), _useCounter(0), _hasDelta(false) {
	memset(_refPalette, 0, sizeof(_refPalette));
	memset(_colors, 0, sizeof(_colors));
	memset(_delta, 0, sizeof(_delta));
}

HdArt::~HdArt() {
	_screen.free();
}

bool HdArt::init(const Common::Path &path) {
	_path = path;
	Common::File indexFile, paletteFile;
	if (!indexFile.open(Common::FSNode(path.appendComponent("index.txt"))) ||
		!paletteFile.open(Common::FSNode(path.appendComponent("palette.bin"))) ||
		paletteFile.read(_refPalette, 768) != 768) {
		warning("HdArt: No HD art found in %s", path.toString().c_str());
		return false;
	}
	while (!indexFile.eos()) {
		uint32 fileHash;
		uint frameIndex;
		char name[17];
		const Common::String line = indexFile.readLine();
		if (sscanf(line.c_str(), "%x %u %16s", &fileHash, &frameIndex, name) == 3)
			_index[((uint64)fileHash << 32) | frameIndex] = name;
	}
	_screen.create(640 * kHdScale, 480 * kHdScale, getFormat());
	_enabled = true;
	return true;
}

HdImagePtr HdArt::getImage(uint32 fileHash, uint frameIndex) {
	const uint64 key = ((uint64)fileHash << 32) | frameIndex;
	if (!_index.contains(key))
		return HdImagePtr();
	const Common::String &name = _index[key];
	if (_cache.contains(name)) {
		_cache[name]._lastUsed = ++_useCounter;
		return _cache[name]._image;
	}

	Common::File *file = new Common::File();
	if (!file->open(Common::FSNode(_path.appendComponent(name + ".hdz")))) {
		delete file;
		return HdImagePtr();
	}
	Common::ScopedPtr<Common::SeekableReadStream> stream(Common::wrapCompressedReadStream(file));
	if (!stream || stream->readUint32BE() != MKTAG('N', 'H', 'D', '1'))
		return HdImagePtr();

	HdImagePtr image(new HdImage());
	image->_width = stream->readUint16LE();
	image->_height = stream->readUint16LE();
	image->_surface.create(image->_width * kHdScale, image->_height * kHdScale, getFormat());
	const uint32 size = image->_surface.pitch * image->_surface.h;
	if (stream->read(image->_surface.getPixels(), size) != size) {
		warning("HdArt: %s is truncated", name.c_str());
		return HdImagePtr();
	}

	CacheEntry entry;
	entry._image = image;
	entry._lastUsed = ++_useCounter;
	_cache[name] = entry;
	_cacheSize += size;
	trimCache();
	return image;
}

void HdArt::trimCache() {
	while (_cacheSize > kMaxCacheSize && _cache.size() > 1) {
		CacheMap::iterator oldest = _cache.begin();
		for (CacheMap::iterator it = _cache.begin(); it != _cache.end(); ++it)
			if (it->_value._lastUsed < oldest->_value._lastUsed)
				oldest = it;
		_cacheSize -= oldest->_value._image->_surface.pitch * oldest->_value._image->_surface.h;
		_cache.erase(oldest);
	}
}

void HdArt::bind(const Graphics::Surface *surface, uint32 fileHash, uint frameIndex, bool flipX, bool flipY) {
	HdBinding binding;
	binding._image = getImage(fileHash, frameIndex);
	binding._flipX = flipX;
	binding._flipY = flipY;
	if (binding._image) {
		_bindings[surface] = binding;
	} else {
		debug(0, "HdArt: No HD art for %08X frame %d", fileHash, frameIndex);
		_bindings.erase(surface);
	}
}

void HdArt::bindVideo(const Graphics::Surface *surface, const HdImagePtr &image) {
	if (image && image->_width == surface->w && image->_height == surface->h) {
		HdBinding binding;
		binding._image = image;
		_bindings[surface] = binding;
	} else {
		_bindings.erase(surface);
	}
}

Common::Path HdArt::getVideoPath(uint32 fileHash) const {
	return _path.appendComponent("videos").appendComponent(Common::String::format("%08X.avi", fileHash));
}

void HdArt::unbind(const Graphics::Surface *surface) {
	_bindings.erase(surface);
}

HdBinding HdArt::getBinding(const Graphics::Surface *surface) const {
	BindingMap::const_iterator it = _bindings.find(surface);
	return it != _bindings.end() ? it->_value : HdBinding();
}

void HdArt::setPalette(const byte *palette) {
	// The HD art is baked with a reference palette. Fades and recoloring are
	// applied as the difference between that and the current palette.
	_hasDelta = false;
	for (int i = 0; i < 256; i++) {
		const byte *color = palette + i * 4;
		_colors[i] = 0xFF000000 | (color[0] << 16) | (color[1] << 8) | color[2];
		for (int c = 0; c < 3; c++) {
			_delta[i][c] = color[c] - _refPalette[i * 3 + c];
			if (_delta[i][c] != 0)
				_hasDelta = true;
		}
	}
}

static const int kShadowColor = 64; // Klaymen's shadow, every room has its own

byte HdArt::findNearestIndex(const Graphics::Surface &surface, int x, int y) const {
	// Smoothed edges and soft shadows reach a few pixels into the transparent area
	const int kMaxDistance = 6;
	byte nearest = 0;
	int nearestDistance = kMaxDistance * kMaxDistance + 1;
	for (int dy = -kMaxDistance; dy <= kMaxDistance; dy++) {
		if (y + dy < 0 || y + dy >= surface.h)
			continue;
		const byte *row = (const byte *)surface.getBasePtr(0, y + dy);
		for (int dx = -kMaxDistance; dx <= kMaxDistance; dx++) {
			const int distance = dx * dx + dy * dy;
			if (distance < nearestDistance && x + dx >= 0 && x + dx < surface.w && row[x + dx] != 0) {
				nearest = row[x + dx];
				nearestDistance = distance;
			}
		}
	}
	return nearest;
}

void HdArt::blit(const RenderItem &item, const Common::Rect &clipRect) {
	const int x0 = MAX<int>(clipRect.left, item._destX);
	const int y0 = MAX<int>(clipRect.top, item._destY);
	const int x1 = MIN<int>(clipRect.right, item._destX + item._width);
	const int y1 = MIN<int>(clipRect.bottom, item._destY + item._height);
	if (x1 <= x0 || y1 <= y0)
		return;

	const HdImage *image = item._shadowSurface ? nullptr : item._hd._image.get();

	if (!image) {
		for (int y = y0; y < y1; y++) {
			const byte *source = (const byte *)item._surface->getBasePtr(item._srcX + x0 - item._destX, item._srcY + y - item._destY);
			const byte *color = item._shadowSurface ? (const byte *)item._shadowSurface->getBasePtr(x0, y) : source;
			const byte alphaColor = item._shadowSurface ? 0 : item._alphaColor;
			for (int row = 0; row < kHdScale; row++) {
				uint32 *dest = (uint32 *)_screen.getBasePtr(x0 * kHdScale, y * kHdScale + row);
				for (int x = 0; x < x1 - x0; x++, dest += kHdScale)
					if (!item._transparent || source[x] != alphaColor)
						for (int i = 0; i < kHdScale; i++)
							dest[i] = _colors[color[x]];
			}
		}
		return;
	}

	const bool hasDelta = _hasDelta && !image->_isVideo;
	const int hdWidth = image->_surface.w, hdHeight = image->_surface.h;
	for (int y = y0 * kHdScale; y < y1 * kHdScale; y++) {
		const int surfaceY = (item._srcY - item._destY) * kHdScale + y;
		const int sourceY = item._hd._flipY ? hdHeight - 1 - surfaceY : surfaceY;
		if (sourceY < 0 || sourceY >= hdHeight)
			continue;
		const uint32 *source = (const uint32 *)image->_surface.getBasePtr(0, sourceY);
		const byte *indices = (const byte *)item._surface->getBasePtr(0, surfaceY / kHdScale);
		uint32 *dest = (uint32 *)_screen.getBasePtr(x0 * kHdScale, y);
		int surfaceX = (item._srcX - item._destX + x0) * kHdScale;
		const int surfaceEndX = MIN(surfaceX + (x1 - x0) * kHdScale, hdWidth);
		if (!item._transparent && !item._hd._flipX && !hasDelta) {
			memcpy(dest, source + surfaceX, (surfaceEndX - surfaceX) * 4);
			continue;
		}
		int lastX = -1;
		byte index = 0;
		for (; surfaceX < surfaceEndX; surfaceX++, dest++) {
			const uint32 color = source[item._hd._flipX ? hdWidth - 1 - surfaceX : surfaceX];
			const uint32 alpha = color >> 24;
			if (alpha == 0)
				continue;
			int r = (color >> 16) & 0xFF, g = (color >> 8) & 0xFF, b = color & 0xFF;
			if (hasDelta) {
				if (surfaceX / kHdScale != lastX) {
					lastX = surfaceX / kHdScale;
					index = indices[lastX];
					if (index == 0 && item._transparent)
						index = findNearestIndex(*item._surface, lastX, surfaceY / kHdScale);
				}
				// The transparent color is different in every room and never visible
				if (index != 0 || !item._transparent) {
					const byte *shadow = _refPalette + kShadowColor * 3;
					const bool isShadow = item._transparent && indices[lastX] == 0 &&
						ABS(r - shadow[0]) + ABS(g - shadow[1]) + ABS(b - shadow[2]) < 12;
					const int16 *delta = _delta[isShadow ? kShadowColor : index];
					r = CLIP<int>(r + delta[0], 0, 255);
					g = CLIP<int>(g + delta[1], 0, 255);
					b = CLIP<int>(b + delta[2], 0, 255);
				}
			}
			if (alpha != 255) {
				const uint32 under = *dest;
				r = (r * alpha + ((under >> 16) & 0xFF) * (255 - alpha)) / 255;
				g = (g * alpha + ((under >> 8) & 0xFF) * (255 - alpha)) / 255;
				b = (b * alpha + (under & 0xFF) * (255 - alpha)) / 255;
			}
			*dest = 0xFF000000 | (r << 16) | (g << 8) | b;
		}
	}
}

void HdArt::updateCursor(const Graphics::Surface &cursor, uint32 fileHash, int sheetX, int sheetY, int hotspotX, int hotspotY) {
	Graphics::Surface surface;
	const HdImagePtr image = _enabled ? getImage(fileHash, 0) : HdImagePtr();
	const Common::Rect rect(32 * kHdScale, 32 * kHdScale);
	surface.create(rect.width(), rect.height(), getFormat());
	if (image && (sheetX + 32) <= image->_width && (sheetY + 32) <= image->_height) {
		surface.copyRectToSurface(image->_surface.getBasePtr(sheetX * kHdScale, sheetY * kHdScale), image->_surface.pitch, 0, 0, rect.width(), rect.height());
	} else {
		for (int y = 0; y < rect.height(); y++)
			for (int x = 0; x < rect.width(); x++) {
				const byte index = *(const byte *)cursor.getBasePtr(x / kHdScale, y / kHdScale);
				*(uint32 *)surface.getBasePtr(x, y) = index ? _colors[index] : 0;
			}
	}
	CursorMan.replaceCursor(surface, hotspotX * kHdScale, hotspotY * kHdScale, 0);
	surface.free();
}

void HdArt::expand(const Graphics::Surface &backScreen) {
	for (int y = 0; y < backScreen.h; y++) {
		const byte *source = (const byte *)backScreen.getBasePtr(0, y);
		uint32 *first = (uint32 *)_screen.getBasePtr(0, y * kHdScale), *dest = first;
		for (int x = 0; x < backScreen.w; x++)
			for (int i = 0; i < kHdScale; i++)
				*dest++ = _colors[source[x]];
		for (int row = 1; row < kHdScale; row++)
			memcpy(_screen.getBasePtr(0, y * kHdScale + row), first, _screen.pitch);
	}
}

// The average of all four channels at once. Rounding down and then up keeps the brightness.
static inline uint32 averageDown(uint32 a, uint32 b) {
	return (a & b) + (((a ^ b) & 0xFEFEFEFE) >> 1);
}

static inline uint32 averageUp(uint32 a, uint32 b) {
	return (a | b) - (((a ^ b) & 0xFEFEFEFE) >> 1);
}

static inline uint32 mixQuarter(uint32 near, uint32 far) {
	return averageUp(near, averageDown(near, far));
}

void HdArt::drawDoubleVideo(const Graphics::Surface &surface, int destX, int destY, const Graphics::Surface &backScreen) {
	const HdImagePtr image = getBinding(&surface)._image;
	if (!image || destX < 0 || destY < 0 || destX + surface.w * 2 > backScreen.w || destY + surface.h * 2 > backScreen.h)
		return;
	const int width = image->_surface.w, height = image->_surface.h;
	Common::Array<uint32> mixed(width);
	for (int y = 0; y < height * 2; y++) {
		const int nearY = y / 2, farY = CLIP(nearY + ((y & 1) ? 1 : -1), 0, height - 1);
		const uint32 *near = (const uint32 *)image->_surface.getBasePtr(0, nearY);
		const uint32 *far = (const uint32 *)image->_surface.getBasePtr(0, farY);
		for (int x = 0; x < width; x++)
			mixed[x] = mixQuarter(near[x], far[x]);
		uint32 *dest = (uint32 *)_screen.getBasePtr(destX * kHdScale, destY * kHdScale + y);
		dest[0] = mixed[0];
		for (int x = 0; x < width - 1; x++) {
			dest[x * 2 + 1] = mixQuarter(mixed[x], mixed[x + 1]);
			dest[x * 2 + 2] = mixQuarter(mixed[x + 1], mixed[x]);
		}
		dest[width * 2 - 1] = mixed[width - 1];
	}

	// Subtitles are only in the back screen, where it differs from the video
	for (int y = 0; y < surface.h * 2; y++) {
		const byte *original = (const byte *)surface.getBasePtr(0, y / 2);
		const byte *shown = (const byte *)backScreen.getBasePtr(destX, destY + y);
		for (int x = 0; x < surface.w * 2; x++)
			if (shown[x] != original[x / 2])
				_screen.fillRect(Common::Rect((destX + x) * kHdScale, (destY + y) * kHdScale,
					(destX + x + 1) * kHdScale, (destY + y + 1) * kHdScale), _colors[shown[x]]);
	}
}

} // End of namespace Neverhood
