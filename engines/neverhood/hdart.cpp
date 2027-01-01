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
#include "graphics/blit.h"
#include "graphics/cursorman.h"
#include "image/jpeg.h"
#include "image/png.h"
#include "neverhood/hdart.h"
#include "neverhood/screen.h"

namespace Neverhood {

static const uint32 kMaxCacheSize = 512 * 1024 * 1024;

HdArt::HdArt() : _enabled(false), _cacheSize(0), _useCounter(0) {
	memset(_colors, 0, sizeof(_colors));
}

HdArt::~HdArt() {
	_screen.free();
}

bool HdArt::init(const Common::Path &path) {
	_path = path;
	Common::File indexFile, paletteFile;
	if (!indexFile.open(Common::FSNode(path.appendComponent("index.txt"))) ||
		!paletteFile.open(Common::FSNode(path.appendComponent("palette.bin"))) ||
		paletteFile.size() < 768) {
		warning("HdArt: No HD art found in %s", path.toString().c_str());
		return false;
	}
	_refPalettes.resize(paletteFile.size() / 768);
	for (uint i = 0; i < _refPalettes.size(); i++) {
		paletteFile.read(_refPalettes[i]._colors, 768);
		_refPalettes[i]._isCurrent = false;
	}
	while (!indexFile.eos()) {
		uint32 fileHash;
		uint frameIndex, palette = 0;
		char name[17];
		const Common::String line = indexFile.readLine();
		// The number of the palette is only there if it isn't the first one
		if (sscanf(line.c_str(), "%x %u %16s %u", &fileHash, &frameIndex, name, &palette) >= 3 && palette < _refPalettes.size()) {
			IndexEntry entry;
			entry._name = name;
			entry._palette = palette;
			_index[((uint64)fileHash << 32) | frameIndex] = entry;
		}
	}
#if !defined(USE_PNG) || !defined(USE_JPEG)
	warning("HdArt: This program was built without PNG or JPEG support, so most of the HD art can't be shown");
#endif
	_screen.create(640 * kHdScale, 480 * kHdScale, getFormat());
	_enabled = true;
	return true;
}

// Files end like this if they are complete. The PNG decoder ends the game otherwise
static const uint32 kPngEnd = 0xAE426082;
static const uint32 kJpegEnd = 0xFFD9;

static bool loadPng(Common::SeekableReadStream &stream, Graphics::Surface &surface) {
	stream.seek(-4, SEEK_END);
	if (stream.readUint32BE() != kPngEnd)
		return false;
	stream.seek(0);
	Image::PNGDecoder decoder;
	if (!decoder.loadStream(stream) || decoder.getSurface()->format.isCLUT8())
		return false;
	const Graphics::Surface &picture = *decoder.getSurface();
	surface.create(picture.w, picture.h, HdArt::getFormat());
	return Graphics::crossBlit((byte *)surface.getPixels(), (const byte *)picture.getPixels(), surface.pitch, picture.pitch,
		picture.w, picture.h, surface.format, picture.format);
}

static bool loadJpeg(Common::SeekableReadStream &stream, Graphics::Surface &surface) {
	stream.seek(-2, SEEK_END);
	if (stream.readUint16BE() != kJpegEnd)
		return false;
	stream.seek(0);
	// The same as our format, but without transparency. The decoder writes that one directly
	Image::JPEGDecoder decoder;
	decoder.setOutputPixelFormat(Graphics::PixelFormat(4, 8, 8, 8, 0, 16, 8, 0, 24));
	if (!decoder.loadStream(stream))
		return false;
	const Graphics::Surface &picture = *decoder.getSurface();
	surface.create(picture.w, picture.h, HdArt::getFormat());
	for (int y = 0; y < picture.h; y++) {
		const uint32 *source = (const uint32 *)picture.getBasePtr(0, y);
		uint32 *dest = (uint32 *)surface.getBasePtr(0, y);
		for (int x = 0; x < picture.w; x++)
			dest[x] = source[x] | 0xFF000000;
	}
	return true;
}

// The format before PNG and JPEG: the size, and the pixels compressed with gzip
static bool loadHdz(Common::SeekableReadStream *file, Graphics::Surface &surface) {
	Common::ScopedPtr<Common::SeekableReadStream> stream(Common::wrapCompressedReadStream(file));
	if (!stream || stream->readUint32BE() != MKTAG('N', 'H', 'D', '1'))
		return false;
	const uint16 width = stream->readUint16LE();
	const uint16 height = stream->readUint16LE();
	surface.create(width * kHdScale, height * kHdScale, HdArt::getFormat());
	const uint32 size = surface.pitch * surface.h;
	return stream->read(surface.getPixels(), size) == size;
}

static bool loadPicture(const Common::Path &path, const Common::String &name, Graphics::Surface &surface) {
	const Common::FSNode png(path.appendComponent(name + ".png"));
	const Common::FSNode jpeg(path.appendComponent(name + ".jpg"));
	const Common::FSNode hdz(path.appendComponent(name + ".hdz"));
	const Common::FSNode &node = png.exists() ? png : jpeg.exists() ? jpeg : hdz;
	Common::File *file = new Common::File();
	if (!file->open(node)) {
		delete file;
		return false;
	}
	bool isLoaded;
	if (&node == &hdz) {
		isLoaded = loadHdz(file, surface); // Deletes the file
	} else {
		isLoaded = &node == &png ? loadPng(*file, surface) : loadJpeg(*file, surface);
		delete file;
	}
	if (!isLoaded || surface.w % kHdScale || surface.h % kHdScale) {
		warning("HdArt: Can't read the picture %s", name.c_str());
		return false;
	}
	return true;
}

HdImagePtr HdArt::getImage(uint32 fileHash, uint frameIndex) {
	const uint64 key = ((uint64)fileHash << 32) | frameIndex;
	if (!_index.contains(key))
		return HdImagePtr();
	const Common::String &name = _index[key]._name;
	if (_cache.contains(name)) {
		_cache[name]._lastUsed = ++_useCounter;
		return _cache[name]._image;
	}

	HdImagePtr image(new HdImage());
	if (!loadPicture(_path, name, image->_surface))
		return HdImagePtr();
	image->_width = image->_surface.w / kHdScale;
	image->_height = image->_surface.h / kHdScale;
	image->_palette = _index[key]._palette;
	const uint32 size = image->_surface.pitch * image->_surface.h;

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

void HdArt::bind(const Graphics::Surface *surface, uint32 fileHash, uint frameIndex, bool flipX, bool flipY, bool hideShadow) {
	HdBinding binding;
	binding._image = getImage(fileHash, frameIndex);
	binding._flipX = flipX;
	binding._flipY = flipY;
	binding._hideShadow = hideShadow;
	if (binding._image) {
		_bindings[surface] = binding;
	} else {
		debug(0, "HdArt: No HD art for %08X frame %d", fileHash, frameIndex);
		_bindings.erase(surface);
	}
}

void HdArt::bindVideo(const Graphics::Surface *surface, const HdImagePtr &image, bool isDoubled) {
	// Videos which the game shows at twice their size can already have all the
	// pixels for that
	const bool isFullSize = image && isDoubled && image->_width == surface->w * 2 && image->_height == surface->h * 2;
	if (isFullSize || (image && image->_width == surface->w && image->_height == surface->h)) {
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
	for (int i = 0; i < 256; i++) {
		const byte *color = palette + i * 4;
		_colors[i] = 0xFF000000 | (color[0] << 16) | (color[1] << 8) | color[2];
	}
	for (uint i = 0; i < _refPalettes.size(); i++)
		_refPalettes[i]._isCurrent = false;
}

const HdArt::RefPalette &HdArt::getRefPalette(uint index) {
	// The HD art is made with the colors of the room it's in. Fades, recoloring and other
	// rooms are applied as the difference between those and the current palette.
	RefPalette &ref = _refPalettes[index];
	if (!ref._isCurrent) {
		ref._isCurrent = true;
		ref._hasDelta = false;
		for (int i = 0; i < 256; i++) {
			for (int c = 0; c < 3; c++) {
				ref._delta[i][c] = (int)((_colors[i] >> (16 - c * 8)) & 0xFF) - ref._colors[i * 3 + c];
				if (ref._delta[i][c] != 0)
					ref._hasDelta = true;
			}
		}
	}
	return ref;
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
static uint32 addDelta(uint32 color, const int16 *delta) {
	const int r = CLIP<int>(((color >> 16) & 0xFF) + delta[0], 0, 255);
	const int g = CLIP<int>(((color >> 8) & 0xFF) + delta[1], 0, 255);
	const int b = CLIP<int>((color & 0xFF) + delta[2], 0, 255);
	return (color & 0xFF000000) | (r << 16) | (g << 8) | b;
}

bool HdArt::isShadow(uint32 color, const RefPalette &ref) const {
	// The shadows have exactly this color. The smoothed outline of dark parts of Klaymen comes close to it.
	const byte *shadow = ref._colors + kShadowColor * 3;
	return ABS((int)((color >> 16) & 0xFF) - shadow[0]) + ABS((int)((color >> 8) & 0xFF) - shadow[1]) +
		ABS((int)(color & 0xFF) - shadow[2]) < 3;
}

uint32 HdArt::recolor(uint32 color, const RefPalette &ref, const Graphics::Surface &surface, int x, int y) const {
	// Smooth weights of an original pixel and its neighbors, for each place in it. They add up to 256.
	static const int kWeights[kHdScale][3] = { { 104, 142, 10 }, { 60, 167, 29 }, { 29, 167, 60 }, { 10, 142, 104 } };
	const int r = (color >> 16) & 0xFF, g = (color >> 8) & 0xFF, b = color & 0xFF;
	const int centerX = x / kHdScale, centerY = y / kHdScale;
	if (*(const byte *)surface.getBasePtr(centerX, centerY) == 0 && isShadow(color, ref))
		return addDelta(color, ref._delta[kShadowColor]);
	// The original is dithered, the change of a single pixel would show its dots again.
	// So mix the changes of the pixels around it, mostly of the ones with a similar color.
	int sum = 0, change[3] = { 0, 0, 0 };
	for (int dy = -1; dy <= 1; dy++) {
		if (centerY + dy < 0 || centerY + dy >= surface.h)
			continue;
		const byte *row = (const byte *)surface.getBasePtr(0, centerY + dy);
		for (int dx = -1; dx <= 1; dx++) {
			if (centerX + dx < 0 || centerX + dx >= surface.w || row[centerX + dx] == 0)
				continue;
			const byte index = row[centerX + dx];
			const byte *other = ref._colors + index * 3;
			const int distance = (ABS(r - other[0]) + ABS(g - other[1]) + ABS(b - other[2])) / 16;
			const int weight = kWeights[y % kHdScale][dy + 1] * kWeights[x % kHdScale][dx + 1] / (4 + distance * distance) + 1;
			sum += weight;
			for (int c = 0; c < 3; c++)
				change[c] += weight * ref._delta[index][c];
		}
	}
	if (sum == 0)
		return addDelta(color, ref._delta[findNearestIndex(surface, centerX, centerY)]);
	const int16 delta[3] = { (int16)(change[0] / sum), (int16)(change[1] / sum), (int16)(change[2] / sum) };
	return addDelta(color, delta);
}

HdImagePtr HdArt::createCanvas(const Graphics::Surface &surface, uint palette) const {
	// What was drawn there without HD art stays as it is
	const byte *colors = _refPalettes[palette]._colors;
	HdImagePtr canvas(new HdImage());
	canvas->_width = surface.w;
	canvas->_height = surface.h;
	canvas->_palette = palette;
	canvas->_surface.create(surface.w * kHdScale, surface.h * kHdScale, getFormat());
	for (int y = 0; y < canvas->_surface.h; y++) {
		const byte *indices = (const byte *)surface.getBasePtr(0, y / kHdScale);
		uint32 *dest = (uint32 *)canvas->_surface.getBasePtr(0, y);
		for (int x = 0; x < canvas->_surface.w; x++) {
			const byte index = indices[x / kHdScale];
			const byte *color = colors + index * 3;
			dest[x] = index ? 0xFF000000 | (color[0] << 16) | (color[1] << 8) | color[2] : 0;
		}
	}
	return canvas;
}

void HdArt::copyRect(const Graphics::Surface &dest, const Graphics::Surface &source, int destX, int destY, const Common::Rect &sourceRect) {
	// The game writes text by copying letters into the page. Do the same with the HD art of both.
	// Has to be called before the original pixels are copied.
	HdBinding page = getBinding(&dest), letters = getBinding(&source);
	const bool isPlain = !page._flipX && !page._flipY && !page._hideShadow && !letters._flipX && !letters._flipY && !letters._hideShadow;
	if ((!page._image && !letters._image) || !isPlain || (page._image && page._image->_isVideo) || (letters._image && letters._image->_isVideo)) {
		unbind(&dest);
		return;
	}

	if (!page._image) {
		page._image = createCanvas(dest, letters._image->_palette);
	} else if (!page._image->_isCanvas) {
		// Other surfaces may show the same art. Surfaces can be larger than what was drawn into them.
		const HdImagePtr art = page._image;
		page._image = createCanvas(dest, art->_palette);
		const int width = MIN(art->_surface.w, page._image->_surface.w), height = MIN(art->_surface.h, page._image->_surface.h);
		page._image->_surface.copyRectToSurface(art->_surface.getPixels(), art->_surface.pitch, 0, 0, width, height);
	}
	HdImage &canvas = *page._image;
	canvas._isCanvas = true;
	_bindings[&dest] = page;
	if (!letters._image)
		letters._image = createCanvas(source, canvas._palette);

	// Both may have been made with different colors
	RefPalette change;
	const RefPalette &from = _refPalettes[letters._image->_palette], &to = _refPalettes[canvas._palette];
	change._hasDelta = false;
	memcpy(change._colors, from._colors, sizeof(change._colors));
	for (int i = 0; i < 256; i++)
		for (int c = 0; c < 3; c++) {
			change._delta[i][c] = to._colors[i * 3 + c] - from._colors[i * 3 + c];
			if (i != 0 && change._delta[i][c] != 0)
				change._hasDelta = true;
		}

	const Graphics::Surface &art = letters._image->_surface;
	const int offsetX = (destX - sourceRect.left) * kHdScale, offsetY = (destY - sourceRect.top) * kHdScale;
	const int x0 = MAX(sourceRect.left * kHdScale, -offsetX), y0 = MAX(sourceRect.top * kHdScale, -offsetY);
	const int x1 = MIN<int>(MIN<int>(sourceRect.right * kHdScale, art.w), canvas._surface.w - offsetX);
	const int y1 = MIN<int>(MIN<int>(sourceRect.bottom * kHdScale, art.h), canvas._surface.h - offsetY);
	for (int y = y0; y < y1; y++) {
		const uint32 *from32 = (const uint32 *)art.getBasePtr(0, y);
		uint32 *to32 = (uint32 *)canvas._surface.getBasePtr(0, y + offsetY) + offsetX;
		for (int x = x0; x < x1; x++) {
			uint32 color = from32[x];
			const uint32 alpha = color >> 24;
			if (alpha == 0)
				continue;
			if (change._hasDelta)
				color = recolor(color, change, source, x, y);
			const uint32 under = to32[x];
			const uint32 rest = (under >> 24) * (255 - alpha) / 255, sum = alpha + rest;
			uint32 mixed = sum << 24;
			for (int shift = 0; shift < 24; shift += 8)
				mixed |= ((((color >> shift) & 0xFF) * alpha + ((under >> shift) & 0xFF) * rest) / sum) << shift;
			to32[x] = mixed;
		}
	}
}

bool HdArt::isUnchanged(const RefPalette &ref, const Graphics::Surface &surface, int x, int y) {
	// Whether an original pixel and the ones around it still have the colors the art was made with
	for (int nearY = MAX(y - 1, 0); nearY <= MIN(y + 1, surface.h - 1); nearY++) {
		const byte *row = (const byte *)surface.getBasePtr(0, nearY);
		for (int nearX = MAX(x - 1, 0); nearX <= MIN(x + 1, surface.w - 1); nearX++) {
			const int16 *delta = ref._delta[row[nearX]];
			if (delta[0] || delta[1] || delta[2])
				return false;
		}
	}
	return true;
}

bool HdArt::blitShadow(const RenderItem &item, const Common::Rect &rect) {
	// The surface is the shape of the shadow, the shadow surface has the whole room in the shade
	const HdImage *shape = item._hd._image.get(), *room = item._shadowHd._image.get();
	if (!shape || !room || shape->_isVideo || room->_isVideo || item._shadowHd._flipX || item._shadowHd._flipY)
		return false;
	const Common::Rect area(rect.left * kHdScale, rect.top * kHdScale, rect.right * kHdScale, rect.bottom * kHdScale);
	if (area.right > room->_surface.w || area.bottom > room->_surface.h)
		return false;

	const RefPalette &ref = getRefPalette(room->_palette);
	const int offsetX = (item._srcX - item._destX) * kHdScale, offsetY = (item._srcY - item._destY) * kHdScale;
	for (int y = area.top; y < area.bottom; y++) {
		const int shapeY = item._hd._flipY ? shape->_surface.h - 1 - y - offsetY : y + offsetY;
		if (shapeY < 0 || shapeY >= shape->_surface.h)
			continue;
		const uint32 *alphas = (const uint32 *)shape->_surface.getBasePtr(0, shapeY);
		const uint32 *source = (const uint32 *)room->_surface.getBasePtr(0, y);
		uint32 *dest = (uint32 *)_screen.getBasePtr(0, y);
		bool isExact = true;
		for (int x = area.left; x < area.right; x++) {
			if (ref._hasDelta && x % kHdScale == 0) // The area begins at an original pixel
				isExact = isUnchanged(ref, *item._shadowSurface, x / kHdScale, y / kHdScale);
			const int shapeX = item._hd._flipX ? shape->_surface.w - 1 - x - offsetX : x + offsetX;
			if (shapeX < 0 || shapeX >= shape->_surface.w)
				continue;
			const uint32 alpha = alphas[shapeX] >> 24;
			if (alpha == 0)
				continue;
			const uint32 color = isExact ? source[x] : recolor(source[x], ref, *item._shadowSurface, x, y);
			uint32 mixed = 0xFF000000;
			for (int shift = 0; shift < 24; shift += 8)
				mixed |= ((((color >> shift) & 0xFF) * alpha + ((dest[x] >> shift) & 0xFF) * (255 - alpha)) / 255) << shift;
			dest[x] = mixed;
		}
	}
	return true;
}

void HdArt::blit(const RenderItem &item, const Common::Rect &clipRect) {
	const int x0 = MAX<int>(clipRect.left, item._destX);
	const int y0 = MAX<int>(clipRect.top, item._destY);
	const int x1 = MIN<int>(clipRect.right, item._destX + item._width);
	const int y1 = MIN<int>(clipRect.bottom, item._destY + item._height);
	if (x1 <= x0 || y1 <= y0)
		return;

	if (item._shadowSurface && blitShadow(item, Common::Rect(x0, y0, x1, y1)))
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

	const RefPalette &ref = getRefPalette(image->_palette);
	const bool hasDelta = ref._hasDelta && !image->_isVideo;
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
		for (; surfaceX < surfaceEndX; surfaceX++, dest++) {
			uint32 color = source[item._hd._flipX ? hdWidth - 1 - surfaceX : surfaceX];
			const uint32 alpha = color >> 24;
			if (alpha == 0)
				continue;
			if (item._hd._hideShadow && indices[surfaceX / kHdScale] == 0 && isShadow(color, ref))
				continue;
			if (hasDelta)
				color = item._transparent ? recolor(color, ref, *item._surface, surfaceX, surfaceY) :
					addDelta(color, ref._delta[indices[surfaceX / kHdScale]]);
			int r = (color >> 16) & 0xFF, g = (color >> 8) & 0xFF, b = color & 0xFF;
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
		const RefPalette &ref = getRefPalette(image->_palette);
		for (int y = 0; ref._hasDelta && y < rect.height(); y++) {
			uint32 *row = (uint32 *)surface.getBasePtr(0, y);
			for (int x = 0; x < rect.width(); x++)
				if (row[x] >> 24)
					row[x] = recolor(row[x], ref, cursor, x, y);
		}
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

// Doubles the size of a picture
static void enlarge(const Graphics::Surface &source, Graphics::Surface &screen, int destX, int destY) {
	const int width = source.w, height = source.h;
	Common::Array<uint32> mixed(width);
	for (int y = 0; y < height * 2; y++) {
		const int nearY = y / 2, farY = CLIP(nearY + ((y & 1) ? 1 : -1), 0, height - 1);
		const uint32 *near = (const uint32 *)source.getBasePtr(0, nearY);
		const uint32 *far = (const uint32 *)source.getBasePtr(0, farY);
		for (int x = 0; x < width; x++)
			mixed[x] = mixQuarter(near[x], far[x]);
		uint32 *dest = (uint32 *)screen.getBasePtr(destX, destY + y);
		dest[0] = mixed[0];
		for (int x = 0; x < width - 1; x++) {
			dest[x * 2 + 1] = mixQuarter(mixed[x], mixed[x + 1]);
			dest[x * 2 + 2] = mixQuarter(mixed[x + 1], mixed[x]);
		}
		dest[width * 2 - 1] = mixed[width - 1];
	}
}

void HdArt::drawDoubleVideo(const Graphics::Surface &surface, int destX, int destY, const Graphics::Surface &backScreen) {
	const HdImagePtr image = getBinding(&surface)._image;
	if (!image || destX < 0 || destY < 0 || destX + surface.w * 2 > backScreen.w || destY + surface.h * 2 > backScreen.h)
		return;
	if (image->_width == surface.w * 2)
		_screen.copyRectToSurface(image->_surface, destX * kHdScale, destY * kHdScale, Common::Rect(image->_surface.w, image->_surface.h));
	else
		enlarge(image->_surface, _screen, destX * kHdScale, destY * kHdScale);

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
