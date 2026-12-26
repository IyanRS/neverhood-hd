/* ScummVM - Graphic Adventure Engine
 *
 * This program is free software: you can redistribute it and/or modify
 * it under the terms of the GNU General Public License as published by
 * the Free Software Foundation, either version 3 of the License, or
 * (at your option) any later version.
 */

#ifndef NEVERHOOD_HDART_H
#define NEVERHOOD_HDART_H

#include "common/hashmap.h"
#include "common/path.h"
#include "common/ptr.h"
#include "common/rect.h"
#include "common/str.h"
#include "graphics/surface.h"

namespace Neverhood {

struct RenderItem;

struct HdKeyHash {
	uint operator()(uint64 key) const { return (uint)(key >> 32) ^ ((uint)key * 2654435761U); }
};

struct HdPointerHash {
	uint operator()(const void *p) const { return (uint)((size_t)p >> 4); }
};

enum { kHdScale = 4 };

struct HdImage {
	int _width, _height; // Size of the original image
	Graphics::Surface _surface;
	bool _isVideo; // Has its own colors, independent of the palette
	HdImage() : _width(0), _height(0), _isVideo(false) {}
	~HdImage() { _surface.free(); }
};

typedef Common::SharedPtr<HdImage> HdImagePtr;

struct HdBinding {
	HdImagePtr _image;
	bool _flipX, _flipY;
	HdBinding() : _flipX(false), _flipY(false) {}
};

// Optional true color layer, drawn alongside the original 8-bit back screen
class HdArt {
public:
	HdArt();
	~HdArt();
	static const Graphics::PixelFormat getFormat() { return Graphics::PixelFormat(4, 8, 8, 8, 8, 16, 8, 0, 24); }
	bool init(const Common::Path &path);
	bool isEnabled() const { return _enabled; }
	void toggle() { _enabled = !_enabled; }
	HdImagePtr getImage(uint32 fileHash, uint frameIndex);
	void bind(const Graphics::Surface *surface, uint32 fileHash, uint frameIndex, bool flipX, bool flipY);
	void bindVideo(const Graphics::Surface *surface, const HdImagePtr &image);
	void unbind(const Graphics::Surface *surface);
	HdBinding getBinding(const Graphics::Surface *surface) const;
	void setPalette(const byte *palette);
	void blit(const RenderItem &renderItem, const Common::Rect &clipRect);
	void expand(const Graphics::Surface &backScreen);
	void drawDoubleVideo(const Graphics::Surface &surface, int destX, int destY, const Graphics::Surface &backScreen);
	Common::Path getVideoPath(uint32 fileHash) const;
	void updateCursor(const Graphics::Surface &cursor, uint32 fileHash, int sheetX, int sheetY, int hotspotX, int hotspotY);
	const Graphics::Surface &getScreen() const { return _screen; }
protected:
	struct CacheEntry {
		HdImagePtr _image;
		uint32 _lastUsed;
	};
	typedef Common::HashMap<const void *, HdBinding, HdPointerHash> BindingMap;
	typedef Common::HashMap<Common::String, CacheEntry> CacheMap;
	bool _enabled;
	Common::Path _path;
	Graphics::Surface _screen;
	Common::HashMap<uint64, Common::String, HdKeyHash> _index;
	BindingMap _bindings;
	CacheMap _cache;
	uint32 _cacheSize, _useCounter;
	byte _refPalette[768];
	uint32 _colors[256];
	int16 _delta[256][3];
	bool _hasDelta;
	void trimCache();
	byte findNearestIndex(const Graphics::Surface &surface, int x, int y) const;
};

} // End of namespace Neverhood

#endif /* NEVERHOOD_HDART_H */
