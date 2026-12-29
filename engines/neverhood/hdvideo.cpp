/* ScummVM - Graphic Adventure Engine
 *
 * This program is free software: you can redistribute it and/or modify
 * it under the terms of the GNU General Public License as published by
 * the Free Software Foundation, either version 3 of the License, or
 * (at your option) any later version.
 */

#include "common/fs.h"
#include "common/memstream.h"
#include "common/textconsole.h"
#include "image/jpeg.h"
#include "neverhood/hdvideo.h"

namespace Neverhood {

bool HdVideo::open(const Common::Path &path) {
	const Common::FSNode node(path);
	if (!node.exists() || !_file.open(node))
		return false;
#ifndef USE_JPEG
	warning("HdVideo: HD videos can't be shown, this program was built without JPEG support");
	return false;
#endif

	const uint32 riff = _file.readUint32BE();
	_file.skip(4);
	if (riff != MKTAG('R', 'I', 'F', 'F') || _file.readUint32BE() != MKTAG('A', 'V', 'I', ' ')) {
		warning("HdVideo: %s is not an AVI file", path.toString().c_str());
		return false;
	}
	int64 movie = 0;
	while (_file.pos() + 8 <= _file.size()) {
		const uint32 tag = _file.readUint32BE();
		const uint32 size = _file.readUint32LE();
		const int64 start = _file.pos();
		if (tag == MKTAG('L', 'I', 'S', 'T') && _file.readUint32BE() == MKTAG('m', 'o', 'v', 'i')) {
			movie = start;
		} else if (tag == MKTAG('i', 'd', 'x', '1')) {
			for (uint32 i = 0; i < size / 16; i++) {
				Chunk chunk;
				_file.skip(8);
				chunk._offset = movie + _file.readUint32LE() + 8;
				chunk._size = _file.readUint32LE();
				_frames.push_back(chunk);
			}
			break;
		}
		_file.seek(start + size + (size & 1));
	}
	if (movie == 0 || _frames.empty()) {
		warning("HdVideo: %s is damaged", path.toString().c_str());
		return false;
	}
	return true;
}

HdImagePtr HdVideo::getFrame(uint frame) {
	if (frame >= _frames.size())
		return HdImagePtr();
	_file.seek(_frames[frame]._offset);
	Common::ScopedPtr<Common::SeekableReadStream> stream(_file.readStream(_frames[frame]._size));
	Image::JPEGDecoder decoder;
	decoder.setOutputPixelFormat(HdArt::getFormat());
	if (!stream || !decoder.loadStream(*stream)) {
		warning("HdVideo: Can't show frame %u", frame);
		return HdImagePtr();
	}
	HdImagePtr image(new HdImage());
	image->_surface.copyFrom(*decoder.getSurface());
	image->_width = image->_surface.w / kHdScale;
	image->_height = image->_surface.h / kHdScale;
	image->_isVideo = true;
	return image;
}

} // End of namespace Neverhood
