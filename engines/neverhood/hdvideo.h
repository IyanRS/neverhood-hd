/* ScummVM - Graphic Adventure Engine
 *
 * This program is free software: you can redistribute it and/or modify
 * it under the terms of the GNU General Public License as published by
 * the Free Software Foundation, either version 3 of the License, or
 * (at your option) any later version.
 */

#ifndef NEVERHOOD_HDVIDEO_H
#define NEVERHOOD_HDVIDEO_H

#include "common/array.h"
#include "common/file.h"
#include "neverhood/hdart.h"

namespace Neverhood {

// HD pictures for an original video, which still sets the pace and plays the
// sound. They're stored as an MJPEG AVI file.
class HdVideo {
public:
	bool open(const Common::Path &path);
	uint getFrameCount() const { return _frames.size(); }
	HdImagePtr getFrame(uint frame);
protected:
	struct Chunk {
		uint32 _offset, _size;
	};
	Common::File _file;
	Common::Array<Chunk> _frames;
};

} // End of namespace Neverhood

#endif /* NEVERHOOD_HDVIDEO_H */
