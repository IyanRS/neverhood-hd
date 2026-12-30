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

struct vpx_codec_ctx;

namespace Neverhood {

// HD pictures for an original video, which still sets the pace and plays the
// sound. They're stored as an AVI file, in MJPEG or VP9 format.
class HdVideo {
public:
	~HdVideo();
	bool open(const Common::Path &path);
	uint getFrameCount() const { return _frames.size(); }
	HdImagePtr getFrame(uint frame);
protected:
	struct Chunk {
		uint32 _offset, _size;
		bool _isKey;
	};
	Common::File _file;
	Common::Array<Chunk> _frames;

	// VP9 only
	vpx_codec_ctx *_codec = nullptr;
	uint _nextFrame = 0;
	HdImagePtr _lastImage;

	bool openCodec();
	HdImagePtr getJpegFrame(uint frame);
	HdImagePtr getVp9Frame(uint frame);
	static HdImagePtr createImage();
};

} // End of namespace Neverhood

#endif /* NEVERHOOD_HDVIDEO_H */
