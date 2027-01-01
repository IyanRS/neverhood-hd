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
#include "graphics/yuv_to_rgb.h"
#include "image/jpeg.h"
#include "neverhood/hdvideo.h"

#ifdef USE_VPX
#include <vpx/vp8dx.h>
#include <vpx/vpx_decoder.h>
#endif

namespace Neverhood {

HdVideo::~HdVideo() {
#ifdef USE_VPX
	if (_codec)
		vpx_codec_destroy(_codec);
	delete _codec;
#endif
}

bool HdVideo::open(const Common::Path &path) {
	const Common::FSNode node(path);
	if (!node.exists() || !_file.open(node))
		return false;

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
				_file.skip(4);
				chunk._isKey = _file.readUint32LE() & 0x10;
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
	return openCodec();
}

bool HdVideo::openCodec() {
	_file.seek(_frames[0]._offset);
	const bool isJpeg = _file.readUint16BE() == 0xFFD8;
	if (isJpeg) {
#ifdef USE_JPEG
		return true;
#endif
	} else {
#ifdef USE_VPX
		_codec = new vpx_codec_ctx();
		// Large videos take a single thread too long for some frames
		vpx_codec_dec_cfg_t config = {4, 0, 0};
		if (vpx_codec_dec_init(_codec, vpx_codec_vp9_dx(), &config, 0) == VPX_CODEC_OK)
			return true;
		delete _codec;
		_codec = nullptr;
#endif
	}
	warning("HdVideo: HD videos can't be shown, this program was built without %s support", isJpeg ? "JPEG" : "VP9");
	return false;
}

HdImagePtr HdVideo::createImage() {
	HdImagePtr image(new HdImage());
	image->_isVideo = true;
	return image;
}

HdImagePtr HdVideo::getFrame(uint frame) {
	if (frame >= _frames.size())
		return HdImagePtr();
	return _codec ? getVp9Frame(frame) : getJpegFrame(frame);
}

HdImagePtr HdVideo::getJpegFrame(uint frame) {
	_file.seek(_frames[frame]._offset);
	Common::ScopedPtr<Common::SeekableReadStream> stream(_file.readStream(_frames[frame]._size));
	Image::JPEGDecoder decoder;
	decoder.setOutputPixelFormat(HdArt::getFormat());
	if (!stream || !decoder.loadStream(*stream)) {
		warning("HdVideo: Can't show frame %u", frame);
		return HdImagePtr();
	}
	HdImagePtr image = createImage();
	image->_surface.copyFrom(*decoder.getSurface());
	image->_width = image->_surface.w / kHdScale;
	image->_height = image->_surface.h / kHdScale;
	return image;
}

HdImagePtr HdVideo::getVp9Frame(uint frame) {
#ifdef USE_VPX
	if (_lastImage && frame + 1 == _nextFrame)
		return _lastImage;

	// Most frames only store what changed, so decoding starts at the last
	// complete one, or goes on where it stopped
	uint first = frame;
	while (first > 0 && !_frames[first]._isKey)
		first--;
	if (_nextFrame > first && _nextFrame <= frame)
		first = _nextFrame;

	_lastImage.reset();
	_nextFrame = 0;
	const vpx_image_t *picture = nullptr;
	Common::Array<byte> data;
	for (uint i = first; i <= frame; i++) {
		data.resize(_frames[i]._size);
		_file.seek(_frames[i]._offset);
		if (_file.read(data.data(), data.size()) != data.size() ||
				vpx_codec_decode(_codec, data.data(), data.size(), nullptr, 0) != VPX_CODEC_OK) {
			warning("HdVideo: Can't show frame %u", frame);
			return HdImagePtr();
		}
		vpx_codec_iter_t iter = nullptr;
		picture = vpx_codec_get_frame(_codec, &iter);
	}
	if (!picture || (picture->fmt != VPX_IMG_FMT_I444 && picture->fmt != VPX_IMG_FMT_I420)) {
		warning("HdVideo: Can't show frame %u", frame);
		return HdImagePtr();
	}

	HdImagePtr image = createImage();
	image->_surface.create(picture->d_w, picture->d_h, HdArt::getFormat());
	image->_width = image->_surface.w / kHdScale;
	image->_height = image->_surface.h / kHdScale;
	const Graphics::YUVToRGBManager::LuminanceScale scale = picture->range == VPX_CR_FULL_RANGE ?
		Graphics::YUVToRGBManager::kScaleFull : Graphics::YUVToRGBManager::kScaleITU;
	const byte *const *planes = picture->planes;
	const int *stride = picture->stride;
	if (picture->fmt == VPX_IMG_FMT_I444)
		YUVToRGBMan.convert444(&image->_surface, scale, planes[0], planes[1], planes[2], picture->d_w, picture->d_h, stride[0], stride[1]);
	else
		YUVToRGBMan.convert420(&image->_surface, scale, planes[0], planes[1], planes[2], picture->d_w, picture->d_h, stride[0], stride[1]);
	_lastImage = image;
	_nextFrame = frame + 1;
	return image;
#else
	return HdImagePtr();
#endif
}

} // End of namespace Neverhood
