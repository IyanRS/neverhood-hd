#include "clay.h"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <functional>
#include <thread>

const Color kWallColor = { 0.95f, 0.58f, 0.46f };
const Color kSandColor = { 0.95f, 0.71f, 0.45f };
const Color kDarkColor = { 0.10f, 0.05f, 0.05f };
const Color kGreenColor = { 0.55f, 0.74f, 0.36f };
const Color kRedColor = { 0.86f, 0.30f, 0.24f };

static float mix(float a, float b, float t) { return a + (b - a) * t; }
static float clamp01(float v) { return std::min(std::max(v, 0.0f), 1.0f); }
static float smooth(float from, float to, float v) {
	const float t = clamp01((v - from) / (to - from));
	return t * t * (3 - 2 * t);
}

static uint32_t hash(int x, int y, uint32_t seed) {
	uint32_t h = (uint32_t)x * 374761393u + (uint32_t)y * 668265263u + seed * 2246822519u;
	h = (h ^ (h >> 13)) * 1274126177u;
	return h ^ (h >> 16);
}

static float random(int x, int y, uint32_t seed) { return (hash(x, y, seed) & 0xFFFF) / 32767.5f - 1; }

// From -1 to 1
static float noise(float x, float y, uint32_t seed) {
	const int ix = (int)std::floor(x), iy = (int)std::floor(y);
	float fx = x - ix, fy = y - iy;
	fx = fx * fx * fx * (fx * (fx * 6 - 15) + 10);
	fy = fy * fy * fy * (fy * (fy * 6 - 15) + 10);
	return mix(mix(random(ix, iy, seed), random(ix + 1, iy, seed), fx),
		mix(random(ix, iy + 1, seed), random(ix + 1, iy + 1, seed), fx), fy);
}

// Pieces of clay which were smeared on with a thumb. Each one has a sharp edge on one side, and runs out on the other
static float smears(float x, float y, float cell, uint32_t seed) {
	x /= cell;
	y /= cell;
	const int ix = (int)std::floor(x), iy = (int)std::floor(y);
	float height = 0;
	for (int cy = iy - 1; cy <= iy + 1; cy++) {
		for (int cx = ix - 1; cx <= ix + 1; cx++) {
			const float dx = x - cx - 0.5f - random(cx, cy, seed) * 0.4f;
			const float dy = y - cy - 0.5f - random(cx, cy, seed + 1) * 0.4f;
			const float turn = random(cx, cy, seed + 2) * 3.14f, flat = 1.25f + random(cx, cy, seed + 3) * 0.3f;
			const float along = dx * std::cos(turn) + dy * std::sin(turn), across = (dy * std::cos(turn) - dx * std::sin(turn)) * flat;
			const float away = std::hypot(along, across);
			const float inside = (0.68f + random(cx, cy, seed + 4) * 0.2f - away) * cell;
			if (inside < -2 || random(cx, cy, seed + 6) < -0.35f)
				continue;
			const float side = smooth(-0.3f, 0.9f, along / std::max(away, 0.01f));
			height += side * (0.65f + random(cx, cy, seed + 5) * 0.35f) * smooth(-1.6f, 1.8f, inside) * std::exp(-std::max(inside, 0.0f) / (cell * 0.2f));
		}
	}
	return height;
}

// Short scratches of a tool or a fingernail
static float scratches(float x, float y) {
	const float cell = 120;
	const int ix = (int)std::floor(x / cell), iy = (int)std::floor(y / cell);
	float depth = 0;
	for (int cy = iy - 1; cy <= iy + 1; cy++) {
		for (int cx = ix - 1; cx <= ix + 1; cx++) {
			if (random(cx, cy, 50) < 0.1f)
				continue;
			const float middleX = (cx + 0.5f + random(cx, cy, 51) * 0.45f) * cell, middleY = (cy + 0.5f + random(cx, cy, 52) * 0.45f) * cell;
			const float turn = random(cx, cy, 53) * 3.14f, length = 11 + random(cx, cy, 54) * 9;
			const float along = (x - middleX) * std::cos(turn) + (y - middleY) * std::sin(turn);
			const float across = (y - middleY) * std::cos(turn) - (x - middleX) * std::sin(turn) + along * along * random(cx, cy, 55) * 0.012f;
			depth += std::exp(-across * across / 0.9f) * (1 - smooth(length * 0.4f, length, std::fabs(along)));
		}
	}
	return depth;
}

static float wallHeight(float x, float y) {
	const float warpX = x + noise(x / 44, y / 44, 1) * 17 + noise(x / 17, y / 17, 3) * 3.2f + noise(x / 5, y / 5, 9) * 0.8f;
	const float warpY = y + noise(x / 44, y / 44, 2) * 17 + noise(x / 17, y / 17, 4) * 3.2f + noise(x / 5, y / 5, 11) * 0.8f;
	// Turned, because the grid of the noise would be visible otherwise
	const float turnedX = x * 0.8f - y * 0.6f, turnedY = x * 0.6f + y * 0.8f;
	return noise(turnedX / 190, turnedY / 190, 5) * 8 + noise(turnedX / 62, turnedY / 62, 6) * 3.2f + noise(x / 27, y / 27, 12) * 1.0f +
		smears(warpX, warpY, 105, 10) * 2.5f + smears(warpX * 0.8f - warpY * 0.6f, warpX * 0.6f + warpY * 0.8f, 58, 20) * 1.3f +
		smears(warpX + 31, warpY + 17, 27, 40) * 0.5f * smooth(-0.3f, 0.5f, noise(x / 90, y / 90, 7)) -
		scratches(warpX, warpY) * 0.8f + noise(turnedX / 7, turnedY / 7, 8) * 0.12f + noise(turnedX / 2.6f, turnedY / 2.6f, 13) * 0.03f;
}

static float roundedRect(float x, float y, const Rect &r, float radius) {
	const float qx = std::fabs(x - r.x - r.w / 2) - r.w / 2 + radius, qy = std::fabs(y - r.y - r.h / 2) - r.h / 2 + radius;
	return std::hypot(std::max(qx, 0.0f), std::max(qy, 0.0f)) + std::min(std::max(qx, qy), 0.0f) - radius;
}

static float toSegment(float x, float y, const Segment &s) {
	const float dx = s.x2 - s.x1, dy = s.y2 - s.y1, length = dx * dx + dy * dy;
	const float t = length > 0 ? clamp01(((x - s.x1) * dx + (y - s.y1) * dy) / length) : 0;
	return std::hypot(x - s.x1 - dx * t, y - s.y1 - dy * t);
}

static float triangle(float x, float y, const Rect &r, float radius, bool pointsUp) {
	// A triangle which stands on its tip, seen from its middle
	const float half = r.w / 2 - radius, height = r.h - 2 * radius;
	x = std::fabs(x - r.x - r.w / 2);
	y -= r.y + radius;
	if (pointsUp)
		y = height - y;
	const float length = std::hypot(half, height);
	const float side = ((x - half) * height + y * half) / length;
	const float outside = std::max(side, -y);
	if (outside <= 0)
		return outside - radius;
	return std::min(toSegment(x, y, { 0, height, half, 0 }), toSegment(x, y, { 0, 0, half, 0 })) - radius;
}

Rect Shape::bounds() const {
	switch (kind) {
	case kShapeCalm:
		return rect.grown(30);
	case kShapeDim:
		return rect;
	case kShapeText:
	case kShapeLines:
		return rect.grown(radius * 3 + 2);
	default:
		return rect.grown(radius + 16);
	}
}

static void forRows(int from, int to, int width, const std::function<void(int)> &row) {
	const int count = (to - from) * width > 30000 ? std::max(1u, std::min(std::thread::hardware_concurrency(), 16u)) : 1;
	std::atomic<int> next(from);
	auto work = [&] {
		for (int y; (y = next++) < to;)
			row(y);
	};
	std::vector<std::thread> threads;
	for (int i = 1; i < count; i++)
		threads.emplace_back(work);
	work();
	for (std::thread &thread : threads)
		thread.join();
}

void ClaySurface::resize(int width, int height, float layoutWidth, float layoutHeight) {
	_width = width;
	_height = height;
	_scale = std::min(width / layoutWidth, height / layoutHeight);
	_offsetX = (width - layoutWidth * _scale) / 2;
	_offsetY = (height - layoutHeight * _scale) / 2;
	_wall.resize((size_t)width * height);
	_pixels.assign((size_t)width * height, 0xFF000000);
	forRows(0, height, width, [&](int y) {
		for (int x = 0; x < width; x++)
			_wall[(size_t)y * width + x] = wallHeight((x + 0.5f - _offsetX) / _scale, (y + 0.5f - _offsetY) / _scale);
	});
}

void ClaySurface::toPixels(const Rect &area, int &x1, int &y1, int &x2, int &y2) const {
	x1 = std::clamp((int)std::floor(area.x * _scale + _offsetX), 0, _width);
	y1 = std::clamp((int)std::floor(area.y * _scale + _offsetY), 0, _height);
	x2 = std::clamp((int)std::ceil((area.x + area.w) * _scale + _offsetX), x1, _width);
	y2 = std::clamp((int)std::ceil((area.y + area.h) * _scale + _offsetY), y1, _height);
}

void ClaySurface::draw(const Rect &area, const std::vector<const Shape *> &shapes) {
	int ax1, ay1, ax2, ay2, x1, y1, x2, y2;
	toPixels(area, ax1, ay1, ax2, ay2);
	if (ax1 == ax2 || ay1 == ay2)
		return;
	// The surroundings throw shadows into the area
	const Rect surroundings = area.grown(34);
	toPixels(surroundings, x1, y1, x2, y2);
	const int width = x2 - x1, height = y2 - y1;

	struct Point {
		float height;
		Color color;
		float ink; // How dark the scratches are
	};
	std::vector<Point> points((size_t)width * height);
	std::vector<std::vector<float>> distances(shapes.size());
	for (size_t i = 0; i < shapes.size(); i++) {
		const Shape &shape = *shapes[i];
		if ((shape.kind != kShapeText && shape.kind != kShapeLines) || !shape.bounds().intersects(surroundings))
			continue;
		distances[i].assign(points.size(), 1000);
		const float reach = shape.radius * 2.6f + 1;
		for (const Segment &s : shape.segments) {
			int sx1, sy1, sx2, sy2;
			toPixels(Rect{ std::min(s.x1, s.x2), std::min(s.y1, s.y2), std::fabs(s.x1 - s.x2), std::fabs(s.y1 - s.y2) }.grown(reach),
				sx1, sy1, sx2, sy2);
			for (int y = std::max(sy1, y1); y < std::min(sy2, y2); y++) {
				for (int x = std::max(sx1, x1); x < std::min(sx2, x2); x++) {
					float &distance = distances[i][(size_t)(y - y1) * width + x - x1];
					distance = std::min(distance, toSegment((x + 0.5f - _offsetX) / _scale, (y + 0.5f - _offsetY) / _scale, s));
				}
			}
		}
	}

	const float soft = std::max(0.8f / _scale, 0.5f); // The width of edges
	forRows(y1, y2, width, [&](int y) {
		const float ly = (y + 0.5f - _offsetY) / _scale;
		Point *row = &points[(size_t)(y - y1) * width];
		for (int x = x1; x < x2; x++)
			row[x - x1] = { _wall[(size_t)y * _width + x], kWallColor, 0 };
		for (size_t i = 0; i < shapes.size(); i++) {
			const Shape &shape = *shapes[i];
			const Rect bounds = shape.bounds();
			if (ly < bounds.y || ly > bounds.y + bounds.h)
				continue;
			int sx1, sy1, sx2, sy2;
			toPixels(bounds, sx1, sy1, sx2, sy2);
			for (int x = std::max(sx1, x1); x < std::min(sx2, x2); x++) {
				Point &p = row[x - x1];
				const float lx = (x + 0.5f - _offsetX) / _scale;
				auto paint = [&](float amount) {
					p.color = { mix(p.color.r, shape.color.r, amount), mix(p.color.g, shape.color.g, amount), mix(p.color.b, shape.color.b, amount) };
					p.ink *= 1 - amount;
				};
				// Nothing made by hand is straight
				const float crooked = noise(lx / 26, ly / 26, 30) * 1.5f + noise(lx / 8, ly / 8, 31) * 0.4f;
				const float lumps = noise((lx * 0.8f - ly * 0.6f) / 30, (lx * 0.6f + ly * 0.8f) / 30, 32) * 0.9f +
					noise((lx * 0.8f - ly * 0.6f) / 8, (lx * 0.6f + ly * 0.8f) / 8, 33) * 0.13f;
				switch (shape.kind) {
				case kShapeCalm: {
					const float d = roundedRect(lx, ly, shape.rect, 20);
					p.height = mix(p.height, p.height * 0.3f, shape.amount * (1 - smooth(-10, 28, d)));
					break;
				}
				case kShapeHole: {
					const float d = roundedRect(lx, ly, shape.rect, shape.radius) + crooked;
					p.height += 2.2f * shape.amount * std::exp(-(d - 5) * (d - 5) / 14);
					const float inside = 1 - smooth(-1.6f, 1.6f, d);
					p.height = mix(p.height, shape.height + lumps, inside);
					paint(inside);
					break;
				}
				case kShapeBlock:
				case kShapeTriangle: {
					const Rect &r = shape.rect;
					const bool pointsUp = r.h < 0;
					const Rect upright = { r.x, pointsUp ? r.y + r.h : r.y, r.w, std::fabs(r.h) };
					const float d = crooked * 0.7f +
						(shape.kind == kShapeBlock ? roundedRect(lx, ly, upright, shape.radius) : triangle(lx, ly, upright, shape.radius, pointsUp));
					const float edge = 1 - clamp01(-d / 7);
					const float inside = 1 - smooth(-soft, soft, d);
					p.height = mix(p.height, shape.height + lumps * 1.3f - 7 * (1 - std::sqrt(1 - edge * edge * 0.98f)), inside);
					paint(inside);
					break;
				}
				case kShapeRim:
				case kShapeRoll:
				case kShapeLines: {
					float radius = shape.radius * (1 + noise(lx / 19, ly / 19, 34) * 0.13f), d;
					if (shape.kind == kShapeRim) {
						d = std::fabs(roundedRect(lx, ly, shape.rect, std::min(shape.rect.h / 2, 16.0f)) + crooked * 0.8f);
					} else if (shape.kind == kShapeRoll) {
						const float middle = shape.rect.y + shape.rect.h / 2;
						const float end = std::max(shape.rect.x + shape.rect.w - radius, shape.rect.x + radius);
						d = toSegment(lx, ly + crooked * 0.5f, { shape.rect.x + radius, middle, end, middle });
					} else {
						d = distances[i][(size_t)(y - y1) * width + x - x1];
					}
					const float inside = 1 - smooth(-soft, soft, d - radius);
					const float round = std::sqrt(std::max(radius * radius - d * d, 0.0f));
					const float top = shape.height + round * 0.9f + lumps * 0.8f;
					if (shape.kind == kShapeRim)
						p.height = std::max(p.height, mix(p.height, p.height * 0.4f + top, inside));
					else
						p.height = mix(p.height, top, inside);
					paint(inside);
					break;
				}
				case kShapeText: {
					const float d = distances[i][(size_t)(y - y1) * width + x - x1] / shape.radius;
					if (d > 2.6f)
						break;
					const float groove = std::max(1 - d * d * 0.8f, 0.0f);
					// Large letters are dark because of their depth, small ones need some help
					const float ink = mix(0.85f, 0.38f, smooth(1.2f, 5, shape.radius));
					p.height -= shape.radius * shape.amount * (1.75f * groove * groove - 0.16f * std::exp(-(d - 1.6f) * (d - 1.6f) * 5));
					p.ink = std::max(p.ink, shape.amount * ink * (1 - smooth(0.25f, 1.05f, d)));
					break;
				}
				case kShapeDim:
					p.color = { p.color.r * shape.amount, p.color.g * shape.amount, p.color.b * shape.amount };
					break;
				}
			}
		}
	});

	// Light from the top, a bit from the left
	const float lightX = -0.34f, lightY = -0.66f, lightZ = 0.67f;
	const float flat = std::hypot(lightX, lightY), climb = lightZ / flat;
	const Rect visible = visibleArea();
	forRows(ay1, ay2, ax2 - ax1, [&](int y) {
		auto heightAt = [&](int px, int py) {
			px = std::clamp(px, x1, x2 - 1);
			py = std::clamp(py, y1, y2 - 1);
			return points[(size_t)(py - y1) * width + px - x1].height;
		};
		for (int x = ax1; x < ax2; x++) {
			const Point &p = points[(size_t)(y - y1) * width + x - x1];
			const float slopeX = (heightAt(x + 1, y) - heightAt(x - 1, y)) * _scale / 2;
			const float slopeY = (heightAt(x, y + 1) - heightAt(x, y - 1)) * _scale / 2;
			const float length = 1 / std::sqrt(slopeX * slopeX + slopeY * slopeY + 1);
			const float facing = std::max((-slopeX * lightX - slopeY * lightY + lightZ) * length, 0.0f);

			float light = 1;
			for (float way = 1.2f; way < 30 && light > 0; way *= 1.28f) {
				const float above = heightAt(x + (int)std::lround(lightX / flat * way * _scale), y + (int)std::lround(lightY / flat * way * _scale)) -
					p.height - way * climb;
				light = std::min(light, 1 - clamp01(above / (0.5f + way * 0.16f)));
			}

			const float lx = (x - _offsetX) / _scale, ly = (y - _offsetY) / _scale;
			const float awayX = (lx - visible.x) / visible.w - 0.56f, awayY = (ly - visible.y) / visible.h - 0.36f;
			const float lamp = 1.06f - 0.55f * (awayX * awayX + awayY * awayY);
			const float deep = mix(0.45f, 1, smooth(-15, 0, p.height));
			float brightness = (0.34f + 0.66f * facing / lightZ * mix(0.12f, 1, light)) * lamp * deep * (1 - 0.72f * p.ink);
			brightness = std::min(brightness, 1.35f);

			const float shineZ = (lightZ + 1) / std::sqrt(lightX * lightX + lightY * lightY + (lightZ + 1) * (lightZ + 1));
			const float shineX = lightX * shineZ / (lightZ + 1), shineY = lightY * shineZ / (lightZ + 1);
			const float mirror = std::max((-slopeX * shineX - slopeY * shineY + shineZ) * length, 0.0f);
			const float shine = std::pow(mirror, 48.0f) * 0.1f * light * smooth(0.1f, 0.5f, p.color.r) * (1 - p.ink);

			// Shadows on clay are more red than gray
			auto channel = [&](float color, float power) {
				return (uint32_t)(clamp01(color * std::pow(brightness, power) + shine * (0.4f + color)) * 255 + 0.5f);
			};
			_pixels[(size_t)y * _width + x] = 0xFF000000 | channel(p.color.r, 0.9f) << 16 | channel(p.color.g, 1.2f) << 8 | channel(p.color.b, 1.3f);
		}
	});
}
