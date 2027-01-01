// clay.h - draws shapes and letters as a lit clay surface, without any picture files.
// Everything is added to a height map, which is then lit from the top left.

#ifndef NEVERHOOD_LAUNCHER_CLAY_H
#define NEVERHOOD_LAUNCHER_CLAY_H

#include <cstdint>
#include <string>
#include <vector>

struct Color {
	float r, g, b;
};

struct Rect {
	float x, y, w, h;

	bool contains(float px, float py) const { return px >= x && py >= y && px < x + w && py < y + h; }
	bool intersects(const Rect &o) const { return x < o.x + o.w && o.x < x + w && y < o.y + o.h && o.y < y + h; }
	Rect grown(float by) const { return { x - by, y - by, w + 2 * by, h + 2 * by }; }
};

struct Segment {
	float x1, y1, x2, y2;
};

enum ShapeKind {
	kShapeCalm,     // Smooths the wall out, so that text on it is easy to read
	kShapeHole,     // A hole with a flat floor
	kShapeBlock,    // A block with round edges
	kShapeTriangle, // The same, pointing down (or up, if the size is negative)
	kShapeRim,      // A roll of clay around a rectangle
	kShapeRoll,     // A roll of clay from the left to the right of a rectangle
	kShapeLines,    // Raised rolls along the segments
	kShapeText,     // Letters which are scratched in along the segments
	kShapeDim       // Darkens everything before it
};

struct Shape {
	ShapeKind kind;
	Rect rect;
	float height = 0; // Of the top or the floor, the wall is at 0
	float radius = 0; // Of the corners, the roll or the pen
	float amount = 1; // How strong it is
	Color color = { 0, 0, 0 };
	std::vector<Segment> segments;

	Rect bounds() const;
};

extern const Color kWallColor, kSandColor, kDarkColor, kGreenColor, kRedColor;

// The size is the height of a capital letter. Returns the width
float measureText(const std::string &text, float size);
Shape makeText(const std::string &text, float x, float baseline, float size, float wobble = 0.5f);
std::vector<std::string> wrapText(const std::string &text, float size, float width);

class ClaySurface {
public:
	// The layout has a fixed size, it's scaled and centered in the window. The wall fills the whole window
	void resize(int width, int height, float layoutWidth, float layoutHeight);
	void draw(const Rect &area, const std::vector<const Shape *> &shapes);

	int width() const { return _width; }
	int height() const { return _height; }
	const uint32_t *pixels() const { return _pixels.data(); }
	Rect visibleArea() const { return { -_offsetX / _scale, -_offsetY / _scale, _width / _scale, _height / _scale }; }
	void toPixels(const Rect &area, int &x1, int &y1, int &x2, int &y2) const;
	void toLayout(float &x, float &y) const { x = (x - _offsetX) / _scale; y = (y - _offsetY) / _scale; }

private:
	int _width = 0, _height = 0;
	float _scale = 1, _offsetX = 0, _offsetY = 0;
	std::vector<float> _wall;
	std::vector<uint32_t> _pixels;
};

#endif
