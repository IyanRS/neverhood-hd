// letters.cpp - a handwritten alphabet made of lines, so it can be scratched into clay.

#include "clay.h"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <map>

// Pairs of x and y. Capital letters are 10 high, small ones 6. A stroke which starts with / has corners, others are curves
static const struct {
	uint32_t letter;
	const char *strokes;
} kLetters[] = {
	{ 'a', "5 5 3 6 1 5 0 3 1 .5 3 0 5 2;5 6 5 3 5.3 .6 6.2 .1" },
	{ 'b', "/0 10 .1 0;0 4 2 6 4.5 5.2 5 3 4 .5 2 0 0 1.5" },
	{ 'c', "4.8 5 3 6 1 5 0 3 1 .8 3 0 4.9 1" },
	{ 'd', "5 4 3 6 1 5.2 0 3 1 .5 3 0 5 1.8;/5.1 10 5 0" },
	{ 'e', "0 3.1 5 3.5 4.6 5.2 2.8 6 .8 5 0 3 1 .6 3 0 5 .9" },
	{ 'f', "4 9.4 2.6 10 1.6 8.8 1.5 6 1.5 0;/0 5.8 3.6 6" },
	{ 'g', "5 5 3 6 1 5.2 0 3.2 1 1 3 .6 5 2.2;5 6 5 0 4.4 -2.4 2.4 -3.2 .3 -2.2" },
	{ 'h', "/0 10 .1 0;0 3.6 2 5.8 4 5.4 4.6 3.6 4.7 0" },
	{ 'i', "/0 6 .1 0;/0 8.5 .1 8.6" },
	{ 'j', "2 6 2 -1 1.2 -3 -.6 -2.8;/2 8.5 2.1 8.6" },
	{ 'k', "/0 10 .1 0;/4.2 6 .2 2.8 4.6 0" },
	{ 'l', "0 10 0 1.6 .7 .1 1.8 .3" },
	{ 'm', "/0 6 .1 0;0 4 1.6 6 3 5.2 3.3 3 3.3 0;3.3 4 5 6 6.4 5.2 6.7 3 6.8 0" },
	{ 'n', "/0 6 .1 0;0 3.8 2.2 6 4.2 5.2 4.7 3 4.8 0" },
	{ 'o', "2.7 6 .8 5.2 0 3 .8 .7 2.7 0 4.7 .8 5.4 3 4.6 5.3 2.7 6 1.6 5.8" },
	{ 'p', "/0 6 .1 -3;0 4 2 6 4.5 5.2 5 3 4 .5 2 0 0 1.6" },
	{ 'q', "5 5 3 6 1 5.2 0 3 1 .5 3 0 5 2;/5 6 5.1 -3" },
	{ 'r', "/0 6 .1 0;0 3.4 1.6 5.6 3.5 5.8" },
	{ 's', "4.4 5.2 2.4 6 .5 5 .9 3.6 3.6 2.7 4.5 1.4 3 .1 0 .7" },
	{ 't', "1.6 9 1.6 1.6 2.6 0 4.2 .5;/0 6 3.8 6.2" },
	{ 'u', "0 6 0 2 1.4 0 3.4 .4 4.6 2.4;/4.7 6 4.8 0" },
	{ 'v', "/0 6 2.4 0 4.8 6" },
	{ 'w', "/0 6 1.7 0 3.5 4.6 5.1 0 7 6" },
	{ 'x', "/0 6 4.6 0;/4.6 6 0 0" },
	{ 'y', "/0 6 2.6 .4;/5 6 1.4 -3" },
	{ 'z', "/0 6 4.6 6 0 0 4.8 .1" },
	{ 'A', "/0 0 3.2 10 6.4 0;/1.2 3.4 5.3 3.5" },
	{ 'B', "/0 10 .1 0;0 10 3.6 9.8 4.6 7.8 3.4 5.6 0 5.2;0 5.2 4 5 5.4 2.8 4 .3 0 0" },
	{ 'C', "6 8.4 4 10 1.4 9 0 5 1.2 1 3.8 0 6.2 1.6" },
	{ 'D', "/0 10 .1 0;0 10 3.6 9.6 6 6.6 5.8 3 3.4 .4 0 0" },
	{ 'E', "/5 10 0 10 0 0 5.2 0;/0 5.2 4 5.3" },
	{ 'F', "/5 10 0 10 0 0;/0 5.2 4 5.3" },
	{ 'G', "6 8.4 4 10 1.4 9 0 5 1.2 1 3.8 0 6.1 1.6 6.3 4.4;/3.6 4.4 6.8 4.5" },
	{ 'H', "/0 10 0 0;/6 10 6 0;/0 5 6 5.2" },
	{ 'I', "/0 10 .1 0" },
	{ 'J', "4 10 4 2.4 2.8 .2 .8 .3 0 2" },
	{ 'K', "/0 10 .1 0;/5.4 10 .2 4.4 5.8 0" },
	{ 'L', "/0 10 0 0 5 .1" },
	{ 'M', "/0 0 .6 10 3.8 3 7 10 7.6 0" },
	{ 'N', "/0 0 0 10 5.8 0 6 10" },
	{ 'O', "3.6 10 1 8.6 0 5 1 1.4 3.6 0 6.3 1.4 7.2 5 6.2 8.6 3.6 10 2.2 9.6" },
	{ 'P', "/0 10 .1 0;0 10 3.8 9.8 5.2 7.4 3.8 5 0 4.6" },
	{ 'Q', "3.6 10 1 8.6 0 5 1 1.4 3.6 0 6.3 1.4 7.2 5 6.2 8.6 3.6 10 2.2 9.6;/4.4 2.6 7.2 -.8" },
	{ 'R', "/0 10 .1 0;0 10 3.8 9.8 5.2 7.4 3.8 5 0 4.6;/2.4 4.7 5.6 0" },
	{ 'S', "5.4 8.6 3.2 10 .8 8.8 .6 6.8 3 5.3 5.2 3.8 5.2 1.4 2.8 0 0 1.4" },
	{ 'T', "/0 10 6.4 10;/3.2 10 3.3 0" },
	{ 'U', "0 10 0 3 1.4 .4 3.2 0 5.2 1 6 3.4 6 10" },
	{ 'V', "/0 10 3 0 6 10" },
	{ 'W', "/0 10 2 0 4.2 7.4 6.4 0 8.4 10" },
	{ 'X', "/0 10 5.8 0;/5.8 10 0 0" },
	{ 'Y', "/0 10 3 5 6 10;/3 5 3 0" },
	{ 'Z', "/0 10 5.8 10 0 0 6 .1" },
	{ '0', "2.8 10 .7 8.4 0 5 .7 1.5 2.8 0 4.9 1.5 5.6 5 4.9 8.5 2.8 10 1.8 9.6" },
	{ '1', "/0 8 2 10 2.1 0" },
	{ '2', "0 8 1.2 9.8 3.4 9.8 4.6 8 3.8 5.4 0 0;/0 0 5 .1" },
	{ '3', "0 9 2.2 10 4.4 8.6 3.6 6 1.6 5.4;1.6 5.4 4.4 4.6 4.9 2 2.8 0 0 1.1" },
	{ '4', "/3.7 0 3.6 10 0 3 5.4 3.1" },
	{ '5', "/4.6 10 .6 10 .3 5.6;.3 5.6 2.8 6.3 4.8 4.6 4.6 1.6 2.4 0 0 .9" },
	{ '6', "4 10 1.2 7 0 3.4 .9 .6 2.8 0 4.7 1.2 4.7 3.8 2.8 5.4 .3 3.8" },
	{ '7', "/0 10 5 10 1.6 0" },
	{ '8', "2.6 5.4 .6 7 1 9.2 2.6 10 4.3 9.2 4.6 7 2.6 5.4 .3 3.4 .6 .8 2.6 0 4.7 .8 5 3.4 2.6 5.4" },
	{ '9', "4.8 6.6 2.4 4.7 .4 6 .3 8.6 2.2 10 4.4 9.2 4.8 6.6 4.5 3 2.6 0" },
	{ '.', "/0 .2 .1 .2" },
	{ ',', "/.5 .5 0 -1.6" },
	{ ':', "/0 1 .1 1;/0 5 .1 5" },
	{ '!', "/0 10 .1 3.2;/.1 .2 .2 .2" },
	{ '?', "0 8 1.4 10 3.8 9.4 4.2 7.4 2.4 5.4 2.1 3.2;/2.1 .2 2.2 .2" },
	{ '\'', "/.3 10 0 7.6" },
	{ '"', "/0 10 0 7.8;/2 10 2 7.8" },
	{ '(', "2 11 .4 8.4 0 4.5 .6 .8 2.2 -2" },
	{ ')', "0 11 1.6 8.4 2 4.5 1.4 .8 -.2 -2" },
	{ '-', "/0 3.6 3 3.7" },
	{ '_', "/0 -1 5 -1" },
	{ '/', "/0 -1 4 10.6" },
	{ '\\', "/0 10.6 4 -1" },
	{ '+', "/0 4 5 4;/2.5 6.6 2.5 1.4" },
	{ '%', "1.4 10 0 8.4 1.4 6.8 2.8 8.4 1.4 10;5.8 3.2 4.4 1.6 5.8 0 7.2 1.6 5.8 3.2;/6.2 10 1 0" },
	{ '&', "6 0 1.4 7 1.6 9.4 3.2 10 4.2 8.4 3 6.2 .6 4 .2 1.6 2 0 4.4 1 6 4" },
	{ 0xA1, "/0 6 .1 -.8;/.1 8.6 .2 8.6" },                                  // Exclamation mark upside down
	{ 0xBF, "4 -1.2 2.6 -3 .4 -2.4 0 -.4 1.8 1.6 2.1 3.6;/2.1 6.2 2.2 6.2" }, // Question mark upside down
	{ 0x2026, "/0 .2 .1 .2;/2.6 .2 2.7 .2;/5.2 .2 5.3 .2" }
};

// Letters with something on top: the plain letter, and the mark
static const struct {
	uint32_t letter;
	char plain;
	const char *mark;
} kMarkedLetters[] = {
	{ 0xE1, 'a', "/-.6 7.6 .9 9.6" }, { 0xE9, 'e', "/-.6 7.6 .9 9.6" }, { 0xED, 'i', "/-.6 7.6 .9 9.6" },
	{ 0xF3, 'o', "/-.6 7.6 .9 9.6" }, { 0xFA, 'u', "/-.6 7.6 .9 9.6" }, { 0xFC, 'u', "/-1.2 8.5 -1.1 8.5;/1.2 8.5 1.3 8.5" },
	{ 0xF1, 'n', "-2.2 7.8 -1 9 .6 8 2 9.2" }, { 0xC1, 'A', "/-.6 11.4 .9 13" }, { 0xC9, 'E', "/-.6 11.4 .9 13" },
	{ 0xCD, 'I', "/-.6 11.4 .9 13" }, { 0xD3, 'O', "/-.6 11.4 .9 13" }, { 0xDA, 'U', "/-.6 11.4 .9 13" },
	{ 0xD1, 'N', "-2.2 11.4 -1 12.6 .6 11.6 2 12.8" }
};

struct Letter {
	std::vector<Segment> segments;
	float width = 0;
};

static void addStrokes(Letter &letter, const char *text, float moveX) {
	while (*text) {
		const bool hasCorners = *text == '/';
		if (hasCorners)
			text++;
		std::vector<float> xs, ys;
		while (*text && *text != ';') {
			char *end;
			xs.push_back(std::strtof(text, &end) + moveX);
			ys.push_back(std::strtof(end, &end));
			text = end;
		}
		if (*text == ';')
			text++;
		const int count = (int)xs.size();
		const int steps = hasCorners ? 1 : 5;
		float lastX = xs[0], lastY = ys[0];
		for (int i = 0; i + 1 < count; i++) {
			for (int step = 1; step <= steps; step++) {
				const float t = (float)step / steps;
				auto curve = [&](const std::vector<float> &v) {
					if (hasCorners)
						return v[i + 1];
					const float a = v[std::max(i - 1, 0)], b = v[i], c = v[i + 1], d = v[std::min(i + 2, count - 1)];
					return 0.5f * (2 * b + (c - a) * t + (2 * a - 5 * b + 4 * c - d) * t * t + (3 * b - a - 3 * c + d) * t * t * t);
				};
				const float x = curve(xs), y = curve(ys);
				letter.segments.push_back({ lastX, lastY, x, y });
				letter.width = std::max(letter.width, std::max(lastX, x));
				lastX = x;
				lastY = y;
			}
		}
	}
}

static const Letter &getLetter(uint32_t code) {
	static const std::map<uint32_t, Letter> letters = [] {
		std::map<uint32_t, Letter> result;
		for (const auto &entry : kLetters)
			addStrokes(result[entry.letter], entry.strokes, 0);
		for (const auto &entry : kMarkedLetters) {
			Letter letter = result[entry.plain];
			if (entry.plain == 'i') // The mark replaces the dot
				letter.segments.pop_back();
			const float width = letter.width;
			addStrokes(letter, entry.mark, width / 2);
			letter.width = std::max(width, 1.0f);
			result[entry.letter] = letter;
		}
		return result;
	}();
	const auto found = letters.find(code);
	return found != letters.end() ? found->second : letters.at('?');
}

static std::vector<uint32_t> decode(const std::string &text) {
	std::vector<uint32_t> codes;
	for (size_t i = 0; i < text.size();) {
		const unsigned char c = text[i++];
		const int extra = c >= 0xF0 ? 3 : c >= 0xE0 ? 2 : c >= 0xC0 ? 1 : 0;
		uint32_t code = extra ? c & (0x3F >> extra) : c;
		for (int j = 0; j < extra && i < text.size(); j++)
			code = code << 6 | (text[i++] & 0x3F);
		codes.push_back(code);
	}
	return codes;
}

static const float kSpaceWidth = 4.2f, kGap = 2.3f;

float measureText(const std::string &text, float size) {
	float width = 0;
	for (const uint32_t code : decode(text))
		width += code == ' ' ? kSpaceWidth : getLetter(code).width + kGap;
	return std::max(width - kGap, 0.0f) * size / 10;
}

Shape makeText(const std::string &text, float x, float baseline, float size, float wobble) {
	Shape shape;
	shape.kind = kShapeText;
	shape.radius = std::max(size * 0.085f, 1.25f);
	shape.rect = { x, baseline - size * 1.35f, measureText(text, size), size * 1.75f };
	const float scale = size / 10;
	uint32_t seed = 7;
	for (const uint32_t code : decode(text)) {
		if (code == ' ') {
			x += kSpaceWidth * scale;
			continue;
		}
		const Letter &letter = getLetter(code);
		// Every letter is a bit crooked, and the same ones always in the same way
		auto next = [&seed, code] {
			seed = (seed ^ code) * 16777619u + 97;
			return ((seed >> 12) % 1000) / 500.0f - 1;
		};
		const float angle = next() * 0.11f * wobble, up = next() * 0.7f * wobble, bigger = 1 + next() * 0.1f * wobble;
		const float middle = letter.width / 2;
		auto place = [&](float px, float py, float &outX, float &outY) {
			px = (px - middle) * bigger;
			py = (py - 3) * bigger;
			outX = x + (middle + px * std::cos(angle) - py * std::sin(angle)) * scale;
			outY = baseline - (3 + up + px * std::sin(angle) + py * std::cos(angle)) * scale;
		};
		for (const Segment &s : letter.segments) {
			Segment placed;
			place(s.x1, s.y1, placed.x1, placed.y1);
			place(s.x2, s.y2, placed.x2, placed.y2);
			shape.segments.push_back(placed);
		}
		x += (letter.width + kGap) * scale;
	}
	return shape;
}

std::vector<std::string> wrapText(const std::string &text, float size, float width) {
	std::vector<std::string> lines(1);
	size_t start = 0;
	while (start < text.size()) {
		const size_t end = std::min(text.find(' ', start), text.size());
		std::string word = text.substr(start, end - start);
		const std::string longer = lines.back().empty() ? word : lines.back() + " " + word;
		if (!lines.back().empty() && measureText(longer, size) > width)
			lines.push_back(word);
		else
			lines.back() = longer;
		while (measureText(lines.back(), size) > width) { // A long path for example
			word = lines.back();
			size_t length = word.size();
			while (length > 1 && (measureText(word.substr(0, length), size) > width || ((unsigned char)word[length] & 0xC0) == 0x80))
				length--;
			lines.back() = word.substr(0, length);
			lines.push_back(word.substr(length));
		}
		start = end + 1;
	}
	return lines;
}
