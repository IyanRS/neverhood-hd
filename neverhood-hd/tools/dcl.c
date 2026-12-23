/*
 * PKWARE Data Compression Library "explode" decoder.
 *
 * Adapted from blast.c by Mark Adler (zlib contrib/blast), rewritten to decode
 * from memory to memory. This is an altered version, not the original software.
 *
 * Copyright (C) 2003, 2012, 2013 Mark Adler
 *
 * This software is provided 'as-is', without any express or implied warranty.
 * In no event will the author be held liable for any damages arising from the
 * use of this software. Permission is granted to anyone to use this software
 * for any purpose, including commercial applications, and to alter it and
 * redistribute it freely, subject to the following restrictions:
 *
 * 1. The origin of this software must not be misrepresented; you must not
 *    claim that you wrote the original software. If you use this software in a
 *    product, an acknowledgment in the product documentation would be
 *    appreciated but is not required.
 * 2. Altered source versions must be plainly marked as such, and must not be
 *    misrepresented as being the original software.
 * 3. This notice may not be removed or altered from any source distribution.
 */
#include <stdint.h>

#ifdef _WIN32
#define EXPORT __declspec(dllexport)
#else
#define EXPORT
#endif

/* Code lengths, packed as (repeat - 1) << 4 | length */
static const uint8_t literalLengths[] = {
	11, 124, 8, 7, 28, 7, 188, 13, 76, 4, 10, 8, 12, 10, 12, 10,
	8, 23, 8, 9, 7, 6, 7, 8, 7, 6, 55, 8, 23, 24, 12, 11,
	7, 9, 11, 12, 6, 7, 22, 5, 7, 24, 6, 11, 9, 6, 7, 22,
	7, 11, 38, 7, 9, 8, 25, 11, 8, 11, 9, 12, 8, 12, 5, 38,
	5, 38, 5, 11, 7, 5, 6, 21, 6, 10, 53, 8, 7, 24, 10, 27,
	44, 253, 253, 253, 252, 252, 252, 13, 12, 45, 12, 45, 12, 61, 12, 45,
	44, 173
};
static const uint8_t lengthLengths[] = {2, 35, 36, 53, 38, 23};
static const uint8_t distanceLengths[] = {2, 20, 53, 230, 247, 151, 248};
static const short lengthBase[] = {3, 2, 4, 5, 6, 7, 8, 9, 10, 12, 16, 24, 40, 72, 136, 264};
static const uint8_t lengthExtra[] = {0, 0, 0, 0, 0, 0, 0, 0, 1, 2, 3, 4, 5, 6, 7, 8};

enum { MAX_BITS = 13, END_LENGTH = 519 };

typedef struct {
	short count[MAX_BITS + 1];
	short symbol[256];
} Huffman;

typedef struct {
	const uint8_t *pos, *end;
	uint32_t buffer;
	int count;
	int error;
} Stream;

static void construct(Huffman *h, const uint8_t *packed, int n) {
	short length[256], offset[MAX_BITS + 2];
	int symbols = 0, i;

	while (n--) {
		int repeat = (*packed >> 4) + 1;
		int len = *packed++ & 15;
		while (repeat--)
			length[symbols++] = len;
	}
	for (i = 0; i <= MAX_BITS; i++)
		h->count[i] = 0;
	for (i = 0; i < symbols; i++)
		h->count[length[i]]++;
	offset[1] = 0;
	for (i = 1; i <= MAX_BITS; i++)
		offset[i + 1] = offset[i] + h->count[i];
	for (i = 0; i < symbols; i++)
		if (length[i])
			h->symbol[offset[length[i]]++] = i;
}

static int bits(Stream *s, int need) {
	int value;

	while (s->count < need) {
		if (s->pos >= s->end) {
			s->error = 1;
			return 0;
		}
		s->buffer |= (uint32_t)*s->pos++ << s->count;
		s->count += 8;
	}
	value = s->buffer & ((1u << need) - 1);
	s->buffer >>= need;
	s->count -= need;
	return value;
}

static int decode(Stream *s, const Huffman *h) {
	int code = 0, first = 0, index = 0, len;

	for (len = 1; len <= MAX_BITS; len++) {
		int count = h->count[len];
		code |= bits(s, 1) ^ 1; /* The codes are stored inverted */
		if (code < first + count)
			return h->symbol[index + code - first];
		index += count;
		first = (first + count) << 1;
		code <<= 1;
	}
	s->error = 1;
	return 0;
}

/* Returns the number of bytes written, or a negative number for invalid data */
EXPORT int explode(const uint8_t *in, int inSize, uint8_t *out, int outSize) {
	Huffman literals, lengths, distances;
	Stream s = {in, in + inSize, 0, 0, 0};
	int codedLiterals = bits(&s, 8);
	int dictionaryBits = bits(&s, 8);
	int size = 0;

	if (codedLiterals > 1 || dictionaryBits < 4 || dictionaryBits > 6)
		return -1;
	construct(&literals, literalLengths, sizeof(literalLengths));
	construct(&lengths, lengthLengths, sizeof(lengthLengths));
	construct(&distances, distanceLengths, sizeof(distanceLengths));

	while (size < outSize && !s.error) {
		if (bits(&s, 1)) {
			int symbol = decode(&s, &lengths);
			int len = lengthBase[symbol] + bits(&s, lengthExtra[symbol]);
			int low, distance;
			if (len == END_LENGTH)
				break;
			low = len == 2 ? 2 : dictionaryBits;
			distance = decode(&s, &distances) << low;
			distance += bits(&s, low) + 1;
			if (distance > size)
				return -2;
			for (; len > 0 && size < outSize; len--, size++)
				out[size] = out[size - distance];
		} else {
			out[size++] = codedLiterals ? decode(&s, &literals) : bits(&s, 8);
		}
	}
	return s.error ? -3 : size;
}
