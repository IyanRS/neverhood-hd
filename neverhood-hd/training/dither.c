/* Floyd-Steinberg dithering to a palette, which is how the game's art was reduced to 256 colors */
#include <stdlib.h>
#include <string.h>

#ifdef _WIN32
#define EXPORT __declspec(dllexport)
#else
#define EXPORT
#endif

static int nearest(const float *color, const unsigned char *palette, int count) {
	int i, best = 0;
	float bestDistance = 1e30f;

	for (i = 0; i < count; i++) {
		float r = color[0] - palette[i * 3];
		float g = color[1] - palette[i * 3 + 1];
		float b = color[2] - palette[i * 3 + 2];
		float distance = r * r + g * g + b * b;
		if (distance < bestDistance) {
			bestDistance = distance;
			best = i;
		}
	}
	return best;
}

static void spread(float *work, int width, int height, int x, int y, const float *error, float weight) {
	if (x >= 0 && x < width && y < height) {
		float *color = work + (y * width + x) * 3;
		color[0] += error[0] * weight / 16;
		color[1] += error[1] * weight / 16;
		color[2] += error[2] * weight / 16;
	}
}

/* An amount of 1 is normal dithering, 0 only picks the nearest colors */
EXPORT void dither(const float *image, int width, int height, const unsigned char *palette, int count, float amount, unsigned char *out) {
	float *work = malloc(width * height * 3 * sizeof(float));
	int x, y, c;

	if (!work)
		return;
	memcpy(work, image, width * height * 3 * sizeof(float));
	for (y = 0; y < height; y++)
		for (x = 0; x < width; x++) {
			const float *color = work + (y * width + x) * 3;
			int index = nearest(color, palette, count);
			float error[3];
			for (c = 0; c < 3; c++)
				error[c] = (color[c] - palette[index * 3 + c]) * amount;
			out[y * width + x] = index;
			spread(work, width, height, x + 1, y, error, 7);
			spread(work, width, height, x - 1, y + 1, error, 3);
			spread(work, width, height, x, y + 1, error, 5);
			spread(work, width, height, x + 1, y + 1, error, 1);
		}
	free(work);
}
