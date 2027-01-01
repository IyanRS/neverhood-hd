// main.cpp - the window of the launcher: what is on the clay wall, and what happens when it's clicked.

#include <SDL3/SDL.h>
#include <SDL3/SDL_main.h>

#include <algorithm>
#include <cmath>
#include <fstream>
#include <map>
#include <memory>
#include <sstream>

#include "clay.h"
#include "game.h"
#include "upscaler.h"

namespace fs = std::filesystem;

static const float kWidth = 1024, kHeight = 768;
static const float kTextSize = 17, kSmallTextSize = 12.5f;

// A part of the picture. It's only drawn again when its shapes change
struct Item {
	std::string id; // Empty if it can't be clicked
	Rect area = { 0, 0, 0, 0 };
	std::vector<Shape> shapes;

	Rect bounds() const {
		if (shapes.empty())
			return { 0, 0, 0, 0 };
		Rect all = shapes[0].bounds();
		for (const Shape &shape : shapes) {
			const Rect r = shape.bounds();
			const float right = std::max(all.x + all.w, r.x + r.w), bottom = std::max(all.y + all.h, r.y + r.h);
			all.x = std::min(all.x, r.x);
			all.y = std::min(all.y, r.y);
			all.w = right - all.x;
			all.h = bottom - all.y;
		}
		return all;
	}

	uint64_t hash() const {
		uint64_t h = 14695981039346656037u;
		auto add = [&h](const void *data, size_t size) {
			for (size_t i = 0; i < size; i++)
				h = (h ^ ((const uint8_t *)data)[i]) * 1099511628211u;
		};
		for (const Shape &s : shapes) {
			const float values[] = { (float)s.kind, s.rect.x, s.rect.y, s.rect.w, s.rect.h, s.height, s.radius, s.amount,
				s.color.r, s.color.g, s.color.b, (float)s.segments.size() };
			add(values, sizeof(values));
			if (!s.segments.empty())
				add(s.segments.data(), s.segments.size() * sizeof(Segment));
		}
		return h;
	}
};

static Color blend(Color a, Color b, float t) {
	return { a.r + (b.r - a.r) * t, a.g + (b.g - a.g) * t, a.b + (b.b - a.b) * t };
}

static std::string toSize(uint64_t bytes) {
	char text[32];
	if (bytes >= 100000000)
		SDL_snprintf(text, sizeof(text), "%.1f GB", bytes / 1e9);
	else
		SDL_snprintf(text, sizeof(text), "%.0f MB", std::ceil(bytes / 1e6));
	return text;
}

static std::string toTimeLeft(double seconds) {
	if (seconds < 0)
		return "";
	if (seconds < 60)
		return "less than a minute left";
	const int minutes = (int)std::lround(seconds / 60);
	return minutes < 60 ? "about " + std::to_string(minutes) + " min left" :
		"about " + std::to_string(minutes / 60) + " h " + std::to_string(minutes % 60) + " min left";
}

static std::string shorten(const std::string &text, float size, float width) {
	if (measureText(text, size) <= width)
		return text;
	size_t start = 0;
	while (start < text.size() && measureText("\u2026" + text.substr(start), size) > width)
		for (start++; start < text.size() && ((unsigned char)text[start] & 0xC0) == 0x80;)
			start++;
	return "\u2026" + text.substr(start);
}

static std::string languageName(const std::string &language) { return language == "Spanish" ? "Espa\u00f1ol" : language; }

class Launcher {
public:
	Launcher(const fs::path &folder, const std::string &script);
	~Launcher();

	bool open();
	void run();

private:
	enum Dialog { kNoDialog, kPlayDialog, kDeleteDialog, kMessageDialog };

	struct Choice {
		std::string value, label;
		bool isReady;
	};

	// Building the picture
	void build();
	void buildFindPage();
	void buildMainPage();
	void buildDialog();
	void addText(const std::string &text, float x, float baseline, float size, float amount = 1);
	void addBlock(const std::string &id, const Rect &rect, const std::string &label, float size, Color color, float ground = 0);
	void addSmallBlock(const std::string &id, float x, float y, const std::string &label, Color color);
	void addCheck(const std::string &id, float x, float y, const std::string &label, bool isChecked);
	void addDropdown(const std::string &id, float x, float y, float width, const std::string &value);
	void addList(const std::string &id, float x, float y, float width, const std::vector<Choice> &choices);
	void addProgress();
	void draw();

	// What happens
	void handleEvent(SDL_Event &event);
	void activate(const std::string &id);
	void escape();
	void chooseFolder();
	void setGame(const fs::path &path);
	void setUpscaling(bool isUpscaling);
	void play();
	void checkGame();
	void showMessage(const std::string &title, const std::string &text);
	void saveSettings();
	const Item *itemAt(float x, float y) const;
	bool animate(float seconds);
	void runScript();
	static void SDLCALL folderChosen(void *launcher, const char *const *files, int filter);

	float hover(const std::string &id) { return _hover[id]; }
	float press(const std::string &id) { return _press[id]; }
	std::vector<Choice> textChoices() const;
	std::vector<Choice> voiceChoices() const;

	fs::path _folder;
	Settings _settings;
	GameFiles _game;
	std::unique_ptr<Upscaler> _upscaler;
	UpscaleStatus _status;
	std::vector<std::string> _textLanguages;

	SDL_Window *_window = nullptr;
	SDL_Renderer *_renderer = nullptr;
	SDL_Texture *_texture = nullptr;
	Uint32 _folderEvent = 0;
	ClaySurface _clay;
	Uint64 _resizeAt = 1;
	bool _isRunning = true, _needsPresent = true;

	std::vector<Item> _items;
	std::vector<std::pair<Rect, uint64_t>> _drawn;
	size_t _firstActive = 0; // Items before this one are behind a dialog or a list
	std::map<std::string, float> _hover, _press;
	std::string _hovered, _pressed, _focused;
	float _mouseX = -1000, _mouseY = -1000;

	Dialog _dialog = kNoDialog;
	std::string _openList, _messageTitle, _messageText, _findError;

	SDL_Process *_process = nullptr;
	Uint64 _processStart = 0;

	std::vector<std::string> _script;
	size_t _scriptLine = 0;
	Uint64 _scriptWait = 0;
};

Launcher::Launcher(const fs::path &folder, const std::string &script) : _folder(folder) {
	if (!script.empty()) {
		std::ifstream stream(script);
		for (std::string line; std::getline(stream, line);)
			_script.push_back(line);
	}
	_settings.load(_folder / "launcher.ini");
	_textLanguages = findTextLanguages(_folder / "data");
	if (std::find(_textLanguages.begin(), _textLanguages.end(), _settings.textLanguage) == _textLanguages.end())
		_settings.textLanguage = "English";
	_settings.voiceLanguage = "English"; // The game can't change the voices yet
	_upscaler.reset(new PretendUpscaler(_folder / "hd", _settings.finishedArt, _settings.pretendSeconds));
	_status = _upscaler->status();
	if (!_settings.gameFolder.empty())
		_game = findGame(_settings.gameFolder);
	if (_game.folder.empty())
		_game = findGame(_folder);
	if (!_game.folder.empty() && _settings.isUpscaling)
		_upscaler->start();
}

Launcher::~Launcher() {
	if (_process)
		SDL_DestroyProcess(_process);
	SDL_DestroyTexture(_texture);
	SDL_DestroyRenderer(_renderer);
	SDL_DestroyWindow(_window);
}

bool Launcher::open() {
	float scale = 1;
	SDL_Rect screen;
	if (SDL_GetDisplayUsableBounds(SDL_GetPrimaryDisplay(), &screen))
		scale = std::clamp(std::min(screen.w / kWidth, screen.h / kHeight) * 0.75f, 0.6f, 2.0f);
	_window = SDL_CreateWindow("The Neverhood HD", (int)(kWidth * scale), (int)(kHeight * scale), SDL_WINDOW_RESIZABLE | SDL_WINDOW_HIGH_PIXEL_DENSITY);
	_renderer = _window ? SDL_CreateRenderer(_window, nullptr) : nullptr;
	if (!_renderer)
		return false;
	SDL_SetWindowMinimumSize(_window, 512, 384);
	SDL_SetRenderVSync(_renderer, 1);
	_folderEvent = SDL_RegisterEvents(1);
	return true;
}

// ---- Building the picture

void Launcher::addText(const std::string &text, float x, float baseline, float size, float amount) {
	Item item;
	Shape letters = makeText(text, x, baseline, size);
	letters.amount = amount;
	Shape calm;
	calm.kind = kShapeCalm;
	calm.rect = { letters.rect.x, letters.rect.y + size * 0.2f, letters.rect.w, size * 1.5f };
	item.shapes = { calm, letters };
	_items.push_back(item);
}

// A block which sits loosely in a hole. The ground is the height around it
void Launcher::addBlock(const std::string &id, const Rect &rect, const std::string &label, float size, Color color, float ground) {
	Item item;
	item.id = id;
	item.area = rect.grown(5);
	const float down = press(id), light = hover(id);
	Shape hole;
	hole.kind = kShapeHole;
	hole.rect = rect.grown(3.8f);
	hole.height = ground - 11;
	hole.radius = 9;
	hole.color = blend(color, kDarkColor, 0.28f);
	Shape block;
	block.kind = kShapeBlock;
	block.rect = rect;
	block.height = ground + 7 - 11 * down;
	block.radius = 9;
	block.color = blend(color, { 1, 0.93f, 0.8f }, light * 0.38f);
	item.shapes = { hole, block };
	if (!label.empty())
		item.shapes.push_back(makeText(label, rect.x + (rect.w - measureText(label, size)) / 2, rect.y + (rect.h + size) / 2, size));
	_items.push_back(item);
}

// Like in the game's menus: a small empty block with the text beside it
void Launcher::addSmallBlock(const std::string &id, float x, float y, const std::string &label, Color color) {
	addText(label, x + 72, y + 24, kTextSize);
	addBlock(id, { x, y, 50, 30 }, "", 0, color);
	_items.back().area.w = 77 + measureText(label, kTextSize);
}

void Launcher::addCheck(const std::string &id, float x, float y, const std::string &label, bool isChecked) {
	addText(label, x + 52, y + 25, kTextSize);
	Item item;
	item.id = id;
	item.area = { x - 5, y - 5, 62 + measureText(label, kTextSize), 42 };
	Shape hole;
	hole.kind = kShapeHole;
	hole.rect = { x, y, 32, 32 };
	hole.height = -10 - 3 * press(id);
	hole.radius = 8;
	hole.color = blend(blend(kWallColor, kDarkColor, 0.5f), kWallColor, hover(id) * 0.6f);
	item.shapes.push_back(hole);
	if (isChecked) {
		Shape mark;
		mark.kind = kShapeLines;
		mark.radius = 4.6f;
		mark.height = -4 - 3 * press(id);
		mark.color = blend(kGreenColor, { 1, 1, 0.8f }, hover(id) * 0.25f);
		mark.segments = { { x + 6, y + 15, x + 14, y + 24 }, { x + 14, y + 24, x + 31, y - 1 } };
		mark.rect = { x, y - 6, 40, 40 };
		item.shapes.push_back(mark);
	}
	_items.push_back(item);
}

void Launcher::addDropdown(const std::string &id, float x, float y, float width, const std::string &value) {
	addBlock(id, { x, y, width, 40 }, "", 0, kWallColor);
	Item &item = _items.back();
	item.shapes.push_back(makeText(value, x + 18, y + 20 + kTextSize / 2, kTextSize));
	Shape arrow;
	arrow.kind = kShapeTriangle;
	arrow.rect = { x + width - 42, y + 12, 26, 18 };
	arrow.radius = 3;
	arrow.height = 13 - 11 * press(id);
	arrow.color = blend(kSandColor, { 1, 0.95f, 0.8f }, hover(id) * 0.4f);
	item.shapes.push_back(arrow);
}

void Launcher::addList(const std::string &id, float x, float y, float width, const std::vector<Choice> &choices) {
	_firstActive = _items.size();
	const float rowHeight = 38;
	Item slab;
	slab.id = "list";
	slab.area = { x, y, width, rowHeight * choices.size() + 12 };
	Shape shape;
	shape.kind = kShapeBlock;
	shape.rect = slab.area;
	shape.height = 20;
	shape.radius = 10;
	shape.color = kSandColor;
	slab.shapes = { shape };
	_items.push_back(slab);
	for (size_t i = 0; i < choices.size(); i++) {
		Item row;
		const std::string rowId = id + ":" + choices[i].value;
		const Rect rect = { x + 7, y + 6 + rowHeight * i, width - 14, rowHeight };
		if (choices[i].isReady) {
			row.id = rowId;
			row.area = rect;
			Shape light;
			light.kind = kShapeBlock;
			light.rect = rect;
			light.height = 20 + 3 * hover(rowId);
			light.radius = 8;
			light.color = blend(kSandColor, { 1, 0.95f, 0.8f }, hover(rowId) * 0.5f);
			if (hover(rowId) > 0)
				row.shapes.push_back(light);
		}
		Shape letters = makeText(choices[i].label, rect.x + 11, rect.y + (rowHeight + kTextSize) / 2, kTextSize);
		letters.amount = choices[i].isReady ? 1 : 0.4f;
		row.shapes.push_back(letters);
		_items.push_back(row);
	}
}

void Launcher::addProgress() {
	const Rect well = { 96, 316, 832, 34 };
	Item item;
	Shape hole;
	hole.kind = kShapeHole;
	hole.rect = well;
	hole.radius = 16;
	hole.height = -16;
	hole.color = kDarkColor;
	Shape rim;
	rim.kind = kShapeRim;
	rim.rect = well.grown(7);
	rim.radius = 8;
	rim.color = kWallColor;
	item.shapes = { hole, rim };
	if (_status.part > 0) {
		Shape roll;
		roll.kind = kShapeRoll;
		roll.radius = 13;
		roll.rect = { well.x + 3, well.y, std::max(std::round(_status.part * (well.w - 6) * 2) / 2, 28.0f), well.h };
		roll.height = -14;
		roll.color = _status.state == UpscaleStatus::kFailed ? kRedColor : _status.state == UpscaleStatus::kDone ? kGreenColor : kSandColor;
		item.shapes.push_back(roll);
	}
	_items.push_back(item);

	std::string text, right;
	if (_status.state == UpscaleStatus::kFailed) {
		text = "It stopped. " + _status.error;
	} else if (_status.state == UpscaleStatus::kDone) {
		text = "Everything is upscaled";
		right = toSize(_status.bytes);
	} else if (_status.state == UpscaleStatus::kDeleting) {
		text = "Deleting\u2026";
	} else {
		const bool isPictures = _status.pictures < _status.allPictures;
		text = isPictures ? "Upscaling pictures: " + std::to_string(_status.pictures) + " of " + std::to_string(_status.allPictures) :
			"Upscaling videos: " + std::to_string(_status.videos) + " of " + std::to_string(_status.allVideos);
		right = toTimeLeft(_status.secondsLeft);
	}
	addText(shorten(text, kSmallTextSize, 820), 100, 390, kSmallTextSize);
	if (!right.empty())
		addText(right, 926 - measureText(right, kSmallTextSize), 390, kSmallTextSize);
}

void Launcher::buildFindPage() {
	const std::string title = "Where is your game?";
	addText(title, (kWidth - measureText(title, 27)) / 2, 282, 27);
	float y = 338;
	for (const std::string &line : wrapText("You need your own copy of The Neverhood. Choose the folder with its files (hd.blb, a.blb and so on), "
			"or drop it on this window.", kTextSize, 740)) {
		addText(line, (kWidth - measureText(line, kTextSize)) / 2, y, kTextSize);
		y += 36;
	}
	addBlock("choose", { kWidth / 2 - 160, 440, 320, 66 }, "Choose folder", 25, kSandColor);
	y = 562;
	for (const std::string &line : wrapText(_findError, kSmallTextSize, 760)) {
		addText(line, (kWidth - measureText(line, kSmallTextSize)) / 2, y, kSmallTextSize);
		y += 28;
	}
}

std::vector<Launcher::Choice> Launcher::textChoices() const {
	std::vector<Choice> choices;
	for (const std::string &language : _textLanguages)
		choices.push_back({ language, languageName(language), true });
	return choices;
}

std::vector<Launcher::Choice> Launcher::voiceChoices() const {
	return { { "English", "English", true }, { "Spanish", languageName("Spanish") + " (not ready)", false } };
}

void Launcher::buildMainPage() {
	const std::string where = _game.version + " version" + (_game.isTested ? "" : ", not tested") + ": ";
	const float whereWidth = measureText(where + " ", kSmallTextSize);
	addText(where + " " + shorten(toText(_game.folder), kSmallTextSize, 620 - whereWidth), 98, 216, kSmallTextSize);
	addSmallBlock("choose", 776, 194, "Change", kWallColor);

	addCheck("upscale", 92, 256, "Upscale the graphics", _settings.isUpscaling);
	if (_settings.isUpscaling) {
		addProgress();
	} else if (_status.state == UpscaleStatus::kDeleting) {
		addText("Deleting\u2026", 100, 338, kTextSize);
	} else {
		if (_status.hasFiles())
			addSmallBlock("delete", 96, 314, "Delete upscaled assets (" + toSize(_status.bytes) + ")", kRedColor);
		const std::string text = _status.state == UpscaleStatus::kFailed ? _status.error :
			_status.hasFiles() ? "The game shows the original graphics. The upscaled ones are kept until you delete them." :
			"The game shows the original graphics.";
		addText(shorten(text, kSmallTextSize, 820), 100, 390, kSmallTextSize);
	}

	addText("Text", 98, 466, kTextSize);
	addDropdown("text", 210, 437, 320, languageName(_settings.textLanguage));
	addCheck("subtitles", 590, 441, "Subtitles", _settings.hasSubtitles);
	addText("Voices", 98, 530, kTextSize);
	addDropdown("voices", 210, 501, 320, languageName(_settings.voiceLanguage));
	addCheck("fullscreen", 590, 505, "Full screen", _settings.isFullscreen);

	addSmallBlock("quit", 96, 660, "Quit", kWallColor);
	addBlock("play", { 372, 618, 280, 92 }, "Play", 42, kSandColor);

	if (_openList == "text")
		addList("text", 210, 484, 320, textChoices());
	else if (_openList == "voices")
		addList("voices", 210, 548, 320, voiceChoices());
}

void Launcher::buildDialog() {
	std::string title, text, yes, no;
	Color yesColor = kSandColor;
	if (_dialog == kPlayDialog) {
		title = "Not everything is upscaled yet";
		text = std::to_string(_status.pictures) + " of " + std::to_string(_status.allPictures) + " pictures and " + std::to_string(_status.videos) +
			" of " + std::to_string(_status.allVideos) + " videos are ready. You can already play: the rest goes on in the background, and "
			"until then you will see the original graphics in some places.";
		yes = "Play now";
		no = "Wait";
	} else if (_dialog == kDeleteDialog) {
		title = "Delete the upscaled assets?";
		text = "This frees " + toSize(_status.bytes) + ". Your game and your saved games stay. To get the assets back, they have to be upscaled again.";
		yes = "Delete";
		no = "Keep";
		yesColor = kRedColor;
	} else {
		title = _messageTitle;
		text = _messageText;
		no = "OK";
	}

	const std::vector<std::string> lines = wrapText(text, kTextSize, 620);
	const float height = 190 + lines.size() * 34.0f;
	const Rect slab = { 152, (kHeight - height) / 2, 720, height };
	Item dim;
	Shape shade;
	shade.kind = kShapeDim;
	shade.rect = _clay.visibleArea();
	shade.amount = 0.42f;
	dim.shapes = { shade };
	_items.push_back(dim);
	_firstActive = _items.size();
	Item back;
	back.id = "dialog";
	back.area = slab;
	Shape block;
	block.kind = kShapeBlock;
	block.rect = slab;
	block.height = 22;
	block.radius = 20;
	block.color = kWallColor;
	back.shapes = { block, makeText(title, slab.x + 48, slab.y + 62, 24) };
	float y = slab.y + 106;
	for (const std::string &line : lines) {
		back.shapes.push_back(makeText(line, slab.x + 48, y, kTextSize));
		y += 34;
	}
	_items.push_back(back);
	const float buttonY = slab.y + slab.h - 78;
	addBlock("no", { slab.x + slab.w - 218, buttonY, 170, 46 }, no, 20, kSandColor, 22);
	if (!yes.empty())
		addBlock("yes", { slab.x + slab.w - 416, buttonY, 170, 46 }, yes, 20, yesColor, 22);
}

void Launcher::build() {
	_items.clear();
	_firstActive = 0;
	Item title;
	const std::string name = "The Neverhood HD";
	const float size = 58;
	Shape letters = makeText(name, (kWidth - measureText(name, size)) / 2, 132, size, 1.3f);
	letters.radius = 6;
	Shape calm;
	calm.kind = kShapeCalm;
	calm.rect = letters.rect;
	calm.amount = 0.6f;
	title.shapes = { calm, letters };
	_items.push_back(title);
	if (_game.folder.empty())
		buildFindPage();
	else
		buildMainPage();
	if (_dialog != kNoDialog)
		buildDialog();
}

void Launcher::draw() {
	const Uint64 now = SDL_GetTicks();
	if (_resizeAt && now >= _resizeAt) {
		int width, height;
		SDL_GetCurrentRenderOutputSize(_renderer, &width, &height);
		_resizeAt = 0;
		if (width > 0 && height > 0 && (width != _clay.width() || height != _clay.height())) {
			_clay.resize(width, height, kWidth, kHeight);
			SDL_DestroyTexture(_texture);
			_texture = SDL_CreateTexture(_renderer, SDL_PIXELFORMAT_ARGB8888, SDL_TEXTUREACCESS_STREAMING, width, height);
			_drawn.clear();
			build();
		}
	}
	if (!_texture)
		return;

	std::vector<std::pair<Rect, uint64_t>> current;
	std::vector<const Shape *> shapes;
	for (const Item &item : _items) {
		current.push_back({ item.bounds(), item.hash() });
		for (const Shape &shape : item.shapes)
			shapes.push_back(&shape);
	}
	std::vector<Rect> changed;
	if (_drawn.empty()) {
		changed.push_back(_clay.visibleArea());
	} else {
		for (size_t i = 0; i < std::max(current.size(), _drawn.size()); i++) {
			if (i < current.size() && i < _drawn.size() && current[i].second == _drawn[i].second)
				continue;
			// Shadows reach a bit further than the shapes
			if (i < current.size())
				changed.push_back(current[i].first.grown(30));
			if (i < _drawn.size())
				changed.push_back(_drawn[i].first.grown(30));
		}
		for (size_t i = 0; i < changed.size(); i++) { // Draw places which overlap only once
			for (size_t j = i + 1; j < changed.size(); j++) {
				if (!changed[i].intersects(changed[j]))
					continue;
				Rect &a = changed[i], b = changed[j];
				const float right = std::max(a.x + a.w, b.x + b.w), bottom = std::max(a.y + a.h, b.y + b.h);
				a.x = std::min(a.x, b.x);
				a.y = std::min(a.y, b.y);
				a.w = right - a.x;
				a.h = bottom - a.y;
				changed.erase(changed.begin() + j);
				j = i; // The larger place can overlap others now
			}
		}
	}
	for (const Rect &area : changed) {
		_clay.draw(area, shapes);
		int x1, y1, x2, y2;
		_clay.toPixels(area, x1, y1, x2, y2);
		const SDL_Rect rect = { x1, y1, x2 - x1, y2 - y1 };
		if (rect.w && rect.h)
			SDL_UpdateTexture(_texture, &rect, _clay.pixels() + (size_t)y1 * _clay.width() + x1, _clay.width() * 4);
	}
	_drawn = current;
	if (!changed.empty() || _needsPresent || _resizeAt) {
		SDL_RenderClear(_renderer);
		SDL_RenderTexture(_renderer, _texture, nullptr, nullptr);
		SDL_RenderPresent(_renderer);
		_needsPresent = false;
	}
}

// ---- What happens

void SDLCALL Launcher::folderChosen(void *launcher, const char *const *files, int) {
	// This can be another thread
	SDL_Event event = {};
	event.type = ((Launcher *)launcher)->_folderEvent;
	event.user.code = files ? 0 : 1;
	if (!files)
		event.user.data1 = SDL_strdup(SDL_GetError());
	else if (files[0])
		event.user.data1 = SDL_strdup(files[0]);
	else
		return; // Canceled
	SDL_PushEvent(&event);
}

void Launcher::chooseFolder() {
	const std::string start = toText(_game.folder.empty() ? _folder : _game.folder);
	SDL_ShowOpenFolderDialog(folderChosen, this, _window, start.c_str(), false);
}

void Launcher::setGame(const fs::path &path) {
	const GameFiles game = findGame(path);
	if (game.folder.empty()) {
		const std::string error = isDiscImage(path) ? "This is a disc image or an archive. Open or unpack it first, and choose the folder with the files." :
			"The game isn't in " + toText(path) + ". It needs the files a.blb, c.blb, hd.blb, i.blb, s.blb and t.blb.";
		if (_game.folder.empty())
			_findError = error;
		else
			showMessage("The game isn't there", error);
		return;
	}
	_game = game;
	_findError.clear();
	_settings.gameFolder = game.folder;
	saveSettings();
	if (_settings.isUpscaling)
		_upscaler->start();
}

void Launcher::setUpscaling(bool isUpscaling) {
	_settings.isUpscaling = isUpscaling;
	if (isUpscaling)
		_upscaler->start();
	else
		_upscaler->pause();
	saveSettings();
}

void Launcher::saveSettings() {
	if (!_settings.save(_folder / "launcher.ini"))
		showMessage("The settings can't be saved", "The launcher can't write to " + toText(_folder) + ".");
}

void Launcher::showMessage(const std::string &title, const std::string &text) {
	_dialog = kMessageDialog;
	_messageTitle = title;
	_messageText = text;
}

void Launcher::play() {
	_dialog = kNoDialog;
	std::string error;
	_process = startGame(_folder, _settings, _game, error);
	if (!_process) {
		showMessage("The game can't start", error);
		return;
	}
	_processStart = SDL_GetTicks();
	SDL_HideWindow(_window); // The upscaler goes on meanwhile
}

void Launcher::checkGame() {
	int code = 0;
	if (!_process || !SDL_WaitProcess(_process, false, &code))
		return;
	SDL_DestroyProcess(_process);
	_process = nullptr;
	if (code != 0)
		showMessage("The game ended with an error", "You can find out more in " + toText(_folder / "log.txt") + ".");
	SDL_ShowWindow(_window);
	SDL_RaiseWindow(_window);
	_needsPresent = true;
}

void Launcher::activate(const std::string &id) {
	const size_t split = id.find(':');
	if (split != std::string::npos) {
		const std::string value = id.substr(split + 1);
		_openList.clear();
		if (id.compare(0, split, "text") == 0) {
			if (value != _settings.textLanguage) // Somebody who wants another language than the voices needs subtitles
				_settings.hasSubtitles = value != _settings.voiceLanguage;
			_settings.textLanguage = value;
		} else {
			_settings.voiceLanguage = value;
		}
		saveSettings();
	} else if (id == "choose") {
		chooseFolder();
	} else if (id == "upscale") {
		setUpscaling(!_settings.isUpscaling);
	} else if (id == "subtitles") {
		_settings.hasSubtitles = !_settings.hasSubtitles;
		saveSettings();
	} else if (id == "fullscreen") {
		_settings.isFullscreen = !_settings.isFullscreen;
		saveSettings();
	} else if (id == "text" || id == "voices") {
		_openList = id;
	} else if (id == "delete") {
		_dialog = kDeleteDialog;
	} else if (id == "quit") {
		_isRunning = false;
	} else if (id == "play") {
		if (_settings.isUpscaling && _status.state != UpscaleStatus::kDone)
			_dialog = kPlayDialog;
		else
			play();
	} else if (id == "no") {
		_dialog = kNoDialog;
	} else if (id == "yes") {
		if (_dialog == kPlayDialog) {
			play();
		} else {
			_dialog = kNoDialog;
			_upscaler->deleteAll();
		}
	}
	_focused.clear();
}

void Launcher::escape() {
	if (_dialog != kNoDialog)
		_dialog = kNoDialog;
	else
		_openList.clear();
	_focused.clear();
}

const Item *Launcher::itemAt(float x, float y) const {
	for (size_t i = _items.size(); i-- > _firstActive;)
		if (!_items[i].id.empty() && _items[i].area.contains(x, y))
			return &_items[i];
	return nullptr;
}

void Launcher::handleEvent(SDL_Event &event) {
	if (event.type == _folderEvent) {
		const std::string text = event.user.data1 ? (const char *)event.user.data1 : "";
		SDL_free(event.user.data1);
		if (event.user.code)
			showMessage("The folder window didn't open", "You can drop the folder of the game on this window instead. " + text);
		else
			setGame(toPath(text));
		return;
	}
	switch (event.type) {
	case SDL_EVENT_QUIT:
		_isRunning = false;
		break;
	case SDL_EVENT_WINDOW_PIXEL_SIZE_CHANGED:
		_resizeAt = SDL_GetTicks() + 120; // The old picture is stretched until then
		break;
	case SDL_EVENT_WINDOW_EXPOSED:
	case SDL_EVENT_WINDOW_SHOWN:
		_needsPresent = true;
		break;
	case SDL_EVENT_WINDOW_MOUSE_LEAVE:
		_mouseX = _mouseY = -1000;
		break;
	case SDL_EVENT_MOUSE_MOTION:
	case SDL_EVENT_MOUSE_BUTTON_DOWN:
	case SDL_EVENT_MOUSE_BUTTON_UP: {
		SDL_ConvertEventToRenderCoordinates(_renderer, &event);
		const bool isMotion = event.type == SDL_EVENT_MOUSE_MOTION;
		_mouseX = isMotion ? event.motion.x : event.button.x;
		_mouseY = isMotion ? event.motion.y : event.button.y;
		_clay.toLayout(_mouseX, _mouseY);
		if (isMotion) {
			_focused.clear();
			break;
		}
		if (event.button.button != SDL_BUTTON_LEFT)
			break;
		const Item *item = itemAt(_mouseX, _mouseY);
		if (event.type == SDL_EVENT_MOUSE_BUTTON_DOWN) {
			if (item)
				_pressed = item->id;
			else
				_openList.clear();
		} else {
			const std::string id = item && item->id == _pressed ? item->id : "";
			_pressed.clear();
			if (!id.empty())
				activate(id);
		}
		break;
	}
	case SDL_EVENT_KEY_DOWN:
		if (event.key.key == SDLK_ESCAPE) {
			escape();
		} else if (event.key.key == SDLK_TAB) {
			std::vector<std::string> ids;
			for (size_t i = _firstActive; i < _items.size(); i++)
				if (!_items[i].id.empty() && _items[i].id != "dialog" && _items[i].id != "list")
					ids.push_back(_items[i].id);
			if (ids.empty())
				break;
			const size_t at = std::find(ids.begin(), ids.end(), _focused) - ids.begin();
			const bool isBack = event.key.mod & SDL_KMOD_SHIFT;
			_focused = at == ids.size() ? (isBack ? ids.back() : ids.front()) : ids[(at + (isBack ? ids.size() - 1 : 1)) % ids.size()];
		} else if ((event.key.key == SDLK_RETURN || event.key.key == SDLK_SPACE) && !_focused.empty() && !event.key.repeat) {
			activate(std::string(_focused));
		}
		break;
	case SDL_EVENT_DROP_FILE:
		if (_dialog == kNoDialog && event.drop.data)
			setGame(toPath(event.drop.data));
		break;
	default:
		break;
	}
}

// Returns whether something still moves
bool Launcher::animate(float seconds) {
	const Item *item = itemAt(_mouseX, _mouseY);
	_hovered = item ? item->id : "";
	bool isMoving = false;
	auto follow = [&](float &value, bool isOn, float speed) {
		const float target = isOn ? 1.0f : 0.0f;
		if (value == target)
			return;
		value = value < target ? std::min(value + seconds * speed, target) : std::max(value - seconds * speed, target);
		isMoving = true;
	};
	for (const Item &each : _items) {
		if (each.id.empty())
			continue;
		follow(_hover[each.id], each.id == _hovered || each.id == _focused, 8);
		follow(_press[each.id], each.id == _pressed && each.id == _hovered, 14);
	}
	return isMoving;
}

// Plays the steps of a file, to test the launcher without anybody at the mouse
void Launcher::runScript() {
	while (_scriptLine < _script.size() && SDL_GetTicks() >= _scriptWait) {
		std::istringstream line(_script[_scriptLine++]);
		std::string command, text;
		line >> command;
		if (command == "wait") {
			int milliseconds = 0;
			line >> milliseconds;
			_scriptWait = SDL_GetTicks() + milliseconds;
		} else if (command == "move") {
			line >> _mouseX >> _mouseY;
		} else if (command == "down") {
			const Item *item = itemAt(_mouseX, _mouseY);
			_pressed = item ? item->id : "";
		} else if (command == "click") {
			line >> _mouseX >> _mouseY;
			const Item *item = itemAt(_mouseX, _mouseY);
			SDL_Log("click %g %g: %s", _mouseX, _mouseY, item ? item->id.c_str() : "nothing");
			if (item)
				activate(std::string(item->id));
			else
				_openList.clear();
			_pressed.clear();
			_scriptWait = SDL_GetTicks() + 300;
		} else if (command == "key") {
			line >> text;
			SDL_Event event = {};
			event.type = SDL_EVENT_KEY_DOWN;
			event.key.key = SDL_GetKeyFromName(text.c_str());
			handleEvent(event);
		} else if (command == "choose") {
			std::getline(line >> std::ws, text);
			setGame(toPath(text));
		} else if (command == "size") {
			int width, height;
			line >> width >> height;
			SDL_SetWindowSize(_window, width, height);
			_resizeAt = SDL_GetTicks();
			_scriptWait = SDL_GetTicks() + 300;
		} else if (command == "picture") {
			line >> text;
			SDL_Surface *surface = SDL_CreateSurfaceFrom(_clay.width(), _clay.height(), SDL_PIXELFORMAT_XRGB8888, (void *)_clay.pixels(), _clay.width() * 4);
			SDL_SavePNG(surface, text.c_str());
			SDL_DestroySurface(surface);
		} else if (command == "quit") {
			_isRunning = false;
		}
		build();
	}
}

void Launcher::run() {
	Uint64 last = SDL_GetTicks();
	bool isMoving = true;
	while (_isRunning) {
		SDL_Event event;
		const int wait = _process ? 250 : isMoving ? 8 : 60;
		if (SDL_WaitEventTimeout(&event, wait)) {
			do {
				handleEvent(event);
				build();
			} while (SDL_PollEvent(&event));
		}
		if (!_script.empty())
			runScript();
		checkGame();
		_status = _upscaler->status();
		const Uint64 now = SDL_GetTicks();
		isMoving = animate(std::min((now - last) / 1000.0f, 0.05f)) || _resizeAt;
		last = now;
		if (_process)
			continue;
		build();
		draw();
	}
}

// Next to the program if possible, so everything can be deleted together
static fs::path findFolder() {
	const char *base = SDL_GetBasePath();
	const fs::path folder = toPath(base ? base : ".");
	const fs::path test = folder / "launcher-test.tmp";
	const bool isWritable = (bool)std::ofstream(test);
	std::error_code error;
	fs::remove(test, error);
	if (isWritable)
		return folder.has_filename() ? folder : folder.parent_path();
	char *preferred = SDL_GetPrefPath(nullptr, "Neverhood HD");
	const fs::path result = preferred ? toPath(preferred).parent_path() : folder;
	SDL_free(preferred);
	return result;
}

int main(int argc, char **argv) {
	fs::path folder;
	std::string script;
	for (int i = 1; i + 1 < argc; i += 2) {
		if (SDL_strcmp(argv[i], "--folder") == 0)
			folder = fs::absolute(toPath(argv[i + 1]));
		else if (SDL_strcmp(argv[i], "--script") == 0)
			script = argv[i + 1];
	}
	if (!SDL_Init(SDL_INIT_VIDEO)) {
		SDL_ShowSimpleMessageBox(SDL_MESSAGEBOX_ERROR, "The Neverhood HD", SDL_GetError(), nullptr);
		return 1;
	}
	int result = 0;
	{
		Launcher launcher(folder.empty() ? findFolder() : folder, script);
		if (launcher.open()) {
			launcher.run();
		} else {
			SDL_ShowSimpleMessageBox(SDL_MESSAGEBOX_ERROR, "The Neverhood HD", SDL_GetError(), nullptr);
			result = 1;
		}
	}
	SDL_Quit();
	return result;
}
