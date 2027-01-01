#include "game.h"

#include <algorithm>
#include <cctype>
#include <fstream>

namespace fs = std::filesystem;

// hd.blb has a different size in every version
static const struct {
	uint64_t size;
	const char *version;
	const char *language;
	bool isTested;
} kVersions[] = {
	{ 4279716, "English", "en", true },
	{ 4248635, "Russian (Dyadyushka Risech)", "ru", false },
	{ 4425816, "Russian (Fargus)", "ru", false },
	{ 4540208, "Russian (Stream)", "ru", false },
	{ 4308928, "Japanese", "jp", false }
};

std::string toText(const fs::path &path) {
	const auto text = path.u8string();
	return std::string(text.begin(), text.end());
}

fs::path toPath(const std::string &text) { return fs::u8path(text); }

static std::string lower(std::string text) {
	std::transform(text.begin(), text.end(), text.begin(), [](unsigned char c) { return (char)std::tolower(c); });
	return text;
}

void Settings::load(const fs::path &file) {
	std::ifstream stream(file);
	std::string line;
	while (std::getline(stream, line)) {
		const size_t split = line.find('=');
		if (split == std::string::npos)
			continue;
		const std::string key = line.substr(0, split), value = line.substr(split + 1);
		if (key == "game")
			gameFolder = toPath(value);
		else if (key == "upscale")
			isUpscaling = value == "true";
		else if (key == "text")
			textLanguage = value;
		else if (key == "voices")
			voiceLanguage = value;
		else if (key == "subtitles")
			hasSubtitles = value == "true";
		else if (key == "fullscreen")
			isFullscreen = value == "true";
		else if (key == "program")
			program = toPath(value);
		else if (key == "finished_art")
			finishedArt = toPath(value);
		else if (key == "pretend_seconds")
			pretendSeconds = std::max(std::atof(value.c_str()), 1.0);
	}
}

bool Settings::save(const fs::path &file) const {
	std::ofstream stream(file, std::ios::trunc);
	stream << std::boolalpha << "game=" << toText(gameFolder) << "\nupscale=" << isUpscaling << "\ntext=" << textLanguage <<
		"\nvoices=" << voiceLanguage << "\nsubtitles=" << hasSubtitles << "\nfullscreen=" << isFullscreen << "\n";
	if (!program.empty())
		stream << "program=" << toText(program) << "\n";
	if (!finishedArt.empty())
		stream << "finished_art=" << toText(finishedArt) << "\npretend_seconds=" << pretendSeconds << "\n";
	return (bool)stream.flush();
}

static GameFiles checkFolder(const fs::path &folder) {
	GameFiles game;
	std::error_code error;
	std::vector<std::string> names;
	uint64_t size = 0;
	for (fs::directory_iterator it(folder, error), end; !error && it != end; it.increment(error)) {
		const std::string name = lower(toText(it->path().filename()));
		names.push_back(name);
		std::error_code sizeError;
		if (name == "hd.blb")
			size = fs::file_size(it->path(), sizeError);
	}
	// The Japanese version has no m.blb
	for (const char *name : { "a.blb", "c.blb", "hd.blb", "i.blb", "s.blb", "t.blb" })
		if (std::find(names.begin(), names.end(), name) == names.end())
			return game;
	game.folder = folder;
	game.version = "Unknown";
	game.language = "en";
	for (const auto &version : kVersions) {
		if (version.size == size) {
			game.version = version.version;
			game.language = version.language;
			game.isTested = version.isTested;
		}
	}
	return game;
}

static GameFiles search(const fs::path &folder, int depth, int &foldersLeft) {
	GameFiles game = checkFolder(folder);
	if (!game.folder.empty() || depth == 0)
		return game;
	std::error_code error;
	std::vector<fs::path> folders;
	for (fs::directory_iterator it(folder, error), end; !error && it != end; it.increment(error)) {
		std::error_code typeError;
		if (it->is_directory(typeError) && toText(it->path().filename())[0] != '.')
			folders.push_back(it->path());
	}
	std::sort(folders.begin(), folders.end());
	for (const fs::path &inner : folders) {
		if (--foldersLeft < 0)
			break;
		game = search(inner, depth - 1, foldersLeft);
		if (!game.folder.empty())
			return game;
	}
	return GameFiles();
}

GameFiles findGame(const fs::path &path) {
	std::error_code error;
	int foldersLeft = 500; // Somebody could pick their whole drive
	const fs::path folder = fs::is_directory(path, error) ? path : path.parent_path();
	return folder.empty() ? GameFiles() : search(folder, 3, foldersLeft);
}

bool isDiscImage(const fs::path &path) {
	const std::string ending = lower(toText(path.extension()));
	for (const char *known : { ".iso", ".bin", ".cue", ".img", ".mdf", ".nrg", ".zip", ".rar", ".7z" })
		if (ending == known)
			return true;
	return false;
}

std::vector<std::string> findTextLanguages(const fs::path &dataFolder) {
	std::vector<std::string> languages;
	std::error_code error;
	for (fs::directory_iterator it(dataFolder, error), end; !error && it != end; it.increment(error)) {
		const std::string name = toText(it->path().stem());
		const bool isForHd = name.size() > 3 && name.compare(name.size() - 3, 3, "-hd") == 0;
		if (it->path().extension() == ".nhc" && name != "English" && !isForHd)
			languages.push_back(name);
	}
	std::sort(languages.begin(), languages.end());
	languages.insert(languages.begin(), "English");
	return languages;
}

SDL_Process *startGame(const fs::path &folder, const Settings &settings, const GameFiles &game, std::string &error) {
	std::error_code ignored;
	const fs::path data = folder / "data", art = folder / "hd", config = folder / "game.ini";
#ifdef _WIN32
	const fs::path program = settings.program.empty() ? folder / "neverhood-hd.exe" : settings.program;
#else
	const fs::path program = settings.program.empty() ? folder / "neverhood-hd" : settings.program;
#endif
	if (!fs::exists(program, ignored)) {
		error = "The game program is missing: " + toText(program);
		return nullptr;
	}
	fs::create_directories(folder / "saves", ignored);
	// The index is there as soon as there are pictures. What is missing is shown in its original form
	const bool isHd = settings.isUpscaling && fs::exists(art / "index.txt", ignored);
	std::string translation = settings.textLanguage;
	if (isHd && fs::exists(data / toPath(translation + "-hd.nhc"), ignored))
		translation += "-hd";

	std::ofstream stream(config, std::ios::trunc);
	// audio_buffer_size: sound prepared ahead (4096 = 93 ms), so it doesn't break up when the computer is busy
	stream << std::boolalpha << "[scummvm]\ngui_theme=builtin\nfiltering=true\naudio_buffer_size=4096\nfullscreen=" << settings.isFullscreen << "\n";
	if (isHd) // The HD picture is 4 times larger, so ScummVM's console and menus have to be too
		stream << "gui_scale=400\n";
	stream << "[neverhood]\ngameid=neverhood\nengineid=neverhood\nplatform=windows\nlanguage=" << game.language <<
		"\npath=" << toText(game.folder) << "\nextrapath=" << toText(data) << "\nsavepath=" << toText(folder / "saves") << "\n";
	if (isHd)
		stream << "hd_art=" << toText(art) << "\n";
	if (fs::exists(data / toPath(translation + ".nhc"), ignored))
		stream << "nhc_file=" << translation << "\nsubtitles=" << settings.hasSubtitles << "\n";
	if (!stream.flush()) {
		error = "Could not write " + toText(config);
		return nullptr;
	}
	stream.close();

	const std::string programText = toText(program), configText = toText(config), folderText = toText(folder);
	std::vector<const char *> arguments = { programText.c_str(), "-c", configText.c_str() };
	if (!settings.isFullscreen)
		arguments.push_back("--window-size=1280,960");
	arguments.push_back("neverhood");
	arguments.push_back(nullptr);
	SDL_IOStream *log = SDL_IOFromFile(toText(folder / "log.txt").c_str(), "w");
	const SDL_PropertiesID properties = SDL_CreateProperties();
	SDL_SetPointerProperty(properties, SDL_PROP_PROCESS_CREATE_ARGS_POINTER, (void *)arguments.data());
	SDL_SetStringProperty(properties, SDL_PROP_PROCESS_CREATE_WORKING_DIRECTORY_STRING, folderText.c_str());
	if (log) {
		SDL_SetNumberProperty(properties, SDL_PROP_PROCESS_CREATE_STDOUT_NUMBER, SDL_PROCESS_STDIO_REDIRECT);
		SDL_SetPointerProperty(properties, SDL_PROP_PROCESS_CREATE_STDOUT_POINTER, log);
		SDL_SetBooleanProperty(properties, SDL_PROP_PROCESS_CREATE_STDERR_TO_STDOUT_BOOLEAN, true);
	}
	SDL_Process *process = SDL_CreateProcessWithProperties(properties);
	if (!process)
		error = std::string("The game did not start: ") + SDL_GetError();
	SDL_DestroyProperties(properties);
	if (log)
		SDL_CloseIO(log);
	return process;
}
