// game.h - finds the game's files, keeps the settings and starts the game.

#ifndef NEVERHOOD_LAUNCHER_GAME_H
#define NEVERHOOD_LAUNCHER_GAME_H

#include <SDL3/SDL.h>

#include <filesystem>
#include <string>
#include <vector>

struct GameFiles {
	std::filesystem::path folder; // Empty if there is no game
	std::string version;
	std::string language; // As ScummVM calls it
	bool isTested = false;
};

struct Settings {
	std::filesystem::path gameFolder;
	bool isUpscaling = true;
	std::string textLanguage = "English", voiceLanguage = "English";
	bool hasSubtitles = false;
	bool isFullscreen = true;

	// Only for trying out the launcher
	std::filesystem::path program, finishedArt;
	double pretendSeconds = 120;

	void load(const std::filesystem::path &file);
	bool save(const std::filesystem::path &file) const;
};

std::string toText(const std::filesystem::path &path);
std::filesystem::path toPath(const std::string &text);

// Looks in the folder and the ones inside it. A file stands for the folder it's in
GameFiles findGame(const std::filesystem::path &path);
bool isDiscImage(const std::filesystem::path &path);

// The translations are .nhc files. One which ends with -hd is used with the HD art instead
std::vector<std::string> findTextLanguages(const std::filesystem::path &dataFolder);

// The folder has the program, the data and the HD art. Returns nullptr and sets the error if it doesn't start
SDL_Process *startGame(const std::filesystem::path &folder, const Settings &settings, const GameFiles &game, std::string &error);

#endif
