#include "upscaler.h"

#include <algorithm>
#include <chrono>
#include <vector>

namespace fs = std::filesystem;

// Pictures take about 15 minutes on an RTX 3060 Ti, and videos 55
static const float kPicturesPart = 0.21f;
static const int kAllPictures = 7428, kAllVideos = 538;

static bool isName(const fs::path &path, size_t length, std::initializer_list<const char *> endings) {
	const std::string stem = path.stem().string(), ending = path.extension().string();
	return stem.size() == length && stem.find_first_not_of("0123456789abcdefABCDEF") == std::string::npos &&
		std::any_of(endings.begin(), endings.end(), [&](const char *e) { return ending == e; });
}

static bool isPicture(const fs::path &path) { return isName(path, 16, { ".png", ".jpg" }); }
static bool isVideo(const fs::path &path) { return isName(path, 8, { ".avi" }); }

static std::vector<fs::path> listFiles(const fs::path &folder, bool (*isWanted)(const fs::path &)) {
	std::vector<fs::path> files;
	std::error_code error;
	for (fs::directory_iterator it(folder, error), end; !error && it != end; it.increment(error))
		if (isWanted(it->path()))
			files.push_back(it->path());
	std::sort(files.begin(), files.end());
	return files;
}

static uint64_t sizeOf(const fs::path &path) {
	std::error_code error;
	const uint64_t size = fs::file_size(path, error);
	return error ? 0 : size;
}

static void updatePart(UpscaleStatus &status) {
	status.part = kPicturesPart * status.pictures / std::max(status.allPictures, 1) +
		(1 - kPicturesPart) * status.videos / std::max(status.allVideos, 1);
}

PretendUpscaler::PretendUpscaler(const fs::path &folder, const fs::path &finishedArt, double seconds) :
	_folder(folder), _finishedArt(finishedArt), _seconds(seconds), _wanted(kWait) {
	_status.allPictures = kAllPictures;
	_status.allVideos = kAllVideos;
	if (!_finishedArt.empty()) {
		_status.allPictures = (int)listFiles(_finishedArt, isPicture).size();
		_status.allVideos = (int)listFiles(_finishedArt / "videos", isVideo).size();
	}
	for (const fs::path &path : listFiles(_folder, isPicture)) {
		_status.pictures++;
		_status.bytes += sizeOf(path);
	}
	for (const fs::path &path : listFiles(_folder / "videos", isVideo)) {
		_status.videos++;
		_status.bytes += sizeOf(path);
	}
	updatePart(_status);
	_thread = std::thread(&PretendUpscaler::run, this);
}

PretendUpscaler::~PretendUpscaler() {
	_wanted = kQuit;
	_thread.join();
}

UpscaleStatus PretendUpscaler::status() {
	std::lock_guard<std::mutex> lock(_mutex);
	return _status;
}

void PretendUpscaler::fail(const std::string &error) {
	std::lock_guard<std::mutex> lock(_mutex);
	_status.state = UpscaleStatus::kFailed;
	_status.error = error;
	_wanted = kWait;
}

void PretendUpscaler::run() {
	while (_wanted != kQuit) {
		if (_wanted == kWork) {
			work();
		} else if (_wanted == kDelete) {
			deleteFiles();
			Wanted expected = kDelete;
			_wanted.compare_exchange_strong(expected, kWait);
		} else {
			std::this_thread::sleep_for(std::chrono::milliseconds(20));
		}
	}
}

void PretendUpscaler::work() {
	std::vector<fs::path> pictures, videos;
	std::error_code error;
	if (!_finishedArt.empty()) {
		pictures = listFiles(_finishedArt, isPicture);
		videos = listFiles(_finishedArt / "videos", isVideo);
		fs::create_directories(_folder / "videos", error);
		for (const char *name : { "index.txt", "palette.bin" })
			if (!error && !fs::exists(_folder / name))
				fs::copy_file(_finishedArt / name, _folder / name, error);
		if (error) {
			fail("Could not write to " + _folder.string());
			return;
		}
	}

	int picture, video;
	{
		std::lock_guard<std::mutex> lock(_mutex);
		_status.state = UpscaleStatus::kRunning;
		_status.error.clear();
		picture = _finishedArt.empty() ? _status.pictures : 0;
		video = _finishedArt.empty() ? _status.videos : 0;
	}

	const auto start = std::chrono::steady_clock::now();
	const float startPart = status().part;
	while (_wanted == kWork) {
		const double seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
		UpscaleStatus now = status();
		if (now.part >= startPart + seconds / _seconds && now.part < 1) {
			std::this_thread::sleep_for(std::chrono::milliseconds(5));
			continue;
		}
		const bool isPictureNext = picture < now.allPictures;
		if (!isPictureNext && video >= now.allVideos) {
			now.state = UpscaleStatus::kDone;
			now.secondsLeft = 0;
			now.part = 1;
			Wanted expected = kWork;
			_wanted.compare_exchange_strong(expected, kWait);
			std::lock_guard<std::mutex> lock(_mutex);
			_status = now;
			return;
		}
		bool isNew = true;
		if (!_finishedArt.empty()) {
			const fs::path &source = isPictureNext ? pictures[picture] : videos[video];
			const fs::path target = (isPictureNext ? _folder : _folder / "videos") / source.filename();
			isNew = !fs::exists(fs::symlink_status(target, error));
			if (isNew) {
				fs::create_symlink(source, target, error);
				if (error) // Windows only allows links like that to administrators
					fs::create_hard_link(source, target, error);
				if (error) {
					fail("Could not write to " + _folder.string());
					return;
				}
				now.bytes += sizeOf(target);
			}
		}
		(isPictureNext ? picture : video)++;
		if (isNew)
			(isPictureNext ? now.pictures : now.videos)++;
		updatePart(now);
		if (seconds > 1 && now.part > startPart)
			now.secondsLeft = seconds / (now.part - startPart) * (1 - now.part);
		std::lock_guard<std::mutex> lock(_mutex);
		_status = now;
	}
	std::lock_guard<std::mutex> lock(_mutex);
	_status.state = UpscaleStatus::kPaused;
	_status.secondsLeft = -1;
}

// Only deletes what an upscaler makes, in case somebody keeps other files in the folder
void PretendUpscaler::deleteFiles() {
	{
		std::lock_guard<std::mutex> lock(_mutex);
		_status.state = UpscaleStatus::kDeleting;
	}
	std::error_code error;
	if (fs::is_symlink(_folder, error) || fs::is_symlink(_folder / "videos", error)) {
		fail("Nothing was deleted, because the folder hd is a link to another place");
		return;
	}
	bool isFailed = false;
	auto remove = [&](const fs::path &path) {
		fs::remove(path, error);
		isFailed |= (bool)error;
	};
	for (const fs::path &path : listFiles(_folder / "videos", isVideo))
		remove(path);
	for (const fs::path &path : listFiles(_folder, isPicture))
		remove(path);
	remove(_folder / "index.txt");
	remove(_folder / "palette.bin");
	if (isFailed) {
		fail("Could not delete everything in " + _folder.string());
		return;
	}
	fs::remove(_folder / "videos", error); // These stay if there is something else inside
	fs::remove(_folder, error);
	std::lock_guard<std::mutex> lock(_mutex);
	_status.state = UpscaleStatus::kPaused;
	_status.pictures = _status.videos = 0;
	_status.bytes = 0;
	_status.part = 0;
	_status.secondsLeft = -1;
}
