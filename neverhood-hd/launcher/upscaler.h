// upscaler.h - what the launcher needs from an upscaler, and a stand-in until the real one is part of the program.

#ifndef NEVERHOOD_LAUNCHER_UPSCALER_H
#define NEVERHOOD_LAUNCHER_UPSCALER_H

#include <atomic>
#include <filesystem>
#include <mutex>
#include <string>
#include <thread>

struct UpscaleStatus {
	enum State { kPaused, kRunning, kDeleting, kDone, kFailed };
	State state = kPaused;
	int pictures = 0, allPictures = 0;
	int videos = 0, allVideos = 0;
	uint64_t bytes = 0;     // Of everything that is finished
	float part = 0;         // Of the whole work, from 0 to 1
	double secondsLeft = -1; // -1 if it isn't known yet
	std::string error;

	bool hasFiles() const { return pictures || videos; }
};

// Works in its own thread. Finished files are kept, so it can stop and go on at any time
class Upscaler {
public:
	virtual ~Upscaler() {}
	virtual void start() = 0;
	virtual void pause() = 0;
	virtual void deleteAll() = 0;
	virtual UpscaleStatus status() = 0;
};

// Doesn't upscale: it links the files of finished HD art into the folder, one after the other. Without finished art it
// only counts
class PretendUpscaler : public Upscaler {
public:
	PretendUpscaler(const std::filesystem::path &folder, const std::filesystem::path &finishedArt, double seconds);
	~PretendUpscaler() override;

	void start() override { _wanted = kWork; }
	void pause() override { _wanted = kWait; }
	void deleteAll() override { _wanted = kDelete; }
	UpscaleStatus status() override;

private:
	enum Wanted { kWait, kWork, kDelete, kQuit };

	void run();
	void work();
	void deleteFiles();
	void fail(const std::string &error);

	std::filesystem::path _folder, _finishedArt;
	double _seconds;
	std::atomic<Wanted> _wanted;
	std::mutex _mutex;
	UpscaleStatus _status;
	std::thread _thread;
};

#endif
