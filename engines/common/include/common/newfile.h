// A file that is written whole or not at all. It is written under a name of its own (so two processes
// that write the same file do not write into one another's), and takes its name only once all of
// it is on the disk. If a write fails, or commit() is not reached, what was there stays.
#pragma once
#include <dirent.h>
#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>

#include <cerrno>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <random>
#include <stdexcept>
#include <string>

namespace common {

class NewFile {
public:
    explicit NewFile(const std::string &path) : path_(path) {
        const size_t slash = path.rfind('/');
        dir_ = slash == std::string::npos ? "." : slash == 0 ? "/" : path.substr(0, slash);
        remove_old(slash == std::string::npos ? path : path.substr(slash + 1));
        // (not mkstemp: its files are 0600, and these are as the umask says, like any other)
        std::random_device random;
        int fd = -1;
        for (int tries = 0; tries < 100; tries++) {
            tmp_ = path + ".new-";
            for (int i = 0; i < 6; i++) tmp_ += (char)('a' + random() % 26);
            fd = open(tmp_.c_str(), O_WRONLY | O_CREAT | O_EXCL | O_CLOEXEC, 0666);
            if (fd >= 0 || errno != EEXIST) break;
        }
        if (fd < 0) throw std::runtime_error("cannot write " + path + ": " + strerror(errno));
        f = fdopen(fd, "wb");
        if (!f) {
            const std::string why = strerror(errno);
            ::close(fd);
            unlink(tmp_.c_str());
            throw std::runtime_error("cannot write " + path + ": " + why);
        }
    }
    ~NewFile() {
        if (f) fclose(f);
        if (!tmp_.empty()) unlink(tmp_.c_str());
    }
    NewFile(const NewFile &) = delete;
    NewFile &operator=(const NewFile &) = delete;

    // All of it on the disk, then under its name (and that name on the disk, too: after a power
    // cut there is the whole file or the one before). Throws if any of it, or an earlier write, failed.
    void commit() {
        errno = 0;
        const bool ok = !ferror(f) && fflush(f) == 0 && fsync(fileno(f)) == 0;
        const int write_error = errno;
        FILE *g = f;
        f = nullptr;
        if (fclose(g) != 0 || !ok)
            throw std::runtime_error("cannot write " + path_ + (write_error ? std::string(": ") + strerror(write_error) : std::string()));
        if (rename(tmp_.c_str(), path_.c_str()) != 0) throw std::runtime_error("cannot rename " + tmp_ + ": " + strerror(errno));
        tmp_.clear();
        const int d = open(dir_.c_str(), O_RDONLY | O_DIRECTORY | O_CLOEXEC);
        if (d >= 0) {
            fsync(d);
            ::close(d);
        }
    }

    FILE *f = nullptr;

private:
    // What a killed process left (and the fixed name of earlier versions), once it is an hour old:
    // nothing is written for that long.
    void remove_old(const std::string &name) {
        DIR *d = opendir(dir_.c_str());
        if (!d) return;
        while (const dirent *e = readdir(d)) {
            const std::string n = e->d_name, p = dir_ + "/" + n;
            struct stat st;
            if ((n == name + ".tmp" || (n.size() == name.size() + 11 && n.compare(0, name.size() + 5, name + ".new-") == 0)) &&
                lstat(p.c_str(), &st) == 0 && S_ISREG(st.st_mode) && time(nullptr) - st.st_mtime > 3600)
                unlink(p.c_str());
        }
        closedir(d);
    }
    std::string path_, dir_, tmp_;
};

}  // namespace common
