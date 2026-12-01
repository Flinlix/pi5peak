#include "gpio.h"

#include <fcntl.h>
#include <linux/gpio.h>
#include <poll.h>
#include <sys/ioctl.h>
#include <unistd.h>

#include <cerrno>
#include <cstring>
#include <stdexcept>

namespace vp {

Button::Button(const ButtonConfig &c, std::function<void(bool)> on_change, std::function<void(const std::string &)> on_error)
    : cfg_(c), on_change_(std::move(on_change)), on_error_(std::move(on_error)) {
    int chip = open(cfg_.chip.c_str(), O_RDONLY | O_CLOEXEC);
    if (chip < 0) throw std::runtime_error("button: cannot open " + cfg_.chip + ": " + strerror(errno));
    gpio_v2_line_request req;
    memset(&req, 0, sizeof req);
    req.offsets[0] = (uint32_t)cfg_.line;
    req.num_lines = 1;
    strncpy(req.consumer, "pi5peak-ptt", sizeof req.consumer - 1);
    uint64_t flags = GPIO_V2_LINE_FLAG_INPUT | GPIO_V2_LINE_FLAG_EDGE_RISING | GPIO_V2_LINE_FLAG_EDGE_FALLING;
    if (cfg_.active_low) flags |= GPIO_V2_LINE_FLAG_ACTIVE_LOW;
    if (cfg_.bias == "pull-up") flags |= GPIO_V2_LINE_FLAG_BIAS_PULL_UP;
    else if (cfg_.bias == "pull-down") flags |= GPIO_V2_LINE_FLAG_BIAS_PULL_DOWN;
    else if (cfg_.bias == "disabled") flags |= GPIO_V2_LINE_FLAG_BIAS_DISABLED;
    else if (cfg_.bias != "as-is") { close(chip); throw std::runtime_error("button: bias must be pull-up, pull-down, disabled or as-is"); }
    req.config.flags = flags;
    if (cfg_.debounce_ms > 0) {
        req.config.num_attrs = 1;
        req.config.attrs[0].attr.id = GPIO_V2_LINE_ATTR_ID_DEBOUNCE;
        req.config.attrs[0].attr.debounce_period_us = (uint32_t)cfg_.debounce_ms * 1000;
        req.config.attrs[0].mask = 1;
    }
    if (ioctl(chip, GPIO_V2_GET_LINE_IOCTL, &req) < 0) {
        int e = errno;
        close(chip);
        throw std::runtime_error("button: cannot request line " + std::to_string(cfg_.line) + " of " + cfg_.chip + ": " + strerror(e));
    }
    close(chip);
    fd_ = req.fd;
    gpio_v2_line_values v{0, 1};
    if (ioctl(fd_, GPIO_V2_LINE_GET_VALUES_IOCTL, &v) == 0) state_ = (v.bits & 1) != 0;   // active-low applied by the kernel
    th_ = std::thread([this] { run(); });
}

Button::~Button() {
    stop_ = true;
    if (th_.joinable()) th_.join();
    if (fd_ >= 0) close(fd_);
}

void Button::run() {
    while (!stop_) {
        pollfd p{fd_, POLLIN, 0};
        int r = poll(&p, 1, 100);   // wakes every 100 ms to see stop_
        if (r <= 0) continue;
        gpio_v2_line_event ev;
        errno = 0;
        const ssize_t got = (p.revents & POLLIN) ? read(fd_, &ev, sizeof ev) : -1;
        if (got != (ssize_t)sizeof ev) {
            if (got < 0 && (errno == EINTR || errno == EAGAIN)) continue;
            // the line is gone (poll would return at once from now on)
            if (state_.exchange(false)) on_change_(false);
            if (on_error_) on_error_("button: line " + std::to_string(cfg_.line) + " of " + cfg_.chip + " is lost" +
                                     (errno ? std::string(": ") + strerror(errno) : "") + " (the button is off)");
            return;
        }
        const bool down = ev.id == GPIO_V2_LINE_EVENT_RISING_EDGE;   // logical edge (active-low applied)
        if (down == state_) continue;
        state_ = down;
        on_change_(down);
    }
}

}  // namespace vp
