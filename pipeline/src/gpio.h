// A push-to-talk button on a GPIO line (Linux GPIO character device, uAPI v2: edge events with
// kernel timestamps and hardware/kernel debounce). Configured from the adapter.
#pragma once
#include <atomic>
#include <functional>
#include <string>
#include <thread>

namespace vp {

struct ButtonConfig {
    std::string chip = "/dev/gpiochip0";
    int line = 17;
    bool active_low = true;    // pressed = line low (a button to ground with a pull-up)
    std::string bias = "pull-up";   // "pull-up", "pull-down", "disabled", "as-is"
    int debounce_ms = 10;
};

class Button {
public:
    // on_change(true) on press, on_change(false) on release, from the button's thread. If the chip
    // goes away (a USB expander), a held button is released and on_error is called, once.
    Button(const ButtonConfig &c, std::function<void(bool)> on_change, std::function<void(const std::string &)> on_error = {});
    ~Button();

private:
    void run();
    ButtonConfig cfg_;
    std::function<void(bool)> on_change_;
    std::function<void(const std::string &)> on_error_;
    int fd_ = -1;
    std::atomic<bool> stop_{false}, state_{false};
    std::thread th_;
};

}  // namespace vp
