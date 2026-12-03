#pragma once

#include <iostream>
#include <mutex>
#include <sstream>
#include <string>

namespace agroadas {

enum class LogLevel {
    DEBUG = 0,
    INFO = 1,
    WARN = 2,
    ERROR = 3,
    SAFETY = 4
};

class Logger {
public:
    static Logger& instance() {
        static Logger logger;
        return logger;
    }

    void setMinLevel(LogLevel level) {
        std::lock_guard<std::mutex> lock(mu_);
        min_level_ = level;
    }

    void log(LogLevel level, const std::string& component, const std::string& message) {
        std::lock_guard<std::mutex> lock(mu_);
        if (static_cast<int>(level) < static_cast<int>(min_level_)) {
            return;
        }
        std::ostream& os = (level >= LogLevel::ERROR) ? std::cerr : std::cout;
        os << "[" << levelTag(level) << "][" << component << "] " << message << "\n";
    }

private:
    static const char* levelTag(LogLevel level) {
        switch (level) {
            case LogLevel::DEBUG: return "DEBUG";
            case LogLevel::INFO: return "INFO";
            case LogLevel::WARN: return "WARN";
            case LogLevel::ERROR: return "ERROR";
            case LogLevel::SAFETY: return "SAFETY";
        }
        return "LOG";
    }

    std::mutex mu_;
    LogLevel min_level_{LogLevel::INFO};
};

} // namespace agroadas
