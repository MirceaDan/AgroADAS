#pragma once

#include <array>
#include <cstdint>
#include <string>
#include <vector>

namespace agroadas {

using TimestampMs = int64_t;

enum class ScaleMode {
    UNKNOWN = 0,
    RELATIVE = 1, // Monocular unscaled reconstruction
    METRIC = 2    // Calibrated / fused with wheel odometry or IMU
};

enum class TaskType {
    NONE = 0,
    FOLLOW_ME = 1,
    PLOWING = 2,
    MOWING = 3,
    SNOW_REMOVAL = 4
};

enum class TaskState {
    IDLE = 0,
    ACTIVE = 1,
    PAUSED = 2,
    COMPLETED = 3,
    STOPPED_LATCHED = 4,
    FAULT = 5
};

enum class ToolType {
    NONE = 0,
    PLOW = 1,
    MOWER = 2,
    SNOW_PLOW = 3
};

enum class ToolState {
    SAFE_STOPPED = 0,
    ENGAGING = 1,
    ACTIVE = 2,
    STOPPING = 3, // Non-zero mechanical spin-down / retraction phase
    FAULT = 4
};

enum class StopSource {
    NONE = 0,
    GESTURE_OPEN_PALM = 1,
    VOICE_STOP = 2,
    ANDROID_STOP = 3,
    HARDWARE_ESTOP = 4,
    SAFETY_WATCHDOG = 5,
    TARGET_LOST = 6
};

enum class FaultCode {
    NONE = 0,
    PERCEPTION_STALE = 1,
    LOCALIZATION_STALE = 2,
    COMMS_TIMEOUT = 3,
    MCU_TIMEOUT = 4,
    TOOL_FAULT = 5,
    LOW_BATTERY = 6,
    HARDWARE_ESTOP_ACTIVE = 7,
    INVALID_SCALE_FOR_TASK = 8
};

struct Point2D {
    double x{0.0};
    double y{0.0};
};

struct Pose2D {
    double x{0.0};
    double y{0.0};
    double yaw{0.0}; // radians
};

struct PoseUncertainty {
    double sigma_x{1.0};
    double sigma_y{1.0};
    double sigma_yaw{0.5};
    double scale_uncertainty{1.0};
};

struct RobotPoseEstimate {
    Pose2D pose{};
    PoseUncertainty uncertainty{};
    ScaleMode scale_mode{ScaleMode::UNKNOWN};
    TimestampMs timestamp_ms{0};
    bool valid{false};
};

struct VelocityCommand {
    double linear_mps{0.0};
    double angular_radps{0.0};
    double steering_rad{0.0};
    TimestampMs timestamp_ms{0};

    static VelocityCommand Zero(TimestampMs ts = 0) {
        return VelocityCommand{0.0, 0.0, 0.0, ts};
    }
};

struct ToolCommand {
    ToolType tool{ToolType::NONE};
    bool engage{false};
    double intensity{0.0};       // e.g. blade RPM fraction [0..1] or plow downforce [0..1]
    double height_m{0.15};       // clearance / working depth in meters
    bool emergency_shutdown{false};
    TimestampMs timestamp_ms{0};

    static ToolCommand SafeStop(ToolType t = ToolType::NONE, TimestampMs ts = 0) {
        return ToolCommand{t, false, 0.0, 0.20, true, ts};
    }
};

struct Polygon2D {
    std::vector<Point2D> vertices;
    bool valid() const { return vertices.size() >= 3; }
};

struct Waypoint2D {
    double x{0.0};
    double y{0.0};
    double target_speed_mps{0.5};
    bool tool_active{false};
    int pass_index{-1};
};

struct BatteryState {
    double voltage_v{24.0};
    double percentage{100.0};
    bool charging{false};
    bool valid{false};
    TimestampMs timestamp_ms{0};
};

struct Obstacle2D {
    Point2D position{};
    double radius_m{0.3};
    double confidence{0.0};
    TimestampMs timestamp_ms{0};
};

inline const char* to_string(TaskType t) {
    switch (t) {
        case TaskType::NONE: return "NONE";
        case TaskType::FOLLOW_ME: return "FOLLOW_ME";
        case TaskType::PLOWING: return "PLOWING";
        case TaskType::MOWING: return "MOWING";
        case TaskType::SNOW_REMOVAL: return "SNOW_REMOVAL";
    }
    return "UNKNOWN";
}

inline const char* to_string(TaskState s) {
    switch (s) {
        case TaskState::IDLE: return "IDLE";
        case TaskState::ACTIVE: return "ACTIVE";
        case TaskState::PAUSED: return "PAUSED";
        case TaskState::COMPLETED: return "COMPLETED";
        case TaskState::STOPPED_LATCHED: return "STOPPED_LATCHED";
        case TaskState::FAULT: return "FAULT";
    }
    return "UNKNOWN";
}

inline const char* to_string(ToolType t) {
    switch (t) {
        case ToolType::NONE: return "NONE";
        case ToolType::PLOW: return "PLOW";
        case ToolType::MOWER: return "MOWER";
        case ToolType::SNOW_PLOW: return "SNOW_PLOW";
    }
    return "UNKNOWN";
}

inline const char* to_string(ToolState s) {
    switch (s) {
        case ToolState::SAFE_STOPPED: return "SAFE_STOPPED";
        case ToolState::ENGAGING: return "ENGAGING";
        case ToolState::ACTIVE: return "ACTIVE";
        case ToolState::STOPPING: return "STOPPING";
        case ToolState::FAULT: return "FAULT";
    }
    return "UNKNOWN";
}

inline const char* to_string(StopSource s) {
    switch (s) {
        case StopSource::NONE: return "NONE";
        case StopSource::GESTURE_OPEN_PALM: return "GESTURE_OPEN_PALM";
        case StopSource::VOICE_STOP: return "VOICE_STOP";
        case StopSource::ANDROID_STOP: return "ANDROID_STOP";
        case StopSource::HARDWARE_ESTOP: return "HARDWARE_ESTOP";
        case StopSource::SAFETY_WATCHDOG: return "SAFETY_WATCHDOG";
        case StopSource::TARGET_LOST: return "TARGET_LOST";
    }
    return "UNKNOWN";
}

inline const char* to_string(FaultCode f) {
    switch (f) {
        case FaultCode::NONE: return "NONE";
        case FaultCode::PERCEPTION_STALE: return "PERCEPTION_STALE";
        case FaultCode::LOCALIZATION_STALE: return "LOCALIZATION_STALE";
        case FaultCode::COMMS_TIMEOUT: return "COMMS_TIMEOUT";
        case FaultCode::MCU_TIMEOUT: return "MCU_TIMEOUT";
        case FaultCode::TOOL_FAULT: return "TOOL_FAULT";
        case FaultCode::LOW_BATTERY: return "LOW_BATTERY";
        case FaultCode::HARDWARE_ESTOP_ACTIVE: return "HARDWARE_ESTOP_ACTIVE";
        case FaultCode::INVALID_SCALE_FOR_TASK: return "INVALID_SCALE_FOR_TASK";
    }
    return "UNKNOWN";
}

inline const char* to_string(ScaleMode m) {
    switch (m) {
        case ScaleMode::UNKNOWN: return "UNKNOWN";
        case ScaleMode::RELATIVE: return "RELATIVE";
        case ScaleMode::METRIC: return "METRIC";
    }
    return "UNKNOWN";
}

} // namespace agroadas
