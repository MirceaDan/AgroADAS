#pragma once

#include "agroadas/perception_types.hpp"
#include "agroadas/types.hpp"

#include <string>

namespace agroadas {

struct SafetyConfig {
    int64_t perception_timeout_ms{500};
    int64_t localization_timeout_ms{500};
    int64_t comms_timeout_ms{2000};
    int64_t mcu_timeout_ms{500};
    double min_obstacle_clearance_m{0.55};
    double min_gesture_stop_confidence{0.65};
    double min_voice_stop_confidence{0.65};
    double min_battery_percent{12.0};
    std::string restart_authorization_key{"AGROADAS_AUTHORIZED_RESET"};
};

struct SafetyStatus {
    bool stop_latched{false};
    bool fault_active{false};
    StopSource last_stop_source{StopSource::NONE};
    FaultCode active_fault{FaultCode::NONE};
    TimestampMs stop_latched_at_ms{0};
    std::string detail;
};

struct RestartPreflightState {
    bool hardware_estop_clear{false};
    bool vehicle_stopped{false};
    bool tool_safe_stopped{false};
    bool perception_fresh{false};
    bool localization_fresh{false};
    bool comms_healthy{false};
    bool mcu_healthy{false};
};

// High-priority safety supervisor.
// Gesture STOP and spoken STOP bypass normal task scheduling via triggerImmediateStop().
class SafetySupervisor {
public:
    explicit SafetySupervisor(SafetyConfig config = {});

    // High-priority STOP path: immediately latches stopped state regardless of active task.
    void triggerImmediateStop(StopSource source, TimestampMs now_ms, const std::string& reason);

    // Inspect incoming high-priority STOP events (gesture open-palm / spoken "STOP" / HW E-STOP).
    bool processHighPriorityEvents(const PerceptionBundle& perception,
                                   bool hardware_estop_engaged,
                                   TimestampMs now_ms);

    // Evaluate watchdogs, stale perception/localization, comms/MCU timeouts, battery, tool fault.
    void evaluateWatchdogs(TimestampMs now_ms,
                           TimestampMs last_perception_ms,
                           bool perception_valid,
                           TimestampMs last_localization_ms,
                           bool localization_valid,
                           TimestampMs last_comms_ms,
                           bool comms_required,
                           TimestampMs last_mcu_ms,
                           ToolState tool_state,
                           const BatteryState& battery,
                           bool motion_requested);

    // Explicit, validated restart from STOPPED_LATCHED or FAULT.
    // Fails if authorization key mismatches or any preflight condition is unsatisfied.
    bool requestAuthorizedRestart(const std::string& auth_key,
                                  const RestartPreflightState& preflight,
                                  TimestampMs now_ms,
                                  std::string& out_rejection_reason);

    bool isStopLatched() const { return status_.stop_latched; }
    bool isFaultActive() const { return status_.fault_active; }
    bool allowsMotion() const { return !status_.stop_latched && !status_.fault_active; }
    const SafetyStatus& status() const { return status_; }
    const SafetyConfig& config() const { return config_; }

private:
    SafetyConfig config_;
    SafetyStatus status_{};
};

} // namespace agroadas
