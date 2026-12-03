#include "agroadas/safety_supervisor.hpp"
#include "agroadas/logger.hpp"

namespace agroadas {

SafetySupervisor::SafetySupervisor(SafetyConfig config) : config_(std::move(config)) {}

void SafetySupervisor::triggerImmediateStop(StopSource source, TimestampMs now_ms, const std::string& reason) {
    status_.stop_latched = true;
    status_.last_stop_source = source;
    status_.stop_latched_at_ms = now_ms;
    status_.detail = reason;
    if (source == StopSource::HARDWARE_ESTOP) {
        status_.fault_active = true;
        status_.active_fault = FaultCode::HARDWARE_ESTOP_ACTIVE;
    }
    Logger::instance().log(LogLevel::SAFETY, "SafetySupervisor",
                           std::string("STOP LATCHED [") + to_string(source) + "]: " + reason);
}

bool SafetySupervisor::processHighPriorityEvents(const PerceptionBundle& perception,
                                                 bool hardware_estop_engaged,
                                                 TimestampMs now_ms) {
    if (hardware_estop_engaged) {
        triggerImmediateStop(StopSource::HARDWARE_ESTOP, now_ms, "Hardware E-STOP circuit active");
        return true;
    }

    // High-priority spoken STOP path (independent of perception bundle validity for other sensors)
    for (const auto& vc : perception.voice_commands) {
        if (vc.command == VoiceCommandType::STOP && vc.confidence >= config_.min_voice_stop_confidence) {
            triggerImmediateStop(StopSource::VOICE_STOP, now_ms, "Spoken STOP command detected");
            return true;
        }
    }

    // High-priority open-palm gesture STOP path
    for (const auto& g : perception.gestures) {
        if (g.gesture == HandGestureType::OPEN_PALM_STOP && g.confidence >= config_.min_gesture_stop_confidence) {
            triggerImmediateStop(StopSource::GESTURE_OPEN_PALM, now_ms, "Open-palm STOP gesture detected");
            return true;
        }
    }

    return status_.stop_latched;
}

void SafetySupervisor::evaluateWatchdogs(TimestampMs now_ms,
                                         TimestampMs last_perception_ms,
                                         bool perception_valid,
                                         TimestampMs last_localization_ms,
                                         bool localization_valid,
                                         TimestampMs last_comms_ms,
                                         bool comms_required,
                                         TimestampMs last_mcu_ms,
                                         ToolState tool_state,
                                         const BatteryState& battery,
                                         bool motion_requested) {
    if (tool_state == ToolState::FAULT) {
        status_.fault_active = true;
        status_.active_fault = FaultCode::TOOL_FAULT;
        status_.stop_latched = true;
        status_.last_stop_source = StopSource::SAFETY_WATCHDOG;
        status_.detail = "Tool hardware/controller reported FAULT";
        return;
    }

    if (battery.valid && battery.percentage < config_.min_battery_percent) {
        status_.fault_active = true;
        status_.active_fault = FaultCode::LOW_BATTERY;
        status_.stop_latched = true;
        status_.last_stop_source = StopSource::SAFETY_WATCHDOG;
        status_.detail = "Battery critically low";
        return;
    }

    const bool mcu_expired = (last_mcu_ms <= 0 && motion_requested) ||
                             (last_mcu_ms > 0 && (now_ms - last_mcu_ms) > config_.mcu_timeout_ms);
    if (mcu_expired) {
        status_.fault_active = true;
        status_.active_fault = FaultCode::MCU_TIMEOUT;
        status_.stop_latched = true;
        status_.last_stop_source = StopSource::SAFETY_WATCHDOG;
        status_.detail = "Microcontroller heartbeat missing or timed out";
        return;
    }

    if (comms_required && (last_comms_ms <= 0 || (now_ms - last_comms_ms) > config_.comms_timeout_ms)) {
        status_.fault_active = true;
        status_.active_fault = FaultCode::COMMS_TIMEOUT;
        status_.stop_latched = true;
        status_.last_stop_source = StopSource::SAFETY_WATCHDOG;
        status_.detail = "Operator communication link lost";
        return;
    }

    if (motion_requested) {
        if (!perception_valid || last_perception_ms <= 0 || (now_ms - last_perception_ms) > config_.perception_timeout_ms) {
            status_.fault_active = true;
            status_.active_fault = FaultCode::PERCEPTION_STALE;
            status_.stop_latched = true;
            status_.last_stop_source = StopSource::SAFETY_WATCHDOG;
            status_.detail = "Perception data invalid or stale during autonomous motion";
            return;
        }
        if (!localization_valid || last_localization_ms <= 0 || (now_ms - last_localization_ms) > config_.localization_timeout_ms) {
            status_.fault_active = true;
            status_.active_fault = FaultCode::LOCALIZATION_STALE;
            status_.stop_latched = true;
            status_.last_stop_source = StopSource::SAFETY_WATCHDOG;
            status_.detail = "Localization data invalid or stale during autonomous motion";
            return;
        }
    }
}

bool SafetySupervisor::requestAuthorizedRestart(const std::string& auth_key,
                                                const RestartPreflightState& preflight,
                                                TimestampMs now_ms,
                                                std::string& out_rejection_reason) {
    if (auth_key != config_.restart_authorization_key) {
        out_rejection_reason = "Invalid restart authorization key";
        return false;
    }
    if (!preflight.hardware_estop_clear) {
        out_rejection_reason = "Hardware E-STOP is still engaged";
        return false;
    }
    if (!preflight.vehicle_stopped) {
        out_rejection_reason = "Vehicle is not confirmed stopped";
        return false;
    }
    if (!preflight.tool_safe_stopped) {
        out_rejection_reason = "Tool has not completed mechanical safe stop";
        return false;
    }
    if (!preflight.perception_fresh) {
        out_rejection_reason = "Perception feed is not fresh";
        return false;
    }
    if (!preflight.localization_fresh) {
        out_rejection_reason = "Localization feed is not fresh";
        return false;
    }
    if (!preflight.mcu_healthy) {
        out_rejection_reason = "Microcontroller heartbeat is not healthy";
        return false;
    }
    if (!preflight.comms_healthy) {
        out_rejection_reason = "Operator communication link is not healthy";
        return false;
    }

    status_.stop_latched = false;
    status_.fault_active = false;
    status_.active_fault = FaultCode::NONE;
    status_.last_stop_source = StopSource::NONE;
    status_.detail = "Authorized restart validated at " + std::to_string(now_ms) + " ms";
    out_rejection_reason.clear();
    Logger::instance().log(LogLevel::SAFETY, "SafetySupervisor", status_.detail);
    return true;
}

} // namespace agroadas
