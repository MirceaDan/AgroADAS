#include "agroadas/hardware_abstraction.hpp"

#include <algorithm>
#include <cmath>

namespace agroadas {

SimulatedVehicleController::SimulatedVehicleController(double max_linear_mps, double max_angular_radps)
    : max_linear_mps_(max_linear_mps), max_angular_radps_(max_angular_radps) {}

bool SimulatedVehicleController::applyVelocityCommand(const VelocityCommand& cmd) {
    VelocityCommand clamped = cmd;
    clamped.linear_mps = std::clamp(cmd.linear_mps, -max_linear_mps_, max_linear_mps_);
    clamped.angular_radps = std::clamp(cmd.angular_radps, -max_angular_radps_, max_angular_radps_);
    clamped.steering_rad = std::clamp(cmd.steering_rad, -0.610865, 0.610865); // +/-35 deg matching SteerByWire_POC
    last_cmd_ = clamped;
    return true;
}

bool SimulatedVehicleController::emergencyStop(TimestampMs now_ms) {
    last_cmd_ = VelocityCommand::Zero(now_ms);
    return true;
}

bool SimulatedVehicleController::isStopped() const {
    return std::abs(last_cmd_.linear_mps) < 1e-4 && std::abs(last_cmd_.angular_radps) < 1e-4;
}

SimulatedToolController::SimulatedToolController(ToolType tool, int64_t mechanical_stopping_time_ms)
    : tool_(tool), stopping_time_ms_(std::max<int64_t>(0, mechanical_stopping_time_ms)) {}

bool SimulatedToolController::applyToolCommand(const ToolCommand& cmd, TimestampMs now_ms) {
    if (state_ == ToolState::FAULT) {
        return false;
    }
    if (cmd.emergency_shutdown || !cmd.engage) {
        return requestSafeShutdown(now_ms);
    }
    if (cmd.tool != tool_ || tool_ == ToolType::NONE) {
        return false;
    }
    state_ = ToolState::ACTIVE;
    return true;
}

bool SimulatedToolController::requestSafeShutdown(TimestampMs now_ms) {
    if (state_ == ToolState::FAULT) {
        return false;
    }
    if (state_ == ToolState::SAFE_STOPPED) {
        return true;
    }
    if (state_ != ToolState::STOPPING) {
        state_ = (stopping_time_ms_ > 0) ? ToolState::STOPPING : ToolState::SAFE_STOPPED;
        stop_initiated_ms_ = now_ms;
    }
    return true;
}

void SimulatedToolController::tick(TimestampMs now_ms) {
    if (state_ == ToolState::STOPPING) {
        if (now_ms - stop_initiated_ms_ >= stopping_time_ms_) {
            state_ = ToolState::SAFE_STOPPED;
        }
    }
}

void SimulatedToolController::injectFault() {
    state_ = ToolState::FAULT;
}

void SimulatedToolController::clearFault() {
    if (state_ == ToolState::FAULT) {
        state_ = ToolState::SAFE_STOPPED;
    }
}

} // namespace agroadas
