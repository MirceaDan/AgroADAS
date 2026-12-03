#include "agroadas/follow_me.hpp"

#include <algorithm>
#include <cmath>

namespace agroadas {

FollowMeController::FollowMeController(FollowMeConfig config) : config_(config) {}

void FollowMeController::reset() {
    state_ = FollowMeState::AWAITING_ACTIVATION_GESTURE;
    active_target_id_ = -1;
    last_target_seen_ms_ = 0;
}

FollowMeOutput FollowMeController::update(const PerceptionBundle& perception, TimestampMs now_ms) {
    FollowMeOutput out{};
    out.velocity = VelocityCommand::Zero(now_ms);

    if (!perception.valid) {
        if (state_ == FollowMeState::TRACKING || state_ == FollowMeState::USER_STOPPED) {
            if (now_ms - last_target_seen_ms_ >= config_.target_loss_timeout_ms) {
                state_ = FollowMeState::TARGET_LOST_STOPPED;
                out.target_lost_triggered = true;
            }
        }
        out.state = state_;
        out.active_target_id = active_target_id_;
        return out;
    }

    // State 1: Waiting for explicit FOLLOW_ACTIVATE hand gesture
    if (state_ == FollowMeState::AWAITING_ACTIVATION_GESTURE || state_ == FollowMeState::TARGET_LOST_STOPPED) {
        for (const auto& g : perception.gestures) {
            if (g.gesture == HandGestureType::FOLLOW_ACTIVATE &&
                g.confidence >= config_.activation_gesture_min_conf &&
                g.associated_track_id >= 0) {
                // Verify the associated person exists in current tracks
                for (const auto& p : perception.persons) {
                    if (p.track_id == g.associated_track_id && p.estimated_distance_m > 0.0) {
                        active_target_id_ = p.track_id;
                        last_target_seen_ms_ = now_ms;
                        state_ = FollowMeState::TRACKING;
                        break;
                    }
                }
            }
            if (state_ == FollowMeState::TRACKING) break;
        }
        out.state = state_;
        out.active_target_id = active_target_id_;
        return out;
    }

    // State 2: Actively tracking locked target ID
    const TrackedPerson* target = nullptr;
    for (const auto& p : perception.persons) {
        if (p.track_id == active_target_id_) {
            target = &p;
            break;
        }
    }

    if (!target || target->estimated_distance_m <= 0.0) {
        if (now_ms - last_target_seen_ms_ >= config_.target_loss_timeout_ms) {
            state_ = FollowMeState::TARGET_LOST_STOPPED;
            out.target_lost_triggered = true;
        }
        out.state = state_;
        out.active_target_id = active_target_id_;
        out.velocity = VelocityCommand::Zero(now_ms);
        return out;
    }

    last_target_seen_ms_ = now_ms;

    // Stop when user stops or is within safe distance
    const double distance_err = target->estimated_distance_m - config_.target_distance_m;
    const bool user_is_stopped = target->is_stationary || (std::abs(target->velocity_mps) <= config_.user_stopped_speed_threshold_mps);

    if (target->estimated_distance_m <= config_.min_safe_distance_m) {
        state_ = FollowMeState::USER_STOPPED;
        out.velocity = VelocityCommand::Zero(now_ms);
    } else if (user_is_stopped && distance_err <= config_.distance_deadband_m) {
        state_ = FollowMeState::USER_STOPPED;
        out.velocity = VelocityCommand::Zero(now_ms);
    } else {
        state_ = FollowMeState::TRACKING;
        double v_lin = 0.0;
        if (distance_err > config_.distance_deadband_m) {
            v_lin = std::clamp(config_.kp_linear * distance_err, 0.0, config_.max_linear_speed_mps);
        }
        double v_ang = std::clamp(config_.kp_angular * target->bearing_rad,
                                  -config_.max_angular_speed_radps,
                                  config_.max_angular_speed_radps);
        out.velocity = VelocityCommand{v_lin, v_ang, std::clamp(target->bearing_rad, -0.5, 0.5), now_ms};
    }

    out.state = state_;
    out.active_target_id = active_target_id_;
    return out;
}

} // namespace agroadas
