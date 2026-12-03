#pragma once

#include "agroadas/perception_types.hpp"
#include "agroadas/types.hpp"

#include <optional>

namespace agroadas {

struct FollowMeConfig {
    double target_distance_m{2.0};
    double distance_deadband_m{0.25};
    double min_safe_distance_m{1.0};
    double max_linear_speed_mps{1.0};
    double max_angular_speed_radps{0.9};
    double kp_linear{0.65};
    double kp_angular{1.2};
    double activation_gesture_min_conf{0.70};
    double user_stopped_speed_threshold_mps{0.10};
    int64_t target_loss_timeout_ms{600};
};

enum class FollowMeState {
    AWAITING_ACTIVATION_GESTURE = 0,
    TRACKING = 1,
    USER_STOPPED = 2,
    TARGET_LOST_STOPPED = 3
};

struct FollowMeOutput {
    FollowMeState state{FollowMeState::AWAITING_ACTIVATION_GESTURE};
    int active_target_id{-1};
    VelocityCommand velocity{};
    bool target_lost_triggered{false};
};

class FollowMeController {
public:
    explicit FollowMeController(FollowMeConfig config = {});

    void reset();
    void setConfig(const FollowMeConfig& config) { config_ = config; }
    const FollowMeConfig& config() const { return config_; }
    FollowMeState state() const { return state_; }
    int activeTargetId() const { return active_target_id_; }

    FollowMeOutput update(const PerceptionBundle& perception, TimestampMs now_ms);

private:
    FollowMeConfig config_;
    FollowMeState state_{FollowMeState::AWAITING_ACTIVATION_GESTURE};
    int active_target_id_{-1};
    TimestampMs last_target_seen_ms_{0};
};

} // namespace agroadas
