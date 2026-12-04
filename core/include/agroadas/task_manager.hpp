#pragma once

#include "agroadas/coverage_planner.hpp"
#include "agroadas/follow_me.hpp"
#include "agroadas/hardware_abstraction.hpp"
#include "agroadas/rssi_localizer.hpp"
#include "agroadas/safety_supervisor.hpp"
#include "agroadas/sensors.hpp"
#include "agroadas/world_model.hpp"

#include <string>

namespace agroadas {

struct SystemTelemetry {
    TimestampMs timestamp_ms{0};
    TaskType active_task{TaskType::NONE};
    TaskState task_state{TaskState::IDLE};
    RobotPoseEstimate pose{};
    LocalizationResult localization{};
    VelocityCommand commanded_velocity{};
    ToolType attached_tool{ToolType::NONE};
    ToolState tool_state{ToolState::SAFE_STOPPED};
    BatteryState battery{};
    SafetyStatus safety{};
    FollowMeState follow_state{FollowMeState::AWAITING_ACTIVATION_GESTURE};
    int follow_target_id{-1};
    double work_progress_percent{0.0};
    size_t completed_waypoints{0};
    size_t total_waypoints{0};
};

class TaskManager {
public:
    TaskManager(IVehicleController& vehicle,
                IToolController& tool,
                SafetyConfig safety_cfg = {},
                FollowMeConfig follow_cfg = {});

    // Task lifecycle API (called from Android protocol or CLI/simulation)
    bool selectAndStartFollowMe(TimestampMs now_ms, std::string& out_error);
    bool selectAndStartCoverageTask(TaskType task_type,
                                    const Polygon2D& work_area,
                                    const CoverageTaskConfig& config,
                                    TimestampMs now_ms,
                                    std::string& out_error);
    bool pauseTask(TimestampMs now_ms);
    bool resumeTask(TimestampMs now_ms, std::string& out_error);
    bool cancelTask(TimestampMs now_ms);

    // High-priority STOP entry point (bypasses normal task scheduling)
    void immediateStop(StopSource source, TimestampMs now_ms, const std::string& reason);

    // Explicit validated restart after STOPPED_LATCHED or FAULT
    bool requestAuthorizedRestart(const std::string& auth_key,
                                  TimestampMs now_ms,
                                  std::string& out_reason);

    // Periodic deterministic control tick
    void step(TimestampMs now_ms,
              const SensorSnapshot& sensors,
              const RobotPoseEstimate& pose,
              const PerceptionBundle& perception,
              TimestampMs last_comms_ms,
              bool comms_required);

    void setLocalizationResult(const LocalizationResult& loc) { latest_localization_ = loc; }
    const LocalizationResult& localizationResult() const { return latest_localization_; }

    const WorldModel& worldModel() const { return world_model_; }
    const SafetySupervisor& safety() const { return safety_; }
    const CoveragePlan& activePlan() const { return active_plan_; }
    TaskType activeTask() const { return active_task_; }
    TaskState taskState() const { return task_state_; }
    SystemTelemetry telemetry(TimestampMs now_ms) const;

private:
    void enforceSafeStopOutputs(TimestampMs now_ms);

    IVehicleController& vehicle_;
    IToolController& tool_;
    WorldModel world_model_;
    SafetySupervisor safety_;
    FollowMeController follow_me_;
    CoveragePlanner coverage_planner_;

    TaskType active_task_{TaskType::NONE};
    TaskState task_state_{TaskState::IDLE};
    CoverageTaskConfig active_coverage_cfg_{};
    CoveragePlan active_plan_{};
    size_t current_waypoint_idx_{0};

    TimestampMs last_perception_ms_{0};
    bool last_perception_valid_{false};
    TimestampMs last_localization_ms_{0};
    bool last_localization_valid_{false};
    TimestampMs last_mcu_ms_{0};
    bool last_hw_estop_{false};
    TimestampMs last_comms_ms_{0};
    bool last_comms_required_{false};
    LocalizationResult latest_localization_{};
};

} // namespace agroadas
