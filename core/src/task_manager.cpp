#include "agroadas/task_manager.hpp"
#include "agroadas/logger.hpp"

#include <cmath>

namespace agroadas {

TaskManager::TaskManager(IVehicleController& vehicle,
                         IToolController& tool,
                         SafetyConfig safety_cfg,
                         FollowMeConfig follow_cfg)
    : vehicle_(vehicle),
      tool_(tool),
      safety_(std::move(safety_cfg)),
      follow_me_(follow_cfg) {}

bool TaskManager::selectAndStartFollowMe(TimestampMs now_ms, std::string& out_error) {
    if (!safety_.allowsMotion()) {
        out_error = "Cannot start Follow Me while STOP is latched or fault is active";
        return false;
    }
    tool_.requestSafeShutdown(now_ms);
    follow_me_.reset();
    active_plan_ = {};
    current_waypoint_idx_ = 0;
    active_task_ = TaskType::FOLLOW_ME;
    task_state_ = TaskState::ACTIVE;
    Logger::instance().log(LogLevel::INFO, "TaskManager", "Started FOLLOW_ME (awaiting activation gesture)");
    return true;
}

bool TaskManager::selectAndStartCoverageTask(TaskType task_type,
                                             const Polygon2D& work_area,
                                             const CoverageTaskConfig& config,
                                             TimestampMs now_ms,
                                             std::string& out_error) {
    if (!safety_.allowsMotion()) {
        out_error = "Cannot start coverage task while STOP is latched or fault is active";
        return false;
    }
    if (task_type != TaskType::PLOWING && task_type != TaskType::MOWING && task_type != TaskType::SNOW_REMOVAL) {
        out_error = "TaskType is not a coverage task";
        return false;
    }
    if (config.require_metric_scale && world_model_.pose().valid &&
        world_model_.pose().scale_mode != ScaleMode::METRIC) {
        out_error = "Metric localization scale required for coverage task (current scale is relative/unknown)";
        return false;
    }
    if (tool_.attachedTool() != config.required_tool) {
        out_error = std::string("Attached tool ") + to_string(tool_.attachedTool()) +
                    " does not match required tool " + to_string(config.required_tool);
        return false;
    }

    CoveragePlan plan = coverage_planner_.generatePlan(work_area, config);
    if (!plan.valid) {
        out_error = plan.error_message;
        return false;
    }

    active_coverage_cfg_ = config;
    active_plan_ = std::move(plan);
    current_waypoint_idx_ = 0;
    world_model_.setWorkArea(work_area);
    world_model_.setPlannedRoute(active_plan_.waypoints);
    active_task_ = task_type;
    task_state_ = TaskState::ACTIVE;

    Logger::instance().log(LogLevel::INFO, "TaskManager",
                           std::string("Started ") + to_string(task_type) +
                           " with " + std::to_string(active_plan_.total_passes) + " passes, " +
                           std::to_string(active_plan_.waypoints.size()) + " waypoints");
    (void)now_ms;
    return true;
}

bool TaskManager::pauseTask(TimestampMs now_ms) {
    if (task_state_ != TaskState::ACTIVE) {
        return false;
    }
    task_state_ = TaskState::PAUSED;
    enforceSafeStopOutputs(now_ms);
    return true;
}

bool TaskManager::resumeTask(TimestampMs now_ms, std::string& out_error) {
    if (!safety_.allowsMotion()) {
        out_error = "Cannot resume while STOP is latched or fault is active";
        return false;
    }
    if (task_state_ != TaskState::PAUSED) {
        out_error = "Task is not paused";
        return false;
    }
    task_state_ = TaskState::ACTIVE;
    (void)now_ms;
    return true;
}

bool TaskManager::cancelTask(TimestampMs now_ms) {
    enforceSafeStopOutputs(now_ms);
    active_task_ = TaskType::NONE;
    active_plan_ = {};
    current_waypoint_idx_ = 0;
    follow_me_.reset();
    if (!safety_.isStopLatched() && !safety_.isFaultActive()) {
        task_state_ = TaskState::IDLE;
    }
    return true;
}

void TaskManager::immediateStop(StopSource source, TimestampMs now_ms, const std::string& reason) {
    // High-priority path: preempts all tasks, cancels navigation, stops motion & tool, latches STOP.
    safety_.triggerImmediateStop(source, now_ms, reason);
    enforceSafeStopOutputs(now_ms);
    active_task_ = TaskType::NONE;
    active_plan_ = {};
    current_waypoint_idx_ = 0;
    follow_me_.reset();
    task_state_ = safety_.isFaultActive() ? TaskState::FAULT : TaskState::STOPPED_LATCHED;
}

bool TaskManager::requestAuthorizedRestart(const std::string& auth_key,
                                           TimestampMs now_ms,
                                           std::string& out_reason) {
    const auto& cfg = safety_.config();
    RestartPreflightState preflight{};
    preflight.hardware_estop_clear = !last_hw_estop_;
    preflight.vehicle_stopped = vehicle_.isStopped();
    preflight.tool_safe_stopped = (tool_.state() == ToolState::SAFE_STOPPED);
    preflight.perception_fresh = last_perception_valid_ && last_perception_ms_ > 0 &&
                                 (now_ms - last_perception_ms_) <= cfg.perception_timeout_ms;
    preflight.localization_fresh = last_localization_valid_ && last_localization_ms_ > 0 &&
                                   (now_ms - last_localization_ms_) <= cfg.localization_timeout_ms;
    preflight.mcu_healthy = last_mcu_ms_ > 0 && (now_ms - last_mcu_ms_) <= cfg.mcu_timeout_ms;
    preflight.comms_healthy = !last_comms_required_ ||
                              (last_comms_ms_ > 0 && (now_ms - last_comms_ms_) <= cfg.comms_timeout_ms);

    if (!safety_.requestAuthorizedRestart(auth_key, preflight, now_ms, out_reason)) {
        return false;
    }

    task_state_ = TaskState::IDLE;
    active_task_ = TaskType::NONE;
    return true;
}

void TaskManager::step(TimestampMs now_ms,
                       const SensorSnapshot& sensors,
                       const RobotPoseEstimate& pose,
                       const PerceptionBundle& perception,
                       TimestampMs last_comms_ms,
                       bool comms_required) {
    // 1. Advance tool mechanical state (e.g. spin-down timer)
    tool_.tick(now_ms);

    // 2. Record sensor & freshness metadata
    last_hw_estop_ = sensors.hardware_estop_engaged;
    if (sensors.mcu_heartbeat_ms > 0) {
        last_mcu_ms_ = sensors.mcu_heartbeat_ms;
    }
    if (perception.valid) {
        last_perception_ms_ = perception.timestamp_ms;
    }
    last_perception_valid_ = perception.valid;
    if (pose.valid) {
        last_localization_ms_ = pose.timestamp_ms;
    }
    last_localization_valid_ = pose.valid;
    last_comms_ms_ = last_comms_ms;
    last_comms_required_ = comms_required;

    world_model_.updatePose(pose);
    world_model_.updatePerception(perception);
    world_model_.updateBattery(sensors.battery);

    // 3. HIGH-PRIORITY STOP PATH — always checked before any task logic
    if (safety_.processHighPriorityEvents(perception, sensors.hardware_estop_engaged, now_ms)) {
        enforceSafeStopOutputs(now_ms);
        active_task_ = TaskType::NONE;
        active_plan_ = {};
        current_waypoint_idx_ = 0;
        follow_me_.reset();
        task_state_ = safety_.isFaultActive() ? TaskState::FAULT : TaskState::STOPPED_LATCHED;
        return;
    }

    // 4. Watchdogs & stale-data protection
    const bool motion_requested = (task_state_ == TaskState::ACTIVE);
    safety_.evaluateWatchdogs(now_ms,
                              last_perception_ms_,
                              last_perception_valid_,
                              last_localization_ms_,
                              last_localization_valid_,
                              last_comms_ms,
                              comms_required,
                              last_mcu_ms_,
                              tool_.state(),
                              sensors.battery,
                              motion_requested);

    if (!safety_.allowsMotion()) {
        enforceSafeStopOutputs(now_ms);
        task_state_ = safety_.isFaultActive() ? TaskState::FAULT : TaskState::STOPPED_LATCHED;
        return;
    }

    if (task_state_ != TaskState::ACTIVE) {
        enforceSafeStopOutputs(now_ms);
        return;
    }

    // 5. Obstacle clearance guard
    if (world_model_.nearestObstacleDistanceM() < safety_.config().min_obstacle_clearance_m) {
        enforceSafeStopOutputs(now_ms);
        Logger::instance().log(LogLevel::WARN, "TaskManager", "Obstacle within minimum clearance; holding stop");
        return;
    }

    // 6. Execute active task deterministically
    if (active_task_ == TaskType::FOLLOW_ME) {
        tool_.requestSafeShutdown(now_ms);
        FollowMeOutput fm = follow_me_.update(perception, now_ms);
        if (fm.target_lost_triggered) {
            vehicle_.emergencyStop(now_ms);
            Logger::instance().log(LogLevel::SAFETY, "TaskManager", "Follow Me target lost; safe stop engaged");
            return;
        }
        vehicle_.applyVelocityCommand(fm.velocity);
        return;
    }

    // Coverage tasks: PLOWING / MOWING / SNOW_REMOVAL
    if (active_task_ == TaskType::PLOWING ||
        active_task_ == TaskType::MOWING ||
        active_task_ == TaskType::SNOW_REMOVAL) {
        if (active_coverage_cfg_.require_metric_scale && pose.scale_mode != ScaleMode::METRIC) {
            enforceSafeStopOutputs(now_ms);
            safety_.triggerImmediateStop(StopSource::SAFETY_WATCHDOG, now_ms,
                                         "Lost metric scale during coverage task");
            task_state_ = TaskState::STOPPED_LATCHED;
            return;
        }

        if (current_waypoint_idx_ >= active_plan_.waypoints.size()) {
            enforceSafeStopOutputs(now_ms);
            task_state_ = TaskState::COMPLETED;
            world_model_.setCompletedWaypoints(active_plan_.waypoints.size());
            return;
        }

        const Waypoint2D& wp = active_plan_.waypoints[current_waypoint_idx_];
        const double dist = std::hypot(wp.x - pose.pose.x, wp.y - pose.pose.y);
        if (dist <= 0.25) {
            ++current_waypoint_idx_;
            world_model_.setCompletedWaypoints(current_waypoint_idx_);
            if (current_waypoint_idx_ >= active_plan_.waypoints.size()) {
                enforceSafeStopOutputs(now_ms);
                task_state_ = TaskState::COMPLETED;
                return;
            }
        }

        const Waypoint2D& target = active_plan_.waypoints[current_waypoint_idx_];
        VelocityCommand cmd = coverage_planner_.computeTrackingCommand(
            pose.pose, target, active_coverage_cfg_.work_speed_mps, 1.0, now_ms);
        vehicle_.applyVelocityCommand(cmd);

        ToolCommand tcmd{};
        tcmd.tool = active_coverage_cfg_.required_tool;
        tcmd.engage = target.tool_active;
        tcmd.intensity = target.tool_active ? active_coverage_cfg_.tool_intensity : 0.0;
        tcmd.height_m = target.tool_active ? active_coverage_cfg_.tool_height_m : 0.20;
        tcmd.emergency_shutdown = false;
        tcmd.timestamp_ms = now_ms;
        tool_.applyToolCommand(tcmd, now_ms);
    }
}

void TaskManager::enforceSafeStopOutputs(TimestampMs now_ms) {
    vehicle_.emergencyStop(now_ms);
    tool_.requestSafeShutdown(now_ms);
}

SystemTelemetry TaskManager::telemetry(TimestampMs now_ms) const {
    SystemTelemetry t{};
    t.timestamp_ms = now_ms;
    t.active_task = active_task_;
    t.task_state = task_state_;
    t.pose = world_model_.pose();
    t.localization = latest_localization_;
    t.commanded_velocity = vehicle_.lastAppliedCommand();
    t.attached_tool = tool_.attachedTool();
    t.tool_state = tool_.state();
    t.battery = world_model_.battery();
    t.safety = safety_.status();
    t.follow_state = follow_me_.state();
    t.follow_target_id = follow_me_.activeTargetId();
    t.work_progress_percent = world_model_.workProgress().completion_percent();
    t.completed_waypoints = world_model_.workProgress().completed_waypoints;
    t.total_waypoints = world_model_.workProgress().planned_route.size();
    return t;
}

} // namespace agroadas
