#include "agroadas/coverage_planner.hpp"
#include "agroadas/hardware_abstraction.hpp"
#include "agroadas/protocol.hpp"
#include "agroadas/task_manager.hpp"

#include <cmath>
#include <iostream>
#include <string>

using namespace agroadas;

namespace {

void integrateRobotPose(RobotPoseEstimate& pose, const VelocityCommand& cmd, double dt_s, TimestampMs now_ms) {
    pose.pose.x += cmd.linear_mps * std::cos(pose.pose.yaw) * dt_s;
    pose.pose.y += cmd.linear_mps * std::sin(pose.pose.yaw) * dt_s;
    pose.pose.yaw += cmd.angular_radps * dt_s;
    pose.timestamp_ms = now_ms;
    pose.scale_mode = ScaleMode::METRIC;
    pose.valid = true;
}

SensorSnapshot makeHealthySensors(TimestampMs now_ms) {
    SensorSnapshot s{};
    s.camera.valid = true;
    s.camera.timestamp_ms = now_ms;
    s.camera.width = 640;
    s.camera.height = 480;
    s.wheel_odom.valid = true;
    s.wheel_odom.timestamp_ms = now_ms;
    s.imu.valid = true;
    s.imu.timestamp_ms = now_ms;
    s.battery = BatteryState{24.6, 86.0, false, true, now_ms};
    s.hardware_estop_engaged = false;
    s.mcu_heartbeat_ms = now_ms;
    return s;
}

} // namespace

int main() {
    std::cout << "=== AgroADAS Simulated End-to-End Demonstration ===\n\n";

    SimulatedVehicleController vehicle(1.2, 1.0);
    SimulatedToolController mower(ToolType::MOWER, 300); // 300 ms mechanical blade spin-down
    TaskManager manager(vehicle, mower);

    RobotPoseEstimate pose{};
    pose.pose = {0.0, 0.0, 0.0};
    pose.scale_mode = ScaleMode::METRIC;
    pose.timestamp_ms = 1000;
    pose.valid = true;

    TimestampMs now_ms = 1000;
    std::string err;

    // -------------------------------------------------------------------------
    // 1. Follow Me with explicit activation gesture, tracking, and spoken STOP
    // -------------------------------------------------------------------------
    std::cout << "[Demo 1] Follow Me + Gesture Activation + Spoken STOP override\n";
    PerceptionBundle p{};
    p.timestamp_ms = now_ms;
    p.valid = true;
    manager.step(now_ms, makeHealthySensors(now_ms), pose, p, now_ms, true);

    if (!manager.selectAndStartFollowMe(now_ms, err)) {
        std::cerr << "Failed to start Follow Me: " << err << "\n";
        return 1;
    }

    // Person #7 detected at 3.5m performing FOLLOW_ACTIVATE gesture
    now_ms += 100;
    pose.timestamp_ms = now_ms;
    p.timestamp_ms = now_ms;
    p.persons = {TrackedPerson{7, {280, 120, 80, 200}, 3.5, 0.2, 0.05, 0.6, 0.92, false, now_ms}};
    p.gestures = {HandGestureEvent{HandGestureType::FOLLOW_ACTIVATE, 7, 0.90, now_ms}};
    manager.step(now_ms, makeHealthySensors(now_ms), pose, p, now_ms, true);

    // Step forward while tracking person
    p.gestures.clear();
    for (int i = 0; i < 5; ++i) {
        now_ms += 100;
        pose.timestamp_ms = now_ms;
        p.timestamp_ms = now_ms;
        p.persons[0].last_seen_ms = now_ms;
        manager.step(now_ms, makeHealthySensors(now_ms), pose, p, now_ms, true);
        integrateRobotPose(pose, vehicle.lastAppliedCommand(), 0.1, now_ms);
    }
    auto t1 = manager.telemetry(now_ms);
    std::cout << "  Tracking active: v=" << t1.commanded_velocity.linear_mps
              << " m/s, pose=(" << pose.pose.x << ", " << pose.pose.y << ")\n";

    // High-priority spoken STOP preempts Follow Me
    now_ms += 100;
    pose.timestamp_ms = now_ms;
    p.timestamp_ms = now_ms;
    p.voice_commands = {VoiceCommandEvent{VoiceCommandType::STOP, 0.95, now_ms}};
    manager.step(now_ms, makeHealthySensors(now_ms), pose, p, now_ms, true);
    auto t_stop = manager.telemetry(now_ms);
    std::cout << "  After spoken STOP -> state=" << to_string(t_stop.task_state)
              << ", latched=" << (t_stop.safety.stop_latched ? "true" : "false")
              << ", v=" << t_stop.commanded_velocity.linear_mps << " m/s\n";

    // Unauthorized restart must fail
    std::string reject_reason;
    bool ok = manager.requestAuthorizedRestart("WRONG_KEY", now_ms, reject_reason);
    std::cout << "  Unauthorized restart allowed? " << (ok ? "YES (BUG)" : "NO")
              << " (" << reject_reason << ")\n";

    // Authorized restart with fresh healthy telemetry succeeds
    p.voice_commands.clear();
    now_ms += 100;
    pose.timestamp_ms = now_ms;
    p.timestamp_ms = now_ms;
    manager.step(now_ms, makeHealthySensors(now_ms), pose, p, now_ms, true);
    ok = manager.requestAuthorizedRestart("AGROADAS_AUTHORIZED_RESET", now_ms, reject_reason);
    std::cout << "  Authorized restart allowed? " << (ok ? "YES" : "NO") << "\n\n";

    // -------------------------------------------------------------------------
    // 2. Coverage Planning & Execution (Mowing) + Open-Palm Gesture STOP
    // -------------------------------------------------------------------------
    std::cout << "[Demo 2] Mowing Coverage Planning + Execution + Open-Palm Gesture STOP\n";
    Polygon2D lawn{{{0.0, 0.0}, {4.0, 0.0}, {4.0, 2.5}, {0.0, 2.5}}};
    auto mow_cfg = CoverageTaskConfig::MowingDefault();
    if (!manager.selectAndStartCoverageTask(TaskType::MOWING, lawn, mow_cfg, now_ms, err)) {
        std::cerr << "Failed to start Mowing: " << err << "\n";
        return 1;
    }

    const auto& plan = manager.activePlan();
    std::cout << "  Generated mowing plan: passes=" << plan.total_passes
              << ", waypoints=" << plan.waypoints.size()
              << ", length=" << plan.estimated_length_m << " m\n";

    // Execute 15 ticks of mowing
    for (int i = 0; i < 15; ++i) {
        now_ms += 100;
        p.timestamp_ms = now_ms;
        manager.step(now_ms, makeHealthySensors(now_ms), pose, p, now_ms, true);
        integrateRobotPose(pose, vehicle.lastAppliedCommand(), 0.1, now_ms);
    }

    auto t_mow = manager.telemetry(now_ms);
    std::cout << "  Mid-task tool state=" << to_string(t_mow.tool_state)
              << ", progress=" << t_mow.work_progress_percent << "%\n";

    // Open-palm STOP gesture during active mowing
    now_ms += 100;
    p.timestamp_ms = now_ms;
    p.gestures = {HandGestureEvent{HandGestureType::OPEN_PALM_STOP, 7, 0.91, now_ms}};
    manager.step(now_ms, makeHealthySensors(now_ms), pose, p, now_ms, true);
    std::cout << "  Immediate post-gesture-STOP tool state=" << to_string(mower.state())
              << " (non-zero mechanical spin-down)\n";

    // Advance 350 ms for mechanical spin-down to finish
    p.gestures.clear();
    now_ms += 350;
    p.timestamp_ms = now_ms;
    manager.step(now_ms, makeHealthySensors(now_ms), pose, p, now_ms, true);
    std::cout << "  After 350ms spin-down tool state=" << to_string(mower.state()) << "\n\n";

    // -------------------------------------------------------------------------
    // 3. Protocol Serialization (Android JSON + Microcontroller Checksum Frame)
    // -------------------------------------------------------------------------
    std::cout << "[Demo 3] Protocol Output Sample\n";
    auto final_tel = manager.telemetry(now_ms);
    std::cout << "  Android JSON: " << serializeTelemetryJson(final_tel, manager.worldModel()) << "\n";
    std::string mcu_frame = encodeMcuCommandFrame(42, vehicle.lastAppliedCommand(),
                                                  ToolCommand::SafeStop(ToolType::MOWER, now_ms), true);
    std::cout << "  MCU Frame:    " << mcu_frame;
    std::cout << "  Checksum OK:  " << (verifyMcuFrameChecksum(mcu_frame) ? "true" : "false") << "\n";

    return 0;
}
