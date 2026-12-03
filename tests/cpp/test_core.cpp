#include "agroadas/coverage_planner.hpp"
#include "agroadas/follow_me.hpp"
#include "agroadas/hardware_abstraction.hpp"
#include "agroadas/protocol.hpp"
#include "agroadas/safety_supervisor.hpp"
#include "agroadas/task_manager.hpp"
#include "../../firmware/mcu_interface.hpp"

#include <cassert>
#include <cmath>
#include <iostream>
#include <string>

using namespace agroadas;

namespace {

SensorSnapshot healthySensors(TimestampMs now_ms, bool hw_estop = false) {
    SensorSnapshot s{};
    s.camera.valid = true;
    s.camera.timestamp_ms = now_ms;
    s.wheel_odom.valid = true;
    s.wheel_odom.timestamp_ms = now_ms;
    s.imu.valid = true;
    s.imu.timestamp_ms = now_ms;
    s.battery = BatteryState{24.4, 82.0, false, true, now_ms};
    s.hardware_estop_engaged = hw_estop;
    s.mcu_heartbeat_ms = now_ms;
    return s;
}

RobotPoseEstimate healthyPose(TimestampMs now_ms, ScaleMode scale = ScaleMode::METRIC) {
    RobotPoseEstimate p{};
    p.pose = {0.0, 0.0, 0.0};
    p.scale_mode = scale;
    p.timestamp_ms = now_ms;
    p.valid = true;
    return p;
}

PerceptionBundle healthyPerception(TimestampMs now_ms) {
    PerceptionBundle b{};
    b.timestamp_ms = now_ms;
    b.valid = true;
    return b;
}

void testGestureAndVoiceStopPreemptionAndLatch() {
    SimulatedVehicleController vehicle;
    SimulatedToolController mower(ToolType::MOWER, 250);
    TaskManager tm(vehicle, mower);

    TimestampMs t = 1000;
    auto p = healthyPerception(t);
    tm.step(t, healthySensors(t), healthyPose(t), p, t, true);

    Polygon2D area{{{0, 0}, {5, 0}, {5, 3}, {0, 3}}};
    std::string err;
    assert(tm.selectAndStartCoverageTask(TaskType::MOWING, area, CoverageTaskConfig::MowingDefault(), t, err));

    t += 100;
    p = healthyPerception(t);
    tm.step(t, healthySensors(t), healthyPose(t), p, t, true);
    assert(tm.taskState() == TaskState::ACTIVE);
    assert(mower.state() == ToolState::ACTIVE);

    // 1. Open-palm STOP gesture overrides active mowing immediately
    t += 100;
    p = healthyPerception(t);
    p.gestures.push_back(HandGestureEvent{HandGestureType::OPEN_PALM_STOP, 1, 0.90, t});
    tm.step(t, healthySensors(t), healthyPose(t), p, t, true);

    assert(tm.safety().isStopLatched());
    assert(tm.taskState() == TaskState::STOPPED_LATCHED);
    assert(vehicle.isStopped());
    assert(mower.state() == ToolState::STOPPING);

    // Restart must be rejected while tool is still spinning down
    std::string reason;
    assert(!tm.requestAuthorizedRestart("AGROADAS_AUTHORIZED_RESET", t, reason));

    // Wait for tool spin-down (> 250ms)
    t += 300;
    p = healthyPerception(t);
    tm.step(t, healthySensors(t), healthyPose(t), p, t, true);
    assert(mower.state() == ToolState::SAFE_STOPPED);
    assert(tm.safety().isStopLatched());

    // Wrong key rejected
    assert(!tm.requestAuthorizedRestart("INVALID", t, reason));
    assert(tm.safety().isStopLatched());

    // Valid key + healthy preflight succeeds
    assert(tm.requestAuthorizedRestart("AGROADAS_AUTHORIZED_RESET", t, reason));
    assert(!tm.safety().isStopLatched());
    assert(tm.taskState() == TaskState::IDLE);

    // 2. Spoken STOP preempts Follow Me
    assert(tm.selectAndStartFollowMe(t, err));
    t += 100;
    p = healthyPerception(t);
    p.voice_commands.push_back(VoiceCommandEvent{VoiceCommandType::STOP, 0.85, t});
    tm.step(t, healthySensors(t), healthyPose(t), p, t, true);
    assert(tm.safety().isStopLatched());
    assert(tm.safety().status().last_stop_source == StopSource::VOICE_STOP);
    assert(vehicle.isStopped());
    std::cout << "[PASS] testGestureAndVoiceStopPreemptionAndLatch\n";
}

void testWatchdogsStaleDataAndCommsLoss() {
    SimulatedVehicleController vehicle;
    SimulatedToolController plow(ToolType::PLOW, 100);
    TaskManager tm(vehicle, plow);

    TimestampMs t = 1000;
    tm.step(t, healthySensors(t), healthyPose(t), healthyPerception(t), t, true);

    std::string err;
    assert(tm.selectAndStartFollowMe(t, err));

    // Stale perception (> 500 ms) triggers FAULT and stops vehicle
    PerceptionBundle stale = healthyPerception(t);
    stale.valid = false;
    t += 650;
    tm.step(t, healthySensors(t), healthyPose(t), stale, t, true);
    assert(tm.safety().isFaultActive());
    assert(tm.safety().status().active_fault == FaultCode::PERCEPTION_STALE);
    assert(vehicle.isStopped());

    // Recover with fresh perception + authorized restart
    t += 100;
    tm.step(t, healthySensors(t), healthyPose(t), healthyPerception(t), t, true);
    std::string reason;
    assert(tm.requestAuthorizedRestart("AGROADAS_AUTHORIZED_RESET", t, reason));

    // Comms loss (> 2000 ms) enters COMMS_TIMEOUT fault
    const TimestampMs last_comms = t;
    t += 2500;
    tm.step(t, healthySensors(t), healthyPose(t), healthyPerception(t), last_comms, true);
    assert(tm.safety().isFaultActive());
    assert(tm.safety().status().active_fault == FaultCode::COMMS_TIMEOUT);
    assert(vehicle.isStopped());

    // Hardware E-STOP overrides everything and blocks restart while engaged
    t += 100;
    tm.step(t, healthySensors(t, true), healthyPose(t), healthyPerception(t), t, true);
    assert(tm.safety().status().active_fault == FaultCode::HARDWARE_ESTOP_ACTIVE);
    assert(!tm.requestAuthorizedRestart("AGROADAS_AUTHORIZED_RESET", t, reason));
    std::cout << "[PASS] testWatchdogsStaleDataAndCommsLoss\n";
}

void testFollowMeActivationDistanceAndTargetLoss() {
    FollowMeConfig cfg{};
    cfg.target_distance_m = 2.0;
    cfg.target_loss_timeout_ms = 500;
    FollowMeController fm(cfg);

    TimestampMs t = 1000;
    PerceptionBundle p = healthyPerception(t);
    p.persons.push_back(TrackedPerson{42, {}, 4.0, 0.2, 0.0, 0.8, 0.9, false, t});

    // Without explicit activation gesture, robot must NOT move
    auto out = fm.update(p, t);
    assert(out.state == FollowMeState::AWAITING_ACTIVATION_GESTURE);
    assert(out.velocity.linear_mps == 0.0);

    // Explicit FOLLOW_ACTIVATE gesture locks target 42
    t += 100;
    p.timestamp_ms = t;
    p.gestures.push_back(HandGestureEvent{HandGestureType::FOLLOW_ACTIVATE, 42, 0.92, t});
    out = fm.update(p, t);
    assert(out.state == FollowMeState::TRACKING);
    assert(out.active_target_id == 42);

    // Next frame: user at 4.0m moving -> robot moves forward
    t += 100;
    p.timestamp_ms = t;
    p.gestures.clear();
    out = fm.update(p, t);
    assert(out.velocity.linear_mps > 0.1);

    // User stops at target distance (2.0m) -> robot stops
    t += 100;
    p.timestamp_ms = t;
    p.persons[0].estimated_distance_m = 2.0;
    p.persons[0].is_stationary = true;
    p.persons[0].velocity_mps = 0.0;
    out = fm.update(p, t);
    assert(out.state == FollowMeState::USER_STOPPED);
    assert(out.velocity.linear_mps == 0.0);

    // Target disappears for > timeout -> safe stop
    t += 600;
    p.timestamp_ms = t;
    p.persons.clear();
    out = fm.update(p, t);
    assert(out.state == FollowMeState::TARGET_LOST_STOPPED);
    assert(out.target_lost_triggered);
    assert(out.velocity.linear_mps == 0.0);
    std::cout << "[PASS] testFollowMeActivationDistanceAndTargetLoss\n";
}

void testCoveragePlannerAllThreeTasksAndScaleCheck() {
    CoveragePlanner planner;
    Polygon2D yard{{{0.0, 0.0}, {6.0, 0.0}, {6.0, 4.0}, {0.0, 4.0}}};

    auto plow_plan = planner.generatePlan(yard, CoverageTaskConfig::PlowingDefault());
    auto mow_plan = planner.generatePlan(yard, CoverageTaskConfig::MowingDefault());
    auto snow_plan = planner.generatePlan(yard, CoverageTaskConfig::SnowRemovalDefault());

    assert(plow_plan.valid && plow_plan.total_passes >= 5 && plow_plan.tool_type == ToolType::PLOW);
    assert(mow_plan.valid && mow_plan.total_passes >= 4 && mow_plan.tool_type == ToolType::MOWER);
    assert(snow_plan.valid && snow_plan.total_passes >= 3 && snow_plan.tool_type == ToolType::SNOW_PLOW);
    assert(plow_plan.total_passes > snow_plan.total_passes);

    // Metric scale enforcement: RELATIVE monocular pose must reject coverage task start
    SimulatedVehicleController vehicle;
    SimulatedToolController snow_tool(ToolType::SNOW_PLOW, 150);
    TaskManager tm(vehicle, snow_tool);
    TimestampMs t = 1000;
    tm.step(t, healthySensors(t), healthyPose(t, ScaleMode::RELATIVE), healthyPerception(t), t, true);
    std::string err;
    assert(!tm.selectAndStartCoverageTask(TaskType::SNOW_REMOVAL, yard,
                                          CoverageTaskConfig::SnowRemovalDefault(), t, err));
    std::cout << "[PASS] testCoveragePlannerAllThreeTasksAndScaleCheck\n";
}

void testProtocolRoundTripAndChecksum() {
    AndroidCommand cmd{};
    std::string err;
    const std::string json =
        R"({"protocol_version":"1.0","command":"START_COVERAGE","task":"PLOWING","timestamp_ms":12345,"work_area":[[0.0,0.0],[5.0,0.0],[5.0,4.0],[0.0,4.0]]})";
    assert(parseAndroidCommandJson(json, cmd, err));
    assert(cmd.type == AndroidCommandType::START_COVERAGE);
    assert(cmd.task_type == TaskType::PLOWING);
    assert(cmd.work_area.vertices.size() == 4);

    assert(!parseAndroidCommandJson(R"({"protocol_version":"9.9","command":"STOP"})", cmd, err));

    std::string frame = encodeMcuCommandFrame(7, VelocityCommand{0.5, -0.2, 0.0, 1000},
                                              ToolCommand{ToolType::PLOW, true, 0.8, -0.1, false, 1000}, false);
    assert(verifyMcuFrameChecksum(frame));
    frame[5] = (frame[5] == '1') ? '2' : '1';
    assert(!verifyMcuFrameChecksum(frame));

    // Verify MCU independent hardware E-STOP and watchdog safety logic
    agroadas_mcu::McuActuatorCommand mcu_cmd{1, 500, 0, 2, true, false, true};
    auto ok_out = agroadas_mcu::evaluateMcuSafety(1200, 1000, false, mcu_cmd);
    assert(!ok_out.safe_state_active && ok_out.motor_linear_mmps == 500 && ok_out.tool_relay_energized);
    auto estop_out = agroadas_mcu::evaluateMcuSafety(1200, 1000, true, mcu_cmd);
    assert(estop_out.safe_state_active && estop_out.motor_linear_mmps == 0 && !estop_out.tool_relay_energized);
    auto wd_out = agroadas_mcu::evaluateMcuSafety(1600, 1000, false, mcu_cmd);
    assert(wd_out.safe_state_active && wd_out.motor_linear_mmps == 0 && !wd_out.tool_relay_energized);

    std::cout << "[PASS] testProtocolRoundTripAndChecksum\n";
}

} // namespace

int main() {
    testGestureAndVoiceStopPreemptionAndLatch();
    testWatchdogsStaleDataAndCommsLoss();
    testFollowMeActivationDistanceAndTargetLoss();
    testCoveragePlannerAllThreeTasksAndScaleCheck();
    testProtocolRoundTripAndChecksum();
    std::cout << "\nALL C++ CORE & SAFETY TESTS PASSED.\n";
    return 0;
}
