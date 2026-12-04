#include "agroadas/coverage_planner.hpp"
#include "agroadas/follow_me.hpp"
#include "agroadas/hardware_abstraction.hpp"
#include "agroadas/preflight_gate.hpp"
#include "agroadas/protocol.hpp"
#include "agroadas/rssi_localizer.hpp"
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

    // CAPTURE_IMAGE & FETCH_IMAGE validation
    AndroidCommand cap_cmd{};
    assert(parseAndroidCommandJson(
        R"({"protocol_version":"1.0","command":"CAPTURE_IMAGE","request_id":"cap_2026-01_001","timestamp_ms":999})",
        cap_cmd, err));
    assert(cap_cmd.type == AndroidCommandType::CAPTURE_IMAGE);
    assert(cap_cmd.request_id == "cap_2026-01_001");
    assert(parseAndroidCommandJson(
        R"({"protocol_version":"1.0","command":"FETCH_IMAGE","request_id":"cap_2026-01_001","timestamp_ms":1000})",
        cap_cmd, err));
    assert(cap_cmd.type == AndroidCommandType::FETCH_IMAGE);
    assert(cap_cmd.request_id == "cap_2026-01_001");
    assert(!parseAndroidCommandJson(
        R"({"protocol_version":"1.0","command":"CAPTURE_IMAGE","timestamp_ms":999})", cap_cmd, err));
    assert(!parseAndroidCommandJson(
        R"({"protocol_version":"1.0","command":"CAPTURE_IMAGE","request_id":"bad;rm -rf /","timestamp_ms":999})",
        cap_cmd, err));
    assert(!parseAndroidCommandJson(
        R"({"protocol_version":"1.0","command":"FETCH_IMAGE","request_id":"../etc/passwd","timestamp_ms":999})",
        cap_cmd, err));

    // START_RECORDING / STOP_RECORDING validation
    AndroidCommand rec_cmd{};
    assert(parseAndroidCommandJson(
        R"({"protocol_version":"1.0","command":"START_RECORDING","request_id":"rec_2026_01","timestamp_ms":1001})",
        rec_cmd, err));
    assert(rec_cmd.type == AndroidCommandType::START_RECORDING);
    assert(rec_cmd.request_id == "rec_2026_01");
    assert(!parseAndroidCommandJson(
        R"({"protocol_version":"1.0","command":"START_RECORDING","timestamp_ms":1001})", rec_cmd, err));
    assert(parseAndroidCommandJson(
        R"({"protocol_version":"1.0","command":"STOP_RECORDING","request_id":"rec_2026_01","timestamp_ms":1050})",
        rec_cmd, err));
    assert(rec_cmd.type == AndroidCommandType::STOP_RECORDING);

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

void testStopOverridesEveryTaskAndBlocksAutoRestart() {
    Polygon2D yard{{{0.0, 0.0}, {5.0, 0.0}, {5.0, 4.0}, {0.0, 4.0}}};
    struct Case {
        TaskType task;
        ToolType tool;
        CoverageTaskConfig cfg;
        StopSource stop_source;
    };
    const Case cases[] = {
        {TaskType::FOLLOW_ME, ToolType::NONE, {}, StopSource::VOICE_STOP},
        {TaskType::PLOWING, ToolType::PLOW, CoverageTaskConfig::PlowingDefault(), StopSource::GESTURE_OPEN_PALM},
        {TaskType::MOWING, ToolType::MOWER, CoverageTaskConfig::MowingDefault(), StopSource::ANDROID_STOP},
        {TaskType::SNOW_REMOVAL, ToolType::SNOW_PLOW, CoverageTaskConfig::SnowRemovalDefault(), StopSource::HARDWARE_ESTOP},
    };

    for (const auto& c : cases) {
        SimulatedVehicleController vehicle;
        SimulatedToolController tool(c.tool, 150);
        TaskManager tm(vehicle, tool);
        TimestampMs t = 1000;
        tm.step(t, healthySensors(t), healthyPose(t), healthyPerception(t), t, true);

        std::string err;
        if (c.task == TaskType::FOLLOW_ME) {
            assert(tm.selectAndStartFollowMe(t, err));
        } else {
            assert(tm.selectAndStartCoverageTask(c.task, yard, c.cfg, t, err));
        }
        t += 100;
        tm.step(t, healthySensors(t), healthyPose(t), healthyPerception(t), t, true);
        assert(tm.taskState() == TaskState::ACTIVE);

        // Trigger the assigned STOP source
        t += 100;
        auto p = healthyPerception(t);
        auto s = healthySensors(t, c.stop_source == StopSource::HARDWARE_ESTOP);
        if (c.stop_source == StopSource::VOICE_STOP) {
            p.voice_commands.push_back(VoiceCommandEvent{VoiceCommandType::STOP, 0.90, t});
            tm.step(t, s, healthyPose(t), p, t, true);
        } else if (c.stop_source == StopSource::GESTURE_OPEN_PALM) {
            p.gestures.push_back(HandGestureEvent{HandGestureType::OPEN_PALM_STOP, 1, 0.90, t});
            tm.step(t, s, healthyPose(t), p, t, true);
        } else if (c.stop_source == StopSource::ANDROID_STOP) {
            tm.immediateStop(StopSource::ANDROID_STOP, t, "Operator pressed Android STOP");
        } else {
            tm.step(t, s, healthyPose(t), p, t, true);
        }

        assert(tm.safety().isStopLatched());
        assert(vehicle.isStopped());
        assert(tm.activeTask() == TaskType::NONE);

        // Advance healthy frames (including releasing HW E-STOP): STOP MUST NOT auto-clear!
        for (int i = 0; i < 4; ++i) {
            t += 100;
            tm.step(t, healthySensors(t, false), healthyPose(t), healthyPerception(t), t, true);
        }
        assert(tm.safety().isStopLatched());
        assert(!tm.selectAndStartFollowMe(t, err));
        assert(!tm.resumeTask(t, err));

        // Explicit authorized restart clears latch once tool is safe-stopped and preflight passes
        std::string reason;
        assert(tm.requestAuthorizedRestart("AGROADAS_AUTHORIZED_RESET", t, reason));
        assert(!tm.safety().isStopLatched());
        assert(tm.taskState() == TaskState::IDLE);
    }
    std::cout << "[PASS] testStopOverridesEveryTaskAndBlocksAutoRestart\n";
}

void testAllRestartPreflightRejectionsAndMcuWatchdog() {
    SimulatedVehicleController vehicle;
    SimulatedToolController mower(ToolType::MOWER, 200);
    TaskManager tm(vehicle, mower);

    // Never-received MCU heartbeat during active motion must fault with MCU_TIMEOUT
    TimestampMs t = 1000;
    auto s_no_mcu = healthySensors(t);
    s_no_mcu.mcu_heartbeat_ms = 0;
    tm.step(t, s_no_mcu, healthyPose(t), healthyPerception(t), t, true);
    std::string err;
    assert(tm.selectAndStartFollowMe(t, err));
    t += 100;
    s_no_mcu = healthySensors(t);
    s_no_mcu.mcu_heartbeat_ms = 0;
    tm.step(t, s_no_mcu, healthyPose(t), healthyPerception(t), t, true);
    assert(tm.safety().isFaultActive());
    assert(tm.safety().status().active_fault == FaultCode::MCU_TIMEOUT);

    // Preflight rejection checks directly on SafetySupervisor
    SafetySupervisor sup;
    sup.triggerImmediateStop(StopSource::ANDROID_STOP, t, "test");
    RestartPreflightState pf{true, true, true, true, true, true, true};
    std::string reason;

    auto bad = pf; bad.hardware_estop_clear = false;
    assert(!sup.requestAuthorizedRestart("AGROADAS_AUTHORIZED_RESET", bad, t, reason));
    bad = pf; bad.vehicle_stopped = false;
    assert(!sup.requestAuthorizedRestart("AGROADAS_AUTHORIZED_RESET", bad, t, reason));
    bad = pf; bad.tool_safe_stopped = false;
    assert(!sup.requestAuthorizedRestart("AGROADAS_AUTHORIZED_RESET", bad, t, reason));
    bad = pf; bad.perception_fresh = false;
    assert(!sup.requestAuthorizedRestart("AGROADAS_AUTHORIZED_RESET", bad, t, reason));
    bad = pf; bad.localization_fresh = false;
    assert(!sup.requestAuthorizedRestart("AGROADAS_AUTHORIZED_RESET", bad, t, reason));
    bad = pf; bad.mcu_healthy = false;
    assert(!sup.requestAuthorizedRestart("AGROADAS_AUTHORIZED_RESET", bad, t, reason));
    bad = pf; bad.comms_healthy = false;
    assert(!sup.requestAuthorizedRestart("AGROADAS_AUTHORIZED_RESET", bad, t, reason));
    assert(!sup.requestAuthorizedRestart("BAD_KEY", pf, t, reason));
    assert(sup.requestAuthorizedRestart("AGROADAS_AUTHORIZED_RESET", pf, t, reason));
    std::cout << "[PASS] testAllRestartPreflightRejectionsAndMcuWatchdog\n";
}

void testRssiLocalizerStatesFilteringAndCalibration() {
    RssiCalibrationConfig cfg{};
    cfg.p0_dbm = -45.0;
    cfg.path_loss_exponent = 2.0;
    cfg.d0_m = 1.0;
    cfg.calibrated = false;
    cfg.min_samples = 3;
    cfg.max_age_ms = 2000;
    cfg.max_rssi_std_dbm = 5.0;
    cfg.max_distance_uncertainty_m = 4.0;

    RssiLocalizer loc(cfg);

    // 1. Disconnected state
    auto r_disc = loc.evaluate(1000, false);
    assert(r_disc.status == LocalizationStatus::DISCONNECTED);
    assert(!r_disc.has_pose_2d && !r_disc.has_relative_distance);

    // 2. Connected, no RSSI samples -> UNAVAILABLE
    auto r_unavail = loc.evaluate(1000, true);
    assert(r_unavail.status == LocalizationStatus::UNAVAILABLE);
    assert(!r_unavail.has_pose_2d);

    // 3. Uncalibrated model with valid readings -> UNCERTAIN (never fabricates distance)
    for (int i = 0; i < 4; ++i) {
        loc.ingestMeasurement(RssiMeasurement{1000 + i * 200, -57.0, true, "wlan0", "iw", ""});
    }
    auto r_uncal = loc.evaluate(1800, true);
    assert(r_uncal.status == LocalizationStatus::UNCERTAIN);
    assert(!r_uncal.calibrated && !r_uncal.has_pose_2d);

    // 4. Calibrated model with stable readings (~4m: -45 - 20*log10(4) = -57.04 dBm)
    cfg.calibrated = true;
    loc.setConfig(cfg);
    loc.reset();
    const double noisy[] = {-56.5, -57.5, -57.0, -56.8, -57.2};
    for (int i = 0; i < 5; ++i) {
        loc.ingestMeasurement(RssiMeasurement{2000 + i * 200, noisy[i], true, "wlan0", "iw", ""});
    }
    auto r_dist = loc.evaluate(2900, true);
    assert(r_dist.status == LocalizationStatus::RELATIVE_DISTANCE_ONLY);
    assert(r_dist.has_relative_distance);
    assert(!r_dist.has_pose_2d); // Single RSSI NEVER fabricates a 2D pose
    assert(r_dist.estimated_distance_m > 3.2 && r_dist.estimated_distance_m < 4.8);
    assert(r_dist.confidence > 0.5);

    // 5. Stale measurements -> UNCERTAIN
    auto r_stale = loc.evaluate(6000, true);
    assert(r_stale.status == LocalizationStatus::UNCERTAIN);
    assert(!r_stale.fresh);

    // 6. Invalid out-of-bounds & inconsistent jump sequence -> UNCERTAIN
    loc.reset();
    loc.ingestMeasurement(RssiMeasurement{1000, -50.0, true, "wlan0", "iw", ""});
    loc.ingestMeasurement(RssiMeasurement{1200, -50.5, true, "wlan0", "iw", ""});
    loc.ingestMeasurement(RssiMeasurement{1400, -50.0, true, "wlan0", "iw", ""});
    loc.ingestMeasurement(RssiMeasurement{1600, -85.0, true, "wlan0", "iw", ""});
    loc.ingestMeasurement(RssiMeasurement{1800, -45.0, true, "wlan0", "iw", ""});
    auto r_jump = loc.evaluate(1900, true);
    assert(r_jump.status == LocalizationStatus::UNCERTAIN);

    // 7. Parsers for /proc/net/wireless and `iw dev wlan0 link`
    const std::string proc_sample =
        "Inter-| sta-|   Quality        |   Discarded packets\n"
        " face | tus | link level noise |  nwid  crypt   frag\n"
        " wlan0: 0000   58.  -52.  -256        0      0      0\n";
    auto m_proc = RssiLocalizer::parseProcNetWireless(proc_sample, "wlan0", 3000);
    assert(m_proc.available && std::abs(m_proc.rssi_dbm - (-52.0)) < 1e-6);

    const std::string iw_sample =
        "Connected to aa:bb:cc:dd:ee:ff (on wlan0)\n"
        "\tSSID: AgroADAS-Hotspot\n"
        "\tsignal: -61 dBm\n";
    auto m_iw = RssiLocalizer::parseIwLinkOutput(iw_sample, "wlan0", 3100);
    assert(m_iw.available && std::abs(m_iw.rssi_dbm - (-61.0)) < 1e-6);
    auto m_nc = RssiLocalizer::parseIwLinkOutput("Not connected.\n", "wlan0", 3200);
    assert(!m_nc.available);

    std::cout << "[PASS] testRssiLocalizerStatesFilteringAndCalibration\n";
}

void testPreflightGateStatesAThroughEAndStopLatch() {
    PreflightGate gate{};
    Polygon2D yard{{{0.0, 0.0}, {8.0, 0.0}, {8.0, 6.0}, {0.0, 6.0}}};

    // State A: Disconnected
    PreflightInput in{};
    in.robot_connected = false;
    in.work_area = yard;
    in.coverage_config = CoverageTaskConfig::PlowingDefault();
    auto rA = gate.evaluate(in);
    assert(rA.state == PreflightState::ROBOT_DISCONNECTED && !rA.authorized_to_start);

    // State B: Connected, localization unavailable
    in.robot_connected = true;
    in.localization.status = LocalizationStatus::UNAVAILABLE;
    auto rB = gate.evaluate(in);
    assert(rB.state == PreflightState::ROBOT_POSITION_UNKNOWN && !rB.authorized_to_start);

    // State C: RSSI uncertain / stale
    in.localization.status = LocalizationStatus::UNCERTAIN;
    in.localization.fresh = false;
    auto rC = gate.evaluate(in);
    assert(rC.state == PreflightState::LOCALIZATION_UNCERTAIN && !rC.authorized_to_start);

    // State D (scalar RSSI + phone GPS triangle inequality > 10m)
    in.localization.status = LocalizationStatus::RELATIVE_DISTANCE_ONLY;
    in.localization.measurement_valid = true;
    in.localization.fresh = true;
    in.localization.calibrated = true;
    in.localization.has_relative_distance = true;
    in.localization.estimated_distance_m = 2.0; // Robot right next to phone
    in.localization.distance_uncertainty_m = 0.5;
    in.localization.confidence = 0.85;
    in.localization.has_pose_2d = false;
    in.phone_context.phone_gps_available = true;
    in.phone_context.phone_to_work_area_min_m = 25.0; // Phone is 25m away from work area!
    in.phone_context.phone_to_work_area_max_m = 33.0;
    in.phone_context.phone_gps_uncertainty_m = 2.0;
    auto rD_scalar = gate.evaluate(in);
    assert(rD_scalar.state == PreflightState::ROBOT_OUTSIDE_WORK_ZONE && !rD_scalar.authorized_to_start);

    // Scalar RSSI within 10m still cannot authorize autonomous work without a 2D pose
    in.phone_context.phone_to_work_area_min_m = 1.0;
    in.phone_context.phone_to_work_area_max_m = 9.0;
    auto r_no_pose = gate.evaluate(in);
    assert(r_no_pose.state == PreflightState::TRANSIT_NOT_AVAILABLE && !r_no_pose.authorized_to_start);

    // State D (2D pose > 10m outside work area)
    in.localization.status = LocalizationStatus::RELATIVE_POSE_2D;
    in.localization.has_pose_2d = true;
    in.localization.relative_pose = {-15.0, 2.0, 0.0};
    auto rD_2d = gate.evaluate(in);
    assert(rD_2d.state == PreflightState::ROBOT_OUTSIDE_WORK_ZONE && !rD_2d.authorized_to_start);

    // State E: Valid 2D pose inside 10m + verified obstacle map -> READY FOR USER AUTHORIZATION
    in.localization.relative_pose = {-2.0, 2.0, 0.0};
    in.obstacle_map_verified = true;
    auto rE = gate.evaluate(in);
    assert(rE.state == PreflightState::READY_FOR_USER_AUTHORIZATION && rE.authorized_to_start);
    assert(rE.transit_plan.valid && rE.transit_plan.executable);
    for (const auto& twp : rE.transit_plan.waypoints) {
        assert(!twp.tool_active); // Tool MUST remain disengaged during transit
    }

    // STOP latch overrides everything
    in.stop_latched = true;
    auto rStop = gate.evaluate(in);
    assert(!rStop.authorized_to_start);

    std::cout << "[PASS] testPreflightGateStatesAThroughEAndStopLatch\n";
}

void testPolygonCoverageConcaveElongatedInvalidAndTransit() {
    CoveragePlanner planner;
    auto cfg = CoverageTaskConfig::PlowingDefault();

    // 1. Elongated diagonal garden polygon (like real field test)
    Polygon2D elongated{{{0.0, 0.0}, {14.0, 4.0}, {13.0, 7.0}, {-1.0, 3.0}}};
    auto p_elong = planner.generatePlan(elongated, cfg);
    assert(p_elong.valid && p_elong.total_passes >= 3);
    for (const auto& wp : p_elong.waypoints) {
        if (wp.tool_active) {
            assert(CoveragePlanner::isPointInsidePolygon({wp.x, wp.y}, elongated, cfg.boundary_tolerance_m));
        }
    }

    // 2. Concave U-shaped polygon: must NEVER generate work waypoints across the exterior bay!
    Polygon2D concave_u{{
        {0.0, 0.0}, {10.0, 0.0}, {10.0, 8.0}, {7.0, 8.0},
        {7.0, 3.0}, {3.0, 3.0}, {3.0, 8.0}, {0.0, 8.0}
    }};
    auto p_conc = planner.generatePlan(concave_u, cfg);
    assert(p_conc.valid && p_conc.total_passes >= 6);
    for (const auto& wp : p_conc.waypoints) {
        if (wp.tool_active) {
            assert(CoveragePlanner::isPointInsidePolygon({wp.x, wp.y}, concave_u, cfg.boundary_tolerance_m));
            // Exterior bay is x in (3.1, 6.9), y in (3.1, 8.0)
            const bool in_exterior_bay = (wp.x > 3.1 && wp.x < 6.9 && wp.y > 3.1);
            assert(!in_exterior_bay);
        }
    }

    // 3. Irregular pentagon
    Polygon2D irreg{{{0.0, 1.0}, {5.0, 0.0}, {9.0, 3.5}, {6.0, 7.0}, {1.0, 5.5}}};
    auto p_irreg = planner.generatePlan(irreg, cfg);
    assert(p_irreg.valid);
    for (const auto& wp : p_irreg.waypoints) {
        if (wp.tool_active) {
            assert(CoveragePlanner::isPointInsidePolygon({wp.x, wp.y}, irreg, cfg.boundary_tolerance_m));
        }
    }

    // 4. Empty, degenerate, and self-intersecting polygons must fail explicitly
    assert(!planner.generatePlan(Polygon2D{}, cfg).valid);
    assert(!planner.generatePlan(Polygon2D{{{0.0, 0.0}, {5.0, 0.0}, {10.0, 0.0}}}, cfg).valid);
    assert(!planner.generatePlan(Polygon2D{{{0.0, 0.0}, {6.0, 6.0}, {6.0, 0.0}, {0.0, 6.0}}}, cfg).valid);

    // 5. Infeasible turning constraint must return explicit planning failure
    auto tight_turn = cfg;
    tight_turn.min_turn_radius_m = 5.0; // 10m turning diameter > 3m narrow strip
    Polygon2D narrow{{{0.0, 0.0}, {12.0, 0.0}, {12.0, 3.0}, {0.0, 3.0}}};
    auto p_turn_fail = planner.generatePlan(narrow, tight_turn);
    assert(!p_turn_fail.valid && p_turn_fail.error_message.find("turning") != std::string::npos);

    // 6. Transit blocked by obstacle fails cleanly
    LocalizationResult loc2d{};
    loc2d.status = LocalizationStatus::RELATIVE_POSE_2D;
    loc2d.has_pose_2d = true;
    loc2d.relative_pose = {-4.0, 1.0, 0.0};
    std::vector<Obstacle2D> blockers{Obstacle2D{{(loc2d.relative_pose.x + p_elong.entry_point.x) * 0.5,
                                                 (loc2d.relative_pose.y + p_elong.entry_point.y) * 0.5},
                                                0.8, 0.95, 1000}};
    auto blocked_transit = planner.planTransit(loc2d, p_elong, blockers, true);
    assert(!blocked_transit.valid && !blocked_transit.executable);

    std::cout << "[PASS] testPolygonCoverageConcaveElongatedInvalidAndTransit\n";
}

} // namespace

int main() {
    testGestureAndVoiceStopPreemptionAndLatch();
    testWatchdogsStaleDataAndCommsLoss();
    testFollowMeActivationDistanceAndTargetLoss();
    testCoveragePlannerAllThreeTasksAndScaleCheck();
    testProtocolRoundTripAndChecksum();
    testStopOverridesEveryTaskAndBlocksAutoRestart();
    testAllRestartPreflightRejectionsAndMcuWatchdog();
    testRssiLocalizerStatesFilteringAndCalibration();
    testPreflightGateStatesAThroughEAndStopLatch();
    testPolygonCoverageConcaveElongatedInvalidAndTransit();
    std::cout << "\nALL C++ CORE & SAFETY TESTS PASSED.\n";
    return 0;
}
