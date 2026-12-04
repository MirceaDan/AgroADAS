package com.agroadas.controller

import kotlin.math.atan2
import kotlin.math.cos
import kotlin.math.hypot
import kotlin.math.sin

interface RobotClient {
    fun currentTelemetry(): TelemetrySnapshot
    fun currentCaptureState(): CaptureState
    fun requestImageCapture(): CaptureState
    fun currentRecordingState(): RecordingState
    fun startVideoRecording(): RecordingState
    fun stopVideoRecording(): RecordingState
    fun startFollowMe()
    fun startCoverage(task: String, workArea: List<Point2D>)
    fun pause()
    fun cancel()
    fun sendImmediateStop()
    fun requestAuthorizedRestart(authKey: String): Boolean
    fun tick(dtSec: Float)
}

/**
 * Built-in simulated robot backend implementing the exact same state machine semantics
 * as core/TaskManager so the Android app can be developed and tested without physical hardware.
 */
class SimulatedRobotBackend : RobotClient {
    private var task: String = "NONE"
    private var state: String = "IDLE"
    private var x: Float = 0.5f
    private var y: Float = 0.5f
    private var yaw: Float = 0.0f
    private var battery: Float = 88.0f
    private var stopLatched: Boolean = false
    private var faultActive: Boolean = false
    private var faultCode: String = "NONE"
    private var stopSource: String = "NONE"

    private val yardBoundary = listOf(
        Point2D(0f, 0f), Point2D(10f, 0f), Point2D(10f, 8f), Point2D(0f, 8f)
    )
    private val obstacles = listOf(
        ObstacleDto(7.5f, 6.2f, 0.45f)
    )
    private var route: List<Point2D> = emptyList()
    private var transitRoute: List<Point2D> = emptyList()
    private val trajectory = mutableListOf<Point2D>()
    private var wpIndex: Int = 0
    private var captureState: CaptureState = CaptureState()
    private var recordingState: RecordingState = RecordingState()

    override fun currentCaptureState(): CaptureState = captureState

    override fun requestImageCapture(): CaptureState {
        // Never fabricate a camera image or fake success in simulated mode
        captureState = CaptureState(
            status = CaptureStatus.CAPTURE_FAILED,
            errorMessage = "Image capture requires a TCP connection to the Raspberry Pi (currently in SIMULATED mode).",
            updatedAtMs = System.currentTimeMillis()
        )
        return captureState
    }

    override fun currentRecordingState(): RecordingState = recordingState

    override fun startVideoRecording(): RecordingState {
        // Never fabricate a saved video file in simulated mode
        recordingState = RecordingState(
            status = RecordingStatus.FAILED,
            errorMessage = "Video recording requires a TCP connection to the Raspberry Pi (currently in SIMULATED mode).",
            updatedAtMs = System.currentTimeMillis()
        )
        return recordingState
    }

    override fun stopVideoRecording(): RecordingState {
        recordingState = RecordingState(
            status = RecordingStatus.FAILED,
            errorMessage = "No active Raspberry Pi recording in SIMULATED mode.",
            updatedAtMs = System.currentTimeMillis()
        )
        return recordingState
    }

    override fun currentTelemetry(): TelemetrySnapshot {
        val progress = if (route.isEmpty()) 0f else (100f * wpIndex / route.size)
        return TelemetrySnapshot(
            connected = true,
            backendLabel = "SIMULATED",
            task = task,
            state = state,
            x = x,
            y = y,
            yawRad = yaw,
            scaleMode = "METRIC",
            batteryPercent = battery,
            batteryValid = true,
            stopLatched = stopLatched,
            faultActive = faultActive,
            faultCode = faultCode,
            stopSource = stopSource,
            progressPercent = progress,
            mappedBoundaries = listOf(yardBoundary),
            obstacles = obstacles,
            plannedRoute = route,
            completedWaypoints = wpIndex,
            trajectory = trajectory.toList(),
            transitRoute = transitRoute,
            localization = LocalizationTelemetry(
                source = "SIMULATED_LOCAL_ODOM",
                status = "RELATIVE_POSE_2D",
                valid = true,
                fresh = true,
                ageMs = 0L,
                calibrated = true,
                hasDistance = false,
                hasPose2d = true,
                confidence = 1.0,
                reason = "Simulated local odometry (not physical RSSI or GPS)"
            )
        )
    }

    override fun startFollowMe() {
        if (stopLatched || faultActive) return
        task = "FOLLOW_ME"
        state = "ACTIVE"
        route = emptyList()
        transitRoute = emptyList()
        trajectory.clear()
        trajectory.add(Point2D(x, y))
        wpIndex = 0
    }

    override fun startCoverage(task: String, workArea: List<Point2D>) {
        if (stopLatched || faultActive) return
        val poly = if (workArea.size >= 3) workArea else listOf(
            Point2D(1f, 1f), Point2D(6f, 1f), Point2D(6f, 5f), Point2D(1f, 5f)
        )
        val plan = PolygonCoveragePlanner.generatePlan(poly, CoveragePlannerConfig.forTask(task))
        if (!plan.valid || plan.waypoints.isEmpty()) {
            return
        }
        val pts = plan.toRoutePoints()
        // Never teleport the robot to the work area; keep its actual simulated pose
        // and plan a separate transit path from its current pose to the coverage entry point.
        val transit = PolygonCoveragePlanner.planTransit(
            localization = currentTelemetry().localization,
            robotPose = Point2D(x, y),
            coveragePlan = plan,
            obstacles = emptyList(),
            obstacleMapVerified = false
        )
        this.task = task
        this.state = "ACTIVE"
        this.transitRoute = if (transit.valid) transit.waypoints else emptyList()
        this.route = pts
        this.trajectory.clear()
        this.trajectory.add(Point2D(x, y))
        this.wpIndex = 0
    }

    override fun pause() {
        if (state == "ACTIVE") state = "PAUSED"
    }

    override fun cancel() {
        task = "NONE"
        route = emptyList()
        trajectory.clear()
        wpIndex = 0
        if (!stopLatched && !faultActive) state = "IDLE"
    }

    override fun sendImmediateStop() {
        stopLatched = true
        stopSource = "ANDROID_STOP"
        task = "NONE"
        route = emptyList()
        wpIndex = 0
        state = "STOPPED_LATCHED"
    }

    override fun requestAuthorizedRestart(authKey: String): Boolean {
        if (authKey != "AGROADAS_AUTHORIZED_RESET") return false
        stopLatched = false
        faultActive = false
        faultCode = "NONE"
        stopSource = "NONE"
        state = "IDLE"
        return true
    }

    override fun tick(dtSec: Float) {
        if (stopLatched || faultActive || state != "ACTIVE") return
        battery = (battery - 0.01f * dtSec).coerceAtLeast(15f)
        if (task == "FOLLOW_ME") {
            x = (x + 0.25f * dtSec).coerceAtMost(9.0f)
            yaw = 0.0f
            appendTrajectoryPoint(x, y)
            return
        }
        if (wpIndex < route.size) {
            val target = route[wpIndex]
            val dx = target.x - x
            val dy = target.y - y
            val dist = hypot(dx, dy)
            if (dist < 0.15f) {
                wpIndex++
                if (wpIndex >= route.size) state = "COMPLETED"
            } else {
                yaw = atan2(dy, dx)
                val step = (1.1f * dtSec).coerceAtMost(dist)
                x += cos(yaw) * step
                y += sin(yaw) * step
                appendTrajectoryPoint(x, y)
            }
        }
    }

    private fun appendTrajectoryPoint(px: Float, py: Float) {
        val last = trajectory.lastOrNull()
        if (last == null || hypot(px - last.x, py - last.y) >= 0.2f) {
            trajectory.add(Point2D(px, py))
            if (trajectory.size > 600) {
                trajectory.removeAt(0)
            }
        }
    }
}
