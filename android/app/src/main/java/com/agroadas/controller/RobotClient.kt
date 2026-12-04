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
            trajectory = trajectory.toList()
        )
    }

    override fun startFollowMe() {
        if (stopLatched || faultActive) return
        task = "FOLLOW_ME"
        state = "ACTIVE"
        route = emptyList()
        trajectory.clear()
        trajectory.add(Point2D(x, y))
        wpIndex = 0
    }

    override fun startCoverage(task: String, workArea: List<Point2D>) {
        if (stopLatched || faultActive) return
        val poly = if (workArea.size >= 3) workArea else listOf(
            Point2D(1f, 1f), Point2D(6f, 1f), Point2D(6f, 5f), Point2D(1f, 5f)
        )
        val rawMinX = poly.minOf { it.x }
        val rawMaxX = poly.maxOf { it.x }
        val rawMinY = poly.minOf { it.y }
        val rawMaxY = poly.maxOf { it.y }
        val marginX = ((rawMaxX - rawMinX) * 0.08f).coerceIn(0.1f, 0.35f)
        val marginY = ((rawMaxY - rawMinY) * 0.08f).coerceIn(0.1f, 0.35f)
        val minX = rawMinX + marginX
        val maxX = (rawMaxX - marginX).coerceAtLeast(minX + 0.2f)
        val minY = rawMinY + marginY
        val maxY = (rawMaxY - marginY).coerceAtLeast(minY + 0.2f)
        val step = when (task) {
            "PLOWING" -> 0.5f
            "MOWING" -> 0.6f
            "SNOW_REMOVAL" -> 0.75f
            else -> 0.6f
        }
        val pts = mutableListOf<Point2D>()
        var yCur = minY
        var pass = 0
        while (yCur <= maxY && pts.size < 400) {
            if (pass % 2 == 0) {
                pts.add(Point2D(minX, yCur))
                pts.add(Point2D(maxX, yCur))
            } else {
                pts.add(Point2D(maxX, yCur))
                pts.add(Point2D(minX, yCur))
            }
            yCur += step
            pass++
        }
        if (pts.isEmpty()) {
            pts.add(Point2D(minX, minY))
            pts.add(Point2D(maxX, maxY))
        }
        // Position simulated robot nearby if far away so approach to work area is clearly visible
        val firstWp = pts.first()
        if (hypot(firstWp.x - x, firstWp.y - y) > 40f) {
            x = firstWp.x - 4.0f
            y = firstWp.y - 3.0f
        }
        this.task = task
        this.state = "ACTIVE"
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
