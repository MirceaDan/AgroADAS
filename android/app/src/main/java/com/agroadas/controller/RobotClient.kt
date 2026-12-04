package com.agroadas.controller

import kotlin.math.atan2
import kotlin.math.cos
import kotlin.math.hypot
import kotlin.math.sin

interface RobotClient {
    fun currentTelemetry(): TelemetrySnapshot
    fun currentCaptureState(): CaptureState
    fun requestImageCapture(): CaptureState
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
    private var wpIndex: Int = 0
    private var captureState: CaptureState = CaptureState()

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
            completedWaypoints = wpIndex
        )
    }

    override fun startFollowMe() {
        if (stopLatched || faultActive) return
        task = "FOLLOW_ME"
        state = "ACTIVE"
        route = emptyList()
        wpIndex = 0
    }

    override fun startCoverage(task: String, workArea: List<Point2D>) {
        if (stopLatched || faultActive) return
        val poly = if (workArea.size >= 3) workArea else listOf(
            Point2D(1f, 1f), Point2D(6f, 1f), Point2D(6f, 5f), Point2D(1f, 5f)
        )
        val minX = poly.minOf { it.x } + 0.3f
        val maxX = poly.maxOf { it.x } - 0.3f
        val minY = poly.minOf { it.y } + 0.3f
        val maxY = poly.maxOf { it.y } - 0.3f
        val step = when (task) {
            "PLOWING" -> 0.5f
            "MOWING" -> 0.6f
            "SNOW_REMOVAL" -> 0.75f
            else -> 0.6f
        }
        val pts = mutableListOf<Point2D>()
        var yCur = minY
        var pass = 0
        while (yCur <= maxY) {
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
        this.task = task
        this.state = "ACTIVE"
        this.route = pts
        this.wpIndex = 0
    }

    override fun pause() {
        if (state == "ACTIVE") state = "PAUSED"
    }

    override fun cancel() {
        task = "NONE"
        route = emptyList()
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
                val step = (0.8f * dtSec).coerceAtMost(dist)
                x += cos(yaw) * step
                y += sin(yaw) * step
            }
        }
    }
}
