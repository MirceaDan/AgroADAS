package com.agroadas.controller

import java.util.Locale

data class HomeStatusSummary(
    val connectionBadge: String,
    val modeBadge: String,
    val batteryLabel: String,
    val taskLabel: String,
    val stateLabel: String,
    val showMissionProgress: Boolean,
    val missionProgressPercent: Int,
    val emergencyStopActive: Boolean
)

/**
 * Pure presentation logic for the AgroADAS 3D Home Screen.
 * Keeps status formatting and safety indicators independently unit-testable.
 */
object HomeScreenPresenter {
    fun summarize(telemetry: TelemetrySnapshot, usingTcp: Boolean): HomeStatusSummary {
        val connBadge = when {
            !usingTcp -> "SIMULATED · READY"
            telemetry.connected -> "TCP · ONLINE"
            else -> "TCP · OFFLINE"
        }
        val modeBadge = if (usingTcp) "ROBOT SERVER (TCP)" else "SIMULATION"
        val battLabel = if (telemetry.batteryValid) {
            String.format(Locale.US, "%.0f%%", telemetry.batteryPercent)
        } else {
            "N/A"
        }
        val activeMission = telemetry.state == "ACTIVE" || telemetry.state == "PAUSED"
        return HomeStatusSummary(
            connectionBadge = connBadge,
            modeBadge = modeBadge,
            batteryLabel = battLabel,
            taskLabel = telemetry.task,
            stateLabel = telemetry.state,
            showMissionProgress = activeMission,
            missionProgressPercent = telemetry.progressPercent.toInt().coerceIn(0, 100),
            emergencyStopActive = telemetry.stopLatched || telemetry.faultActive
        )
    }

    fun formatCaptureBanner(state: CaptureState): String = when (state.status) {
        CaptureStatus.IDLE -> "Ready to capture from Raspberry Pi camera (capture.py)"
        CaptureStatus.REQUEST_ACCEPTED -> "Request accepted (${state.requestId ?: ""}) — running capture.py..."
        CaptureStatus.IN_PROGRESS -> "Capture in progress on Raspberry Pi..."
        CaptureStatus.CAPTURE_SUCCEEDED ->
            state.errorMessage ?: "Capture succeeded: ${state.imagePath ?: "saved on Raspberry Pi"} (retrieving image...)"
        CaptureStatus.IMAGE_RETRIEVED ->
            "Image retrieved successfully: ${state.imagePath ?: "captured.jpg"}"
        CaptureStatus.CAPTURE_FAILED ->
            "Capture failed: ${state.errorMessage ?: "Unknown error"}"
    }

    fun formatElapsedTime(elapsedMs: Long): String {
        val totalSec = (elapsedMs.coerceAtLeast(0L) / 1000L)
        val mins = totalSec / 60L
        val secs = totalSec % 60L
        return String.format(Locale.US, "%02d:%02d", mins, secs)
    }

    fun formatRecordingBanner(state: RecordingState): String = when (state.status) {
        RecordingStatus.IDLE ->
            "Ready to record video on Raspberry Pi (saved under data/captures/)."
        RecordingStatus.STARTING ->
            "Starting Raspberry Pi camera recording (${state.requestId ?: ""})..."
        RecordingStatus.RECORDING ->
            "Recording video on Raspberry Pi..."
        RecordingStatus.STOPPING ->
            "Stopping recording and flushing video file on Raspberry Pi..."
        RecordingStatus.SAVED -> {
            val name = state.filename ?: "video"
            val dur = state.durationSec?.let { String.format(Locale.US, "%.1fs", it) } ?: "—"
            "Video saved on Raspberry Pi: $name ($dur)"
        }
        RecordingStatus.FAILED ->
            "Recording failed: ${state.errorMessage ?: "Unknown error"}"
    }
}
