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
}
