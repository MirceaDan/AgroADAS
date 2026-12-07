package com.agroadas.controller

import java.util.Locale
import kotlin.math.abs
import kotlin.math.max

/**
 * Structured localization telemetry parsed from the C++ robot server's Protocol v1.0
 * `localization` JSON object (or reported explicitly by the simulated backend).
 */
data class LocalizationTelemetry(
    val source: String = "NONE",
    val status: String = "UNAVAILABLE",
    val valid: Boolean = false,
    val fresh: Boolean = false,
    val ageMs: Long = 0L,
    val calibrated: Boolean = false,
    val hasDistance: Boolean = false,
    val distanceMeters: Double = 0.0,
    val distanceUncertaintyMeters: Double = 0.0,
    val hasPose2d: Boolean = false,
    val confidence: Double = 0.0,
    val filteredRssiDbm: Double = 0.0,
    val sampleCount: Int = 0,
    val interfaceName: String = "",
    val reason: String = "WAITING FOR RSSI MEASUREMENTS"
)

enum class PreflightState(val banner: String) {
    ROBOT_DISCONNECTED("ROBOT DISCONNECTED"),
    STOP_LATCHED("STOP LATCHED"),
    ROBOT_POSITION_UNKNOWN("ROBOT POSITION UNKNOWN"),
    LOCALIZATION_UNCERTAIN("LOCALIZATION UNCERTAIN"),
    ROBOT_OUTSIDE_WORK_ZONE("ROBOT OUTSIDE WORK ZONE"),
    WORK_AREA_INVALID("WORK AREA INVALID"),
    TRANSIT_NOT_AVAILABLE("TRANSIT PATH NOT AVAILABLE"),
    READY_FOR_USER_AUTHORIZATION("READY FOR USER AUTHORIZATION")
}

data class PreflightConfig(
    val maxApproachDistanceMeters: Double = 10.0,
    val minConfidence: Double = 0.40,
    val require2dPoseForAutonomousWork: Boolean = true,
    val requireVerifiedObstacleMapForTransit: Boolean = true
)

data class PhoneWorkAreaContext(
    val phoneGpsAvailable: Boolean = false,
    val phoneToWorkAreaMinM: Double = 0.0,
    val phoneToWorkAreaMaxM: Double = 0.0,
    val phoneGpsUncertaintyM: Double = 0.0
)

data class PreflightReport(
    val state: PreflightState,
    val authorizedToStart: Boolean,
    val workAreaValid: Boolean,
    val coveragePlanValid: Boolean,
    val transitPlanValid: Boolean,
    val statusBanner: String,
    val detail: String,
    val coveragePlan: CoveragePlanResult? = null,
    val transitPlan: TransitPlanResult? = null
)

/**
 * Preflight safety gate enforcing States A through E before authorizing physical robot movement.
 * Never reports READY merely because TCP is connected.
 */
object PreflightGate {

    fun evaluate(
        telemetry: TelemetrySnapshot,
        workAreaMetric: List<Point2D>,
        task: String,
        phoneContext: PhoneWorkAreaContext = PhoneWorkAreaContext(),
        obstacleMapVerified: Boolean = false,
        config: PreflightConfig = PreflightConfig()
    ): PreflightReport {
        val covPlan = PolygonCoveragePlanner.generatePlan(workAreaMetric, CoveragePlannerConfig.forTask(task))
        val workAreaValid = PolygonCoveragePlanner.validatePolygon(workAreaMetric).valid

        // State A — Robot disconnected
        if (!telemetry.connected || telemetry.localization.status == "DISCONNECTED") {
            return PreflightReport(
                state = PreflightState.ROBOT_DISCONNECTED,
                authorizedToStart = false,
                workAreaValid = workAreaValid,
                coveragePlanValid = covPlan.valid,
                transitPlanValid = false,
                statusBanner = PreflightState.ROBOT_DISCONNECTED.banner,
                detail = "Connect to the Raspberry Pi over local Wi-Fi/TCP before starting autonomous work.",
                coveragePlan = covPlan
            )
        }

        // STOP latch / safety fault overrides all planning and execution states
        if (telemetry.stopLatched || telemetry.faultActive) {
            return PreflightReport(
                state = PreflightState.STOP_LATCHED,
                authorizedToStart = false,
                workAreaValid = workAreaValid,
                coveragePlanValid = covPlan.valid,
                transitPlanValid = false,
                statusBanner = if (telemetry.stopLatched) "STOP LATCHED" else "SAFETY FAULT ACTIVE",
                detail = "Clear STOP latch via authorized restart before starting any task.",
                coveragePlan = covPlan
            )
        }

        val loc = telemetry.localization

        // State B — Connected, but localization unavailable
        if (loc.status == "UNAVAILABLE") {
            return PreflightReport(
                state = PreflightState.ROBOT_POSITION_UNKNOWN,
                authorizedToStart = false,
                workAreaValid = workAreaValid,
                coveragePlanValid = covPlan.valid,
                transitPlanValid = false,
                statusBanner = PreflightState.ROBOT_POSITION_UNKNOWN.banner,
                detail = loc.reason.ifBlank { "WAITING FOR RSSI MEASUREMENTS" },
                coveragePlan = covPlan
            )
        }

        // State C — RSSI available, but confidence / freshness / calibration insufficient
        if (loc.status == "UNCERTAIN" || !loc.fresh || !loc.valid || loc.confidence < config.minConfidence) {
            return PreflightReport(
                state = PreflightState.LOCALIZATION_UNCERTAIN,
                authorizedToStart = false,
                workAreaValid = workAreaValid,
                coveragePlanValid = covPlan.valid,
                transitPlanValid = false,
                statusBanner = PreflightState.LOCALIZATION_UNCERTAIN.banner,
                detail = loc.reason.ifBlank { "RSSI measurements are noisy, stale, or uncalibrated." },
                coveragePlan = covPlan
            )
        }

        if (!workAreaValid || !covPlan.valid) {
            return PreflightReport(
                state = PreflightState.WORK_AREA_INVALID,
                authorizedToStart = false,
                workAreaValid = workAreaValid,
                coveragePlanValid = covPlan.valid,
                transitPlanValid = false,
                statusBanner = PreflightState.WORK_AREA_INVALID.banner,
                detail = covPlan.error.ifBlank { "Draw and confirm a valid non-intersecting work area." },
                coveragePlan = covPlan
            )
        }

        // State D — Configurable approach distance threshold (default 10m)
        if (loc.hasPose2d && loc.status == "RELATIVE_POSE_2D") {
            val distToArea = PolygonCoveragePlanner.distancePointToPolygon(Point2D(telemetry.x, telemetry.y), workAreaMetric)
            if (distToArea > config.maxApproachDistanceMeters) {
                return PreflightReport(
                    state = PreflightState.ROBOT_OUTSIDE_WORK_ZONE,
                    authorizedToStart = false,
                    workAreaValid = true,
                    coveragePlanValid = true,
                    transitPlanValid = false,
                    statusBanner = PreflightState.ROBOT_OUTSIDE_WORK_ZONE.banner,
                    detail = String.format(
                        Locale.US,
                        "Estimated robot-to-work-area distance %.1fm (±%.1fm) exceeds %.1fm threshold.",
                        distToArea, loc.distanceUncertaintyMeters, config.maxApproachDistanceMeters
                    ),
                    coveragePlan = covPlan
                )
            }
        } else if (loc.hasDistance) {
            val dPr = loc.distanceMeters
            val uncPr = loc.distanceUncertaintyMeters
            if (phoneContext.phoneGpsAvailable) {
                val minPossibleRobotToArea = when {
                    dPr > phoneContext.phoneToWorkAreaMaxM -> dPr - phoneContext.phoneToWorkAreaMaxM
                    phoneContext.phoneToWorkAreaMinM > dPr -> phoneContext.phoneToWorkAreaMinM - dPr
                    else -> 0.0
                }
                if (minPossibleRobotToArea > config.maxApproachDistanceMeters) {
                    return PreflightReport(
                        state = PreflightState.ROBOT_OUTSIDE_WORK_ZONE,
                        authorizedToStart = false,
                        workAreaValid = true,
                        coveragePlanValid = true,
                        transitPlanValid = false,
                        statusBanner = PreflightState.ROBOT_OUTSIDE_WORK_ZONE.banner,
                        detail = String.format(
                            Locale.US,
                            "Robot-to-work-area lower bound ~%.1fm (phone-to-robot %.1fm ±%.1fm, phone-to-area %.1fm ±%.1fm) exceeds %.1fm threshold.",
                            minPossibleRobotToArea, dPr, uncPr,
                            phoneContext.phoneToWorkAreaMinM, phoneContext.phoneGpsUncertaintyM,
                            config.maxApproachDistanceMeters
                        ),
                        coveragePlan = covPlan
                    )
                }
            } else if (dPr > config.maxApproachDistanceMeters) {
                return PreflightReport(
                    state = PreflightState.ROBOT_OUTSIDE_WORK_ZONE,
                    authorizedToStart = false,
                    workAreaValid = true,
                    coveragePlanValid = true,
                    transitPlanValid = false,
                    statusBanner = PreflightState.ROBOT_OUTSIDE_WORK_ZONE.banner,
                    detail = String.format(
                        Locale.US,
                        "Phone-to-robot RSSI distance ~%.1fm (±%.1fm) exceeds %.1fm threshold.",
                        dPr, uncPr, config.maxApproachDistanceMeters
                    ),
                    coveragePlan = covPlan
                )
            }
        }

        val transit = PolygonCoveragePlanner.planTransit(
            localization = loc,
            robotPose = if (loc.hasPose2d) Point2D(telemetry.x, telemetry.y) else null,
            coveragePlan = covPlan,
            obstacles = telemetry.obstacles,
            obstacleMapVerified = obstacleMapVerified
        )
        val transitOk = transit.valid && (!config.requireVerifiedObstacleMapForTransit || transit.executable)

        if (config.require2dPoseForAutonomousWork && !loc.hasPose2d) {
            return PreflightReport(
                state = PreflightState.TRANSIT_NOT_AVAILABLE,
                authorizedToStart = false,
                workAreaValid = true,
                coveragePlanValid = true,
                transitPlanValid = false,
                statusBanner = PreflightState.TRANSIT_NOT_AVAILABLE.banner,
                detail = "Valid scalar RSSI distance only; 2D robot pose is required before authorizing autonomous work.",
                coveragePlan = covPlan,
                transitPlan = transit
            )
        }

        if (!transitOk) {
            return PreflightReport(
                state = PreflightState.TRANSIT_NOT_AVAILABLE,
                authorizedToStart = false,
                workAreaValid = true,
                coveragePlanValid = true,
                transitPlanValid = false,
                statusBanner = PreflightState.TRANSIT_NOT_AVAILABLE.banner,
                detail = transit.reason,
                coveragePlan = covPlan,
                transitPlan = transit
            )
        }

        // State E — All checks valid; still requires explicit user start
        return PreflightReport(
            state = PreflightState.READY_FOR_USER_AUTHORIZATION,
            authorizedToStart = true,
            workAreaValid = true,
            coveragePlanValid = true,
            transitPlanValid = true,
            statusBanner = PreflightState.READY_FOR_USER_AUTHORIZATION.banner,
            detail = "Work area, coverage path, transit path, and localization validated. Tap Start to authorize.",
            coveragePlan = covPlan,
            transitPlan = transit
        )
    }

    fun formatCompactDiagnostics(telemetry: TelemetrySnapshot, report: PreflightReport): String {
        val loc = telemetry.localization
        val connStr = if (telemetry.connected) "TCP Connected" else "ROBOT DISCONNECTED"
        val distStr = if (loc.hasDistance) {
            String.format(Locale.US, "~%.1fm (±%.1fm)", loc.distanceMeters, loc.distanceUncertaintyMeters)
        } else {
            "N/A"
        }
        val freshStr = when {
            !telemetry.connected -> "N/A"
            loc.sampleCount == 0 -> "No samples"
            loc.fresh -> "Fresh (${loc.ageMs}ms)"
            else -> "STALE (${loc.ageMs}ms)"
        }
        return buildString {
            appendLine("Preflight: ${report.statusBanner}")
            appendLine("Link: $connStr | Loc: ${loc.source} (${loc.status})")
            appendLine("RSSI: $freshStr | Dist: $distStr | Conf: ${String.format(Locale.US, "%.0f%%", loc.confidence * 100.0)} | 2D Pose: ${if (loc.hasPose2d) "Available" else "Unavailable"}")
            appendLine("Area: ${if (report.workAreaValid) "WORK AREA VALIDATED" else "INVALID"} | Coverage: ${if (report.coveragePlanValid) "COVERAGE PATH VALIDATED" else "INVALID"} | Transit: ${if (report.transitPlanValid) "VALIDATED" else "NOT AVAILABLE"}")
            append(report.detail)
        }
    }
}
