package com.agroadas.controller

import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertTrue
import org.junit.Test
import kotlin.math.hypot

class RssiPreflightAndCoverageTest {

    @Test
    fun polygonCoverageClipsConcaveElongatedAndIrregularPolygonsStrictlyInside() {
        val cfg = CoveragePlannerConfig.forTask("PLOWING")

        // 1. Elongated diagonal garden (like real field test)
        val elongated = listOf(
            Point2D(0f, 0f), Point2D(14f, 4f), Point2D(13f, 7f), Point2D(-1f, 3f)
        )
        val elongPlan = PolygonCoveragePlanner.generatePlan(elongated, cfg)
        assertTrue(elongPlan.valid)
        assertTrue(elongPlan.totalPasses >= 3)
        for (wp in elongPlan.waypoints.filter { it.toolActive }) {
            assertTrue(PolygonCoveragePlanner.isPointInsidePolygon(wp.point, elongated, cfg.boundaryToleranceM))
        }

        // 2. Concave U-shaped polygon: must never bridge across exterior bay (x in 3.1..6.9, y > 3.1)
        val concaveU = listOf(
            Point2D(0f, 0f), Point2D(10f, 0f), Point2D(10f, 8f), Point2D(7f, 8f),
            Point2D(7f, 3f), Point2D(3f, 3f), Point2D(3f, 8f), Point2D(0f, 8f)
        )
        val concPlan = PolygonCoveragePlanner.generatePlan(concaveU, cfg)
        assertTrue(concPlan.valid)
        assertTrue(concPlan.totalPasses >= 6)
        for (wp in concPlan.waypoints.filter { it.toolActive }) {
            assertTrue(PolygonCoveragePlanner.isPointInsidePolygon(wp.point, concaveU, cfg.boundaryToleranceM))
            val inExteriorBay = wp.point.x > 3.1f && wp.point.x < 6.9f && wp.point.y > 3.1f
            assertFalse("Active waypoint leaked into concave exterior bay: $wp", inExteriorBay)
        }

        // 3. Irregular pentagon
        val irreg = listOf(
            Point2D(0f, 1f), Point2D(5f, 0f), Point2D(9f, 3.5f), Point2D(6f, 7f), Point2D(1f, 5.5f)
        )
        val irregPlan = PolygonCoveragePlanner.generatePlan(irreg, cfg)
        assertTrue(irregPlan.valid)
        for (wp in irregPlan.waypoints.filter { it.toolActive }) {
            assertTrue(PolygonCoveragePlanner.isPointInsidePolygon(wp.point, irreg, cfg.boundaryToleranceM))
        }
    }

    @Test
    fun polygonCoverageRejectsInvalidDegenerateSelfIntersectingAndInfeasibleTurns() {
        val cfg = CoveragePlannerConfig.forTask("PLOWING")
        assertFalse(PolygonCoveragePlanner.generatePlan(emptyList(), cfg).valid)
        assertFalse(
            PolygonCoveragePlanner.generatePlan(
                listOf(Point2D(0f, 0f), Point2D(5f, 0f), Point2D(10f, 0f)), cfg
            ).valid
        )
        assertFalse(
            PolygonCoveragePlanner.generatePlan(
                listOf(Point2D(0f, 0f), Point2D(6f, 6f), Point2D(6f, 0f), Point2D(0f, 6f)), cfg
            ).valid
        )

        val narrow = listOf(Point2D(0f, 0f), Point2D(12f, 0f), Point2D(12f, 3f), Point2D(0f, 3f))
        val infeasibleTurn = cfg.copy(minTurnRadiusM = 5.0)
        val res = PolygonCoveragePlanner.generatePlan(narrow, infeasibleTurn)
        assertFalse(res.valid)
        assertTrue(res.error.contains("turning", ignoreCase = true))
    }

    @Test
    fun preflightGateEnforcesStatesAThroughEAndStopLatch() {
        val yard = listOf(Point2D(0f, 0f), Point2D(8f, 0f), Point2D(8f, 6f), Point2D(0f, 6f))
        val baseTelemetry = TelemetrySnapshot(
            connected = false,
            backendLabel = "TCP 192.168.4.1:8765",
            task = "NONE",
            state = "IDLE",
            x = -2f,
            y = 2f,
            yawRad = 0f,
            scaleMode = "METRIC",
            batteryPercent = 85f,
            batteryValid = true,
            stopLatched = false,
            faultActive = false,
            faultCode = "NONE",
            stopSource = "NONE",
            progressPercent = 0f,
            mappedBoundaries = emptyList(),
            obstacles = emptyList(),
            plannedRoute = emptyList(),
            completedWaypoints = 0,
            localization = LocalizationTelemetry(status = "DISCONNECTED")
        )

        // State A: Disconnected
        val rA = PreflightGate.evaluate(baseTelemetry, yard, "PLOWING")
        assertEquals(PreflightState.ROBOT_DISCONNECTED, rA.state)
        assertFalse(rA.authorizedToStart)

        // State B: Connected, localization unavailable
        val rB = PreflightGate.evaluate(
            baseTelemetry.copy(connected = true, localization = LocalizationTelemetry(status = "UNAVAILABLE")),
            yard, "PLOWING"
        )
        assertEquals(PreflightState.ROBOT_POSITION_UNKNOWN, rB.state)
        assertFalse(rB.authorizedToStart)

        // State C: RSSI uncertain / stale
        val rC = PreflightGate.evaluate(
            baseTelemetry.copy(
                connected = true,
                localization = LocalizationTelemetry(source = "WIFI_RSSI", status = "UNCERTAIN", fresh = false)
            ),
            yard, "PLOWING"
        )
        assertEquals(PreflightState.LOCALIZATION_UNCERTAIN, rC.state)
        assertFalse(rC.authorizedToStart)

        // State D: Scalar RSSI + phone 25m from work area -> ROBOT OUTSIDE WORK ZONE
        val scalarLoc = LocalizationTelemetry(
            source = "WIFI_RSSI",
            status = "RELATIVE_DISTANCE_ONLY",
            valid = true,
            fresh = true,
            calibrated = true,
            hasDistance = true,
            distanceMeters = 2.0,
            distanceUncertaintyMeters = 0.5,
            hasPose2d = false,
            confidence = 0.85,
            sampleCount = 5
        )
        val rD = PreflightGate.evaluate(
            baseTelemetry.copy(connected = true, localization = scalarLoc),
            yard, "PLOWING",
            phoneContext = PhoneWorkAreaContext(true, 25.0, 33.0, 2.0)
        )
        assertEquals(PreflightState.ROBOT_OUTSIDE_WORK_ZONE, rD.state)
        assertFalse(rD.authorizedToStart)

        // Scalar RSSI near work area still blocks autonomous work without 2D pose
        val rNoPose = PreflightGate.evaluate(
            baseTelemetry.copy(connected = true, localization = scalarLoc),
            yard, "PLOWING",
            phoneContext = PhoneWorkAreaContext(true, 1.0, 9.0, 1.5)
        )
        assertEquals(PreflightState.TRANSIT_NOT_AVAILABLE, rNoPose.state)
        assertFalse(rNoPose.authorizedToStart)

        // State E: Valid 2D pose inside 10m + verified obstacles -> READY FOR USER AUTHORIZATION
        val pose2dLoc = scalarLoc.copy(status = "RELATIVE_POSE_2D", hasPose2d = true)
        val rE = PreflightGate.evaluate(
            baseTelemetry.copy(connected = true, localization = pose2dLoc),
            yard, "PLOWING",
            obstacleMapVerified = true
        )
        assertEquals(PreflightState.READY_FOR_USER_AUTHORIZATION, rE.state)
        assertTrue(rE.authorizedToStart)
        assertTrue(rE.transitPlanValid)

        // STOP latch overrides State E
        val rStop = PreflightGate.evaluate(
            baseTelemetry.copy(connected = true, stopLatched = true, localization = pose2dLoc),
            yard, "PLOWING",
            obstacleMapVerified = true
        )
        assertFalse(rStop.authorizedToStart)
    }

    @Test
    fun simulatedBackendDoesNotTeleportAndClipsRouteToPolygon() {
        val backend = SimulatedRobotBackend()
        val initial = backend.currentTelemetry()
        // Far elongated polygon (~80m away from initial x=0.5, y=0.5)
        val farPoly = listOf(
            Point2D(80f, 80f), Point2D(94f, 84f), Point2D(93f, 87f), Point2D(79f, 83f)
        )
        backend.startCoverage("PLOWING", farPoly)
        val after = backend.currentTelemetry()
        // Must NOT teleport robot to (firstWp.x - 4, firstWp.y - 3)
        assertEquals(initial.x, after.x, 1e-3f)
        assertEquals(initial.y, after.y, 1e-3f)
        assertTrue(after.plannedRoute.isNotEmpty())
        assertTrue(after.transitRoute.size >= 2)
        // Every coverage route waypoint must lie inside the elongated polygon
        for (pt in after.plannedRoute) {
            assertTrue(PolygonCoveragePlanner.isPointInsidePolygon(pt, farPoly, 0.08))
        }
        assertTrue(hypot((after.transitRoute.first().x - initial.x).toDouble(), (after.transitRoute.first().y - initial.y).toDouble()) < 0.1)
    }

    @Test
    fun protocolCodecParsesAdditiveLocalizationObject() {
        val json = """
            {
              "protocol_version": "1.0",
              "timestamp_ms": 1234,
              "task": "NONE",
              "state": "IDLE",
              "pose": {"x": 0.5, "y": 0.5, "yaw": 0.0, "scale_mode": "METRIC", "valid": true},
              "localization": {
                "source": "WIFI_RSSI",
                "status": "RELATIVE_DISTANCE_ONLY",
                "valid": true,
                "fresh": true,
                "age_ms": 120,
                "calibrated": true,
                "has_distance": true,
                "distance_m": 4.2,
                "distance_uncertainty_m": 0.9,
                "has_pose_2d": false,
                "confidence": 0.78,
                "filtered_rssi_dbm": -57.4,
                "sample_count": 7,
                "interface": "wlan0",
                "reason": "Scalar distance only"
              },
              "battery": {"percent": 86.0, "valid": true},
              "safety": {"stop_latched": false, "fault_active": false, "stop_source": "NONE", "fault_code": "NONE"},
              "work_progress": {"percent": 0.0, "completed_waypoints": 0, "total_waypoints": 0}
            }
        """.trimIndent()
        val snap = ProtocolCodec.parseTelemetryJson(json)
        assertNotNull(snap)
        assertEquals("WIFI_RSSI", snap!!.localization.source)
        assertEquals("RELATIVE_DISTANCE_ONLY", snap.localization.status)
        assertTrue(snap.localization.hasDistance)
        assertFalse(snap.localization.hasPose2d)
        assertEquals(4.2, snap.localization.distanceMeters, 1e-3)
        assertEquals(7, snap.localization.sampleCount)
    }
}
