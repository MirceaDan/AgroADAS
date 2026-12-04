package com.agroadas.controller

import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test

class GeoWorkAreaAndMapTest {

    @Test
    fun locationPermissionGrantedAndDeniedUpdateMapControllerState() {
        val state = MapControllerState(apiKeyConfigured = true, playServicesAvailable = true)
        assertEquals(MapRenderMode.GOOGLE_MAPS, state.mode)
        assertEquals(LocationPermissionState.NOT_REQUESTED, state.locationPermission)

        state.onLocationPermissionResult(false)
        assertEquals(LocationPermissionState.DENIED, state.locationPermission)
        assertEquals(MapRenderMode.GOOGLE_MAPS, state.mode)
        assertTrue(state.statusBanner.contains("denied", ignoreCase = true))

        state.onLocationPermissionResult(true)
        assertEquals(LocationPermissionState.GRANTED, state.locationPermission)
        state.onGoogleMapReady()
        assertTrue(state.mapInitialized)
        assertTrue(state.statusBanner.contains("ready", ignoreCase = true))
    }

    @Test
    fun missingApiKeyOrLoadErrorFallsBackToLocalGridGracefully() {
        val noKey = MapControllerState(apiKeyConfigured = false, playServicesAvailable = true)
        assertEquals(MapRenderMode.OFFLINE_GRID_FALLBACK, noKey.mode)
        assertTrue(noKey.statusBanner.contains("API key", ignoreCase = true))

        val runtimeErr = MapControllerState(apiKeyConfigured = true, playServicesAvailable = true)
        runtimeErr.onGoogleMapLoadError("Network tiles unavailable")
        assertEquals(MapRenderMode.OFFLINE_GRID_FALLBACK, runtimeErr.mode)
        assertFalse(runtimeErr.mapInitialized)
        assertTrue(runtimeErr.statusBanner.contains("Network tiles unavailable"))
    }

    @Test
    fun polygonDrawingScreenToGeoConversionEditingAndAreaCalculation() {
        val anchor = GeoAnchor(46.7712, 23.6236)
        val session = WorkAreaSession()

        // Screen-to-geo projector mapping 10px = 1m east/north from anchor
        val projector = ScreenToGeoProjector { sx, sy ->
            anchor.localToGeo(Point2D(sx / 10.0f, sy / 10.0f))
        }

        // Disabled drawing mode ignores touch points so pan/zoom aren't disrupted
        assertFalse(session.addPointFromScreen(0f, 0f, projector))
        assertTrue(session.vertices.isEmpty())

        // Enable drawing mode and trace a 10m x 5m rectangle (50 m^2)
        session.setDrawingMode(true)
        assertTrue(session.addPointFromScreen(0f, 0f, projector, enforceMinSpacing = false))
        assertTrue(session.addPointFromScreen(100f, 0f, projector, enforceMinSpacing = true))
        assertTrue(session.addPointFromScreen(100f, 50f, projector, enforceMinSpacing = true))
        assertTrue(session.addPointFromScreen(0f, 50f, projector, enforceMinSpacing = true))
        assertEquals(4, session.vertices.size)

        val area = session.areaSqMeters()
        assertEquals(50.0, area, 0.5)

        // Undo & re-add editing
        assertTrue(session.undoLastPoint())
        assertEquals(3, session.vertices.size)
        assertTrue(session.addPointFromScreen(0f, 50f, projector, enforceMinSpacing = false))
        assertTrue(session.canConfirm())
        assertTrue(session.confirm())
        assertTrue(session.confirmed)
        assertFalse(session.drawingModeEnabled)

        // Clear resets state
        session.clear()
        assertTrue(session.vertices.isEmpty())
        assertFalse(session.confirmed)
        assertEquals(0.0, session.areaSqMeters(), 1e-6)
    }

    @Test
    fun polygonRemainsStableInGeoCoordinatesAcrossCameraZoomAndPan() {
        val anchor = GeoAnchor(46.7712, 23.6236)
        val session = WorkAreaSession()
        session.setDrawingMode(true)

        // Initial camera zoom/pan
        val projectorBefore = ScreenToGeoProjector { sx, sy ->
            anchor.localToGeo(Point2D(sx / 10.0f, sy / 10.0f))
        }
        session.addPointFromScreen(0f, 0f, projectorBefore, enforceMinSpacing = false)
        session.addPointFromScreen(80f, 0f, projectorBefore, enforceMinSpacing = false)
        session.addPointFromScreen(80f, 60f, projectorBefore, enforceMinSpacing = false)
        session.addPointFromScreen(0f, 60f, projectorBefore, enforceMinSpacing = false)
        session.confirm()

        val snapshotBefore = session.vertices.toList()
        val areaBefore = session.areaSqMeters()

        // Changing camera/projection does not mutate stored geo vertices
        val metricPoly = session.toLocalMetricPolygon(anchor)
        assertEquals(4, metricPoly.size)
        assertEquals(snapshotBefore, session.vertices)
        assertEquals(areaBefore, session.areaSqMeters(), 1e-6)
        assertEquals(48.0, areaBefore, 0.5)
    }

    @Test
    fun routeVisualizationAndSimulatedMovementMapBackToGeoCoordinates() {
        val anchor = GeoAnchor(46.7712, 23.6236)
        val session = WorkAreaSession()
        session.setDrawingMode(true)
        val projector = ScreenToGeoProjector { sx, sy -> anchor.localToGeo(Point2D(sx, sy)) }
        session.addPointFromScreen(0f, 0f, projector, enforceMinSpacing = false)
        session.addPointFromScreen(6f, 0f, projector, enforceMinSpacing = false)
        session.addPointFromScreen(6f, 4f, projector, enforceMinSpacing = false)
        session.addPointFromScreen(0f, 4f, projector, enforceMinSpacing = false)
        assertTrue(session.confirm())

        val backend = SimulatedRobotBackend()
        backend.startCoverage("MOWING", session.toLocalMetricPolygon(anchor))
        val initial = backend.currentTelemetry()
        assertTrue(initial.plannedRoute.size >= 2)

        val geoRoute = session.localRouteToGeo(initial.plannedRoute, anchor)
        assertEquals(initial.plannedRoute.size, geoRoute.size)

        val poseStart = session.localPoseToGeo(initial.x, initial.y, anchor)
        repeat(20) { backend.tick(0.1f) }
        val moved = backend.currentTelemetry()
        val poseAfter = session.localPoseToGeo(moved.x, moved.y, anchor)
        assertTrue("Expected simulated robot to move along route", moved.progressPercent > 0f)
        assertTrue(
            "Expected geo marker position to update",
            poseStart.lat != poseAfter.lat || poseStart.lng != poseAfter.lng
        )
    }
}
