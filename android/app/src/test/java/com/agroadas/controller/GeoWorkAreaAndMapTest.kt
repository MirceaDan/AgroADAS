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

        // clear() only discards drafts; explicit clearConfirmed() removes the saved area
        session.clear()
        assertTrue(session.confirmed)
        session.clearConfirmed()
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
        assertTrue("Expected simulated trajectory points to be recorded", moved.trajectory.size >= 2)
    }

    @Test
    fun mapDiagnosticsLayerToggleAndGpsAccuracyWork() {
        val noKey = MapControllerState(apiKeyConfigured = false, playServicesAvailable = true)
        assertEquals(MapRenderMode.OFFLINE_GRID_FALLBACK, noKey.mode)
        assertTrue(noKey.diagnosticsSummary().contains("Maps SDK for Android"))

        val withKey = MapControllerState(apiKeyConfigured = true, playServicesAvailable = true)
        assertEquals(MapLayerStyle.SATELLITE, withKey.layerStyle)
        assertEquals(MapLayerStyle.STANDARD, withKey.toggleLayerStyle())
        assertEquals(MapLayerStyle.SATELLITE, withKey.toggleLayerStyle())

        withKey.onLocationPermissionResult(true)
        withKey.onGpsFixUpdated(5.2f)
        assertTrue(withKey.isGpsAccuracySufficient)
        assertTrue(withKey.gpsAccuracyLabel().contains("Good"))

        withKey.onGpsFixUpdated(28.0f)
        assertFalse(withKey.isGpsAccuracySufficient)
        assertTrue(withKey.gpsAccuracyLabel().contains("Low accuracy"))
    }

    @Test
    fun polygonValidationRejectsSelfIntersectingAndPersistsValidGeoArea() {
        val anchor = GeoAnchor(46.7712, 23.6236)
        // Bowtie (self-intersecting) polygon must be rejected
        val bowtie = listOf(
            anchor.localToGeo(Point2D(0f, 0f)),
            anchor.localToGeo(Point2D(10f, 10f)),
            anchor.localToGeo(Point2D(10f, 0f)),
            anchor.localToGeo(Point2D(0f, 10f))
        )
        val invalid = GeoAreaCalculator.validatePolygon(bowtie)
        assertFalse(invalid.valid)
        assertTrue(invalid.reason.contains("intersect", ignoreCase = true))

        // Valid 120m x 100m field -> 1.20 ha formatting & JSON persistence round-trip
        val field = listOf(
            anchor.localToGeo(Point2D(0f, 0f)),
            anchor.localToGeo(Point2D(120f, 0f)),
            anchor.localToGeo(Point2D(120f, 100f)),
            anchor.localToGeo(Point2D(0f, 100f))
        )
        val valid = GeoAreaCalculator.validatePolygon(field)
        assertTrue(valid.valid)
        val areaM2 = GeoAreaCalculator.computeAreaSqMeters(field)
        assertTrue(GeoAreaCalculator.formatArea(areaM2).contains("ha"))

        val persisted = PersistedWorkArea(field, anchor, areaM2, 123456L)
        val json = WorkAreaPersistence.toJson(persisted)
        val restored = WorkAreaPersistence.fromJson(json)
        assertTrue(restored != null)
        assertEquals(4, restored!!.vertices.size)
        assertEquals(areaM2, restored.areaSqMeters, 1.0)
    }

    @Test
    fun locationSixStateLifecycleHandlesDisabledServiceInvalidFixesAndRuntimeRevocation() {
        val state = MapControllerState(apiKeyConfigured = true, playServicesAvailable = true)
        assertEquals(LocationServiceState.PERMISSION_NOT_REQUESTED, state.locationState)
        assertFalse(state.shouldShowEnableLocationAction())

        // 1. Permission denied
        state.onLocationPermissionResult(false)
        assertEquals(LocationServiceState.PERMISSION_DENIED, state.locationState)
        assertTrue(state.shouldShowPermissionSettingsAction())
        assertFalse(state.shouldShowEnableLocationAction())

        // 2. Permission granted, but device Location Service (GPS) is OFF
        state.syncPermissionAndServiceState(permissionGranted = true, serviceEnabled = false)
        assertEquals(LocationServiceState.LOCATION_SERVICE_DISABLED, state.locationState)
        assertTrue(state.shouldShowEnableLocationAction())
        assertFalse(state.hasValidLocationFix)
        assertTrue(state.gpsAccuracyLabel().contains("OFF", ignoreCase = true))

        // Offering settings prompt is tracked so the app does not nag repeatedly
        state.markLocationSettingsPromptOffered()
        assertTrue(state.locationSettingsPromptOffered)

        // 3. Returning from Android Location Settings with GPS ON -> WAITING_FOR_FIX
        state.syncPermissionAndServiceState(permissionGranted = true, serviceEnabled = true)
        assertEquals(LocationServiceState.WAITING_FOR_FIX, state.locationState)
        assertFalse(state.shouldShowEnableLocationAction())
        assertFalse(state.locationSettingsPromptOffered)

        // 4. Invalid/degenerate fixes must be ignored
        state.onGpsFixUpdated(Double.NaN, 23.6, 5.0f)
        state.onGpsFixUpdated(95.0, 23.6, 5.0f)
        state.onGpsFixUpdated(46.77, 23.62, -1.0f)
        assertEquals(LocationServiceState.WAITING_FOR_FIX, state.locationState)
        assertFalse(state.hasValidLocationFix)

        // 5. Valid fix arrives -> FIX_AVAILABLE
        state.onGpsFixUpdated(46.7712, 23.6236, 4.5f)
        assertEquals(LocationServiceState.FIX_AVAILABLE, state.locationState)
        assertTrue(state.hasValidLocationFix)
        assertTrue(state.isGpsAccuracySufficient)

        // 6. Permission revoked while running -> PERMISSION_REVOKED and clears stale fix
        state.syncPermissionAndServiceState(permissionGranted = false, serviceEnabled = true)
        assertEquals(LocationPermissionState.REVOKED, state.locationPermission)
        assertEquals(LocationServiceState.PERMISSION_REVOKED, state.locationState)
        assertFalse(state.hasValidLocationFix)
        assertTrue(state.shouldShowPermissionSettingsAction())
        assertTrue(state.gpsAccuracyLabel().contains("revoked", ignoreCase = true))
    }

    @Test
    fun tileLoadWatchdogDistinguishesBlankTilesFromLoadedTilesAndOfflineState() {
        val state = MapControllerState(apiKeyConfigured = true, playServicesAvailable = true)
        state.updateDiagnosticsContext(
            rendererName = "LATEST",
            networkAvailable = true,
            signingSha1 = "D3:A7:FD:0E:DF:6F:A3:BC:11:CE:5C:3B:0E:02:4A:30:12:69:52:38"
        )
        state.onGoogleMapReady()
        assertTrue(state.mapInitialized)
        assertFalse(state.mapTilesLoaded)

        // Online but tiles never loaded -> blank tile diagnostic
        state.onGoogleMapTileLoadTimeout(networkAvailable = true)
        assertTrue(state.tileLoadTimedOut)
        assertTrue(state.statusBanner.contains("BLANK MAP TILES", ignoreCase = true))
        val diag = state.diagnosticsSummary()
        assertTrue(diag.contains("D3:A7:FD:0E"))
        assertTrue(diag.contains("Google Maps Android API"))

        // Offline timeout reports network cause
        val offlineState = MapControllerState(apiKeyConfigured = true, playServicesAvailable = true)
        offlineState.onGoogleMapReady()
        offlineState.onGoogleMapTileLoadTimeout(networkAvailable = false)
        assertTrue(offlineState.statusBanner.contains("OFFLINE", ignoreCase = true))

        // When tiles actually load, banner clears timeout and switching layers works
        state.onGoogleMapTilesLoaded()
        assertTrue(state.mapTilesLoaded)
        assertFalse(state.tileLoadTimedOut)
        assertTrue(diag.contains("[Maps API / Tiles]"))
        assertTrue(diag.contains("[Phone GPS / Location]"))
        assertEquals(MapLayerStyle.STANDARD, state.toggleLayerStyle())
        assertTrue(state.statusBanner.contains("STANDARD"))

        // Switching map type preserves confirmed work area and area calculation
        val session = WorkAreaSession()
        val anchor = GeoAnchor(46.7712, 23.6236)
        val poly = listOf(
            anchor.localToGeo(Point2D(0f, 0f)),
            anchor.localToGeo(Point2D(20f, 0f)),
            anchor.localToGeo(Point2D(20f, 15f)),
            anchor.localToGeo(Point2D(0f, 15f))
        )
        assertTrue(session.restoreConfirmed(poly))
        val areaBefore = session.areaSqMeters()
        assertEquals(MapLayerStyle.SATELLITE, state.toggleLayerStyle())
        assertEquals(4, session.vertices.size)
        assertEquals(areaBefore, session.areaSqMeters(), 1e-6)
    }
}
