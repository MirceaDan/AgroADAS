package com.agroadas.controller

import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test
import java.io.File

class HomeScreenAndGlbTest {

    @Test
    fun bundledAgroadasTractorGlbParsesCleanlyWithMultipleParts() {
        val candidates = listOf(
            File("src/main/assets/models/agroadas_tractor.glb"),
            File("app/src/main/assets/models/agroadas_tractor.glb"),
            File("android/app/src/main/assets/models/agroadas_tractor.glb")
        )
        val glbFile = candidates.firstOrNull { it.exists() }
        assertTrue("Expected bundled agroadas_tractor.glb asset to exist", glbFile != null)

        val loaded = GlbModelLoader.load(glbFile!!.readBytes())
        assertTrue("Expected GLB to parse cleanly: $loaded", loaded is GlbLoadResult.Success)
        val model = (loaded as GlbLoadResult.Success).model
        assertTrue("Expected multiple PBR meshes in tractor GLB", model.primitives.size >= 6)
        assertTrue("Expected non-zero radius", model.radius > 0.5f)
        assertTrue("Expected rich geometry (> 500 triangles), got ${model.totalTriangles}", model.totalTriangles > 500)
    }

    @Test
    fun invalidOrTruncatedGlbReturnsFailureForFallback() {
        val result = GlbModelLoader.load(byteArrayOf(1, 2, 3, 4))
        assertTrue("Expected GlbModelLoader to return Failure for invalid GLB bytes", result is GlbLoadResult.Failure)
    }

    @Test
    fun homeScreenPresenterDisplaysConciseStatusAndEmergencyStop() {
        val activeTel = TelemetrySnapshot(
            connected = true,
            backendLabel = "TCP 192.168.4.1:8765",
            task = "MOWING",
            state = "ACTIVE",
            x = 1.0f,
            y = 2.0f,
            yawRad = 0.0f,
            scaleMode = "METRIC",
            batteryPercent = 82.0f,
            batteryValid = true,
            stopLatched = false,
            faultActive = false,
            faultCode = "NONE",
            stopSource = "NONE",
            progressPercent = 42.6f,
            mappedBoundaries = emptyList(),
            obstacles = emptyList(),
            plannedRoute = emptyList(),
            completedWaypoints = 0
        )
        val summary = HomeScreenPresenter.summarize(activeTel, usingTcp = true)
        assertEquals("TCP · ONLINE", summary.connectionBadge)
        assertEquals("ROBOT SERVER (TCP)", summary.modeBadge)
        assertEquals("82%", summary.batteryLabel)
        assertEquals("MOWING", summary.taskLabel)
        assertEquals("ACTIVE", summary.stateLabel)
        assertTrue(summary.showMissionProgress)
        assertEquals(42, summary.missionProgressPercent)
        assertFalse(summary.emergencyStopActive)

        val stoppedTel = activeTel.copy(
            state = "STOPPED_LATCHED",
            stopLatched = true,
            stopSource = "ANDROID_STOP",
            task = "NONE"
        )
        val stoppedSummary = HomeScreenPresenter.summarize(stoppedTel, usingTcp = false)
        assertEquals("SIMULATED · READY", stoppedSummary.connectionBadge)
        assertEquals("SIMULATION", stoppedSummary.modeBadge)
        assertTrue(stoppedSummary.emergencyStopActive)
        assertEquals("STOPPED_LATCHED", stoppedSummary.stateLabel)

        // Verify distinct capture banner states
        assertTrue(
            HomeScreenPresenter.formatCaptureBanner(
                CaptureState(status = CaptureStatus.REQUEST_ACCEPTED, requestId = "r1")
            ).contains("Request accepted")
        )
        assertTrue(
            HomeScreenPresenter.formatCaptureBanner(
                CaptureState(status = CaptureStatus.IN_PROGRESS, requestId = "r1")
            ).contains("in progress")
        )
        assertTrue(
            HomeScreenPresenter.formatCaptureBanner(
                CaptureState(status = CaptureStatus.CAPTURE_SUCCEEDED, imagePath = "a.jpg")
            ).contains("Capture succeeded")
        )
        assertTrue(
            HomeScreenPresenter.formatCaptureBanner(
                CaptureState(status = CaptureStatus.IMAGE_RETRIEVED, imagePath = "a.jpg")
            ).contains("Image retrieved successfully")
        )
        assertTrue(
            HomeScreenPresenter.formatCaptureBanner(
                CaptureState(status = CaptureStatus.CAPTURE_FAILED, errorMessage = "No camera")
            ).contains("No camera")
        )
    }
}
