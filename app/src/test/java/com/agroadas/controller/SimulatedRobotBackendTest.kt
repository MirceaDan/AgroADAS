package com.agroadas.controller

import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test

class SimulatedRobotBackendTest {

    @Test
    fun stopLatchesAndBlocksRestartUntilAuthorized() {
        val backend = SimulatedRobotBackend()
        backend.startCoverage("MOWING", listOf(Point2D(1f, 1f), Point2D(5f, 1f), Point2D(5f, 4f), Point2D(1f, 4f)))
        assertEquals("ACTIVE", backend.currentTelemetry().state)
        assertTrue(backend.currentTelemetry().plannedRoute.isNotEmpty())

        backend.sendImmediateStop()
        val stopped = backend.currentTelemetry()
        assertTrue(stopped.stopLatched)
        assertEquals("STOPPED_LATCHED", stopped.state)
        assertEquals("ANDROID_STOP", stopped.stopSource)
        assertEquals("NONE", stopped.task)

        // Starting a new task while latched must be ignored
        backend.startFollowMe()
        assertEquals("STOPPED_LATCHED", backend.currentTelemetry().state)

        // Wrong key rejected, valid key accepted
        assertFalse(backend.requestAuthorizedRestart("WRONG"))
        assertTrue(backend.currentTelemetry().stopLatched)
        assertTrue(backend.requestAuthorizedRestart("AGROADAS_AUTHORIZED_RESET"))
        assertFalse(backend.currentTelemetry().stopLatched)
        assertEquals("IDLE", backend.currentTelemetry().state)
    }

    @Test
    fun protocolCodecIncludesVersionAndWorkArea() {
        val json = ProtocolCodec.buildStartCoverageCommand(
            "PLOWING",
            listOf(Point2D(0f, 0f), Point2D(4f, 0f), Point2D(4f, 3f)),
            12345L
        )
        assertTrue(json.contains("\"protocol_version\":\"1.0\""))
        assertTrue(json.contains("\"command\":\"START_COVERAGE\""))
        assertTrue(json.contains("\"task\":\"PLOWING\""))
        assertTrue(json.contains("\"work_area\""))
    }

    @Test
    fun simulatedBackendDoesNotFabricateCameraImagesOrVideos() {
        val backend = SimulatedRobotBackend()
        val result = backend.requestImageCapture()
        assertEquals(CaptureStatus.CAPTURE_FAILED, result.status)
        assertTrue((result.errorMessage ?: "").contains("TCP", ignoreCase = true))
        assertTrue(result.imageBytes == null)

        val rec = backend.startVideoRecording()
        assertEquals(RecordingStatus.FAILED, rec.status)
        assertTrue((rec.errorMessage ?: "").contains("TCP", ignoreCase = true))
        assertTrue(rec.videoPath == null)
    }
}
