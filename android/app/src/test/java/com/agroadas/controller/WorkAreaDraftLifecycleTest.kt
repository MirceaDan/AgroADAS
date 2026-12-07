package com.agroadas.controller

import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test
import java.io.File

/**
 * Regression tests for the simplified single-active-work-area Satellite-only map lifecycle.
 * Note: Live Google Maps overlay rendering requires on-device visual verification.
 */
class WorkAreaDraftLifecycleTest {
    private val anchor = GeoAnchor(46.7712, 23.6236)
    private fun p(x: Float, y: Float) = anchor.localToGeo(Point2D(x, y))

    private fun WorkAreaSession.addRect(x0: Float, y0: Float, w: Float, h: Float) {
        addVertex(p(x0, y0))
        addVertex(p(x0 + w, y0))
        addVertex(p(x0 + w, y0 + h))
        addVertex(p(x0, y0 + h))
    }

    @Test
    fun scenario1_openMapWithNoSelectedAreaRejectsStart() {
        val s = WorkAreaSession()
        assertEquals(WorkAreaState.NONE, s.state)
        assertFalse(s.drawingModeEnabled)
        assertFalse(s.hasValidArea)
        assertTrue(s.vertices.isEmpty())
        assertTrue(s.activeVertices.isEmpty())
        assertEquals(0.0, s.areaSqMeters(), 0.0)
        assertTrue(s.toLocalMetricPolygon(anchor).isEmpty())

        // Tapping map while not in Select Area mode must not add vertices
        assertFalse(s.addVertex(p(0f, 0f)))
        assertTrue(s.vertices.isEmpty())

        val startCheck = s.validateForStart()
        assertFalse(startCheck.valid)
        assertTrue(startCheck.reason.contains("No work area", ignoreCase = true))

        // Preflight also rejects empty work area
        val preflight = PreflightGate.evaluate(
            telemetry = SimulatedRobotBackend().currentTelemetry(),
            workAreaMetric = s.toLocalMetricPolygon(anchor),
            task = "MOWING"
        )
        assertFalse(preflight.authorizedToStart)
        assertFalse(preflight.workAreaValid)
    }

    @Test
    fun scenario2_selectAreaAndDrawValidPolygonBecomesSoleActiveAreaAndPassesStart() {
        val s = WorkAreaSession()
        s.beginNewSelection()
        assertTrue(s.drawingModeEnabled)
        assertEquals(WorkAreaState.DRAWING_INCOMPLETE, s.state)

        s.addRect(0f, 0f, 10f, 10f)
        assertEquals(WorkAreaState.VALID, s.state)
        assertTrue(s.hasValidArea)
        assertEquals(4, s.vertices.size)
        assertEquals(4, s.activeVertices.size)
        assertEquals(100.0, s.areaSqMeters(), 1.0)

        val startCheck = s.validateForStart()
        assertTrue(startCheck.valid)
        assertFalse("Start should exit drawing mode", s.drawingModeEnabled)

        val metric = s.toLocalMetricPolygon(anchor)
        assertEquals(4, metric.size)
        val sim = SimulatedRobotBackend()
        sim.startCoverage("MOWING", metric)
        assertTrue(sim.currentTelemetry().plannedRoute.size >= 2)
    }

    @Test
    fun scenario3And4_selectAreaAgainWipesPreviousAndNewPolygonIsSolePlannerInput() {
        val s = WorkAreaSession()
        s.beginNewSelection()
        s.addRect(0f, 0f, 10f, 10f)
        assertEquals(WorkAreaState.VALID, s.state)
        assertEquals(100.0, s.areaSqMeters(), 1.0)

        // Scenario 3: Activating Select Area again immediately wipes previous polygon and area
        s.beginNewSelection()
        assertEquals(WorkAreaState.DRAWING_INCOMPLETE, s.state)
        assertTrue(s.drawingModeEnabled)
        assertFalse(s.hasValidArea)
        assertTrue(s.vertices.isEmpty())
        assertTrue(s.activeVertices.isEmpty())
        assertEquals(0.0, s.areaSqMeters(), 0.0)
        assertTrue(s.toLocalMetricPolygon(anchor).isEmpty())

        // Scenario 4: Draw polygon B in a different location; only B exists and reaches planner
        s.addRect(500f, 500f, 8f, 5f)
        assertEquals(WorkAreaState.VALID, s.state)
        assertEquals(40.0, s.areaSqMeters(), 0.5)
        assertTrue(s.validateForStart().valid)

        val metricB = s.toLocalMetricPolygon(anchor)
        assertEquals(4, metricB.size)
        assertTrue("Planner must receive polygon B only", metricB.all { it.x >= 499f && it.y >= 499f })

        val sim = SimulatedRobotBackend()
        sim.startCoverage("MOWING", metricB)
        val route = sim.currentTelemetry().plannedRoute
        assertTrue(route.size >= 2)
        assertTrue("Planned route must stay inside polygon B", route.all { it.x >= 498f && it.y >= 498f })
    }

    @Test
    fun scenario5_overlappingSelfIntersectingGeometryRejectedAndRecoverableViaSelectArea() {
        val s = WorkAreaSession()
        s.beginNewSelection()
        // Bowtie self-intersecting polygon
        s.addVertex(p(0f, 0f))
        s.addVertex(p(10f, 10f))
        s.addVertex(p(10f, 0f))
        s.addVertex(p(0f, 10f))

        assertEquals(WorkAreaState.INVALID, s.state)
        assertFalse(s.hasValidArea)
        assertTrue(s.activeVertices.isEmpty())
        assertTrue("Planner must never consume self-intersecting polygon", s.toLocalMetricPolygon(anchor).isEmpty())
        assertEquals(0.0, s.areaSqMeters(), 0.0)

        val startCheck = s.validateForStart()
        assertFalse(startCheck.valid)
        assertTrue(startCheck.reason.contains("intersect", ignoreCase = true))

        // User activates Select Area again and draws a clean valid polygon
        s.beginNewSelection()
        assertEquals(WorkAreaState.DRAWING_INCOMPLETE, s.state)
        assertTrue(s.vertices.isEmpty())
        s.addRect(20f, 20f, 6f, 6f)
        assertEquals(WorkAreaState.VALID, s.state)
        assertTrue(s.validateForStart().valid)
        assertEquals(36.0, s.areaSqMeters(), 0.5)
    }

    @Test
    fun scenario6_incompletePolygonRejectsStartAndNeverFeedsPlanner() {
        val s = WorkAreaSession()
        s.beginNewSelection()
        s.addVertex(p(0f, 0f))
        s.addVertex(p(10f, 0f))

        assertEquals(WorkAreaState.DRAWING_INCOMPLETE, s.state)
        assertFalse(s.hasValidArea)
        assertTrue(s.toLocalMetricPolygon(anchor).isEmpty())

        val startCheck = s.validateForStart()
        assertFalse(startCheck.valid)
        assertTrue(startCheck.reason.contains("incomplete", ignoreCase = true))
    }

    @Test
    fun scenario7_zeroAreaCollinearAndDuplicateVerticesRejectStartWithClearMessage() {
        // Collinear zero-area polygon
        val s1 = WorkAreaSession()
        s1.beginNewSelection()
        s1.addVertex(p(0f, 0f))
        s1.addVertex(p(5f, 0f))
        s1.addVertex(p(10f, 0f))
        assertEquals(WorkAreaState.INVALID, s1.state)
        assertTrue(s1.toLocalMetricPolygon(anchor).isEmpty())
        val res1 = s1.validateForStart()
        assertFalse(res1.valid)
        assertTrue(res1.reason.isNotBlank())

        // Fewer than 3 distinct vertices (duplicate taps)
        val s2 = WorkAreaSession()
        s2.beginNewSelection()
        s2.addVertex(p(0f, 0f))
        s2.addVertex(p(0f, 0f))
        s2.addVertex(p(10f, 0f))
        assertEquals(WorkAreaState.INVALID, s2.state)
        assertTrue(s2.toLocalMetricPolygon(anchor).isEmpty())
        val res2 = s2.validateForStart()
        assertFalse(res2.valid)
        assertTrue(res2.reason.contains("distinct", ignoreCase = true))
    }

    @Test
    fun scenario8_repeatedSelectAreaIsIdempotentWithNoAccumulatedGeometry() {
        val s = WorkAreaSession()
        repeat(5) { idx ->
            s.beginNewSelection()
            assertEquals(WorkAreaState.DRAWING_INCOMPLETE, s.state)
            assertTrue(s.vertices.isEmpty())
            assertEquals(0.0, s.areaSqMeters(), 0.0)
            s.addRect(idx * 50f, idx * 50f, 4f, 4f)
            assertEquals(4, s.vertices.size)
            assertEquals(WorkAreaState.VALID, s.state)
        }
        s.beginNewSelection()
        s.beginNewSelection()
        assertTrue(s.vertices.isEmpty())
        assertTrue(s.activeVertices.isEmpty())
        assertTrue(s.toLocalMetricPolygon(anchor).isEmpty())
        assertEquals(WorkAreaState.DRAWING_INCOMPLETE, s.state)
    }

    @Test
    fun scenario9_legacyPersistedFileDeletedWithoutTouchingUnrelatedFilesAndReopenStartsClean() {
        val tempDir = File(System.getProperty("java.io.tmpdir"), "agroadas_cleanup_${System.nanoTime()}")
        tempDir.mkdirs()
        try {
            val legacyFile = File(tempDir, "work_area.json")
            val unrelatedFile = File(tempDir, "other_user_data.txt")
            legacyFile.writeText("""{"version":2,"vertices":[]}""")
            unrelatedFile.writeText("keep-me")

            LegacyWorkAreaCleanup.deleteObsoleteWorkAreaFile(legacyFile)
            assertFalse("Legacy work_area.json must be deleted", legacyFile.exists())
            assertTrue("Unrelated user files must be preserved", unrelatedFile.exists())
            assertEquals("keep-me", unrelatedFile.readText())

            // Fresh session starts cleanly with no resurrected geometry
            val fresh = WorkAreaSession()
            assertEquals(WorkAreaState.NONE, fresh.state)
            assertTrue(fresh.vertices.isEmpty())
            assertFalse(fresh.validateForStart().valid)
        } finally {
            tempDir.deleteRecursively()
        }
    }

    @Test
    fun scenario10_satelliteOnlyAndObsoleteControlsRemovedFromLayout() {
        assertEquals(listOf(MapLayerStyle.SATELLITE), MapLayerStyle.values().toList())
        assertFalse(MapRenderMode.values().any { it.name.contains("GRID") || it.name.contains("FALLBACK") })

        val mapState = MapControllerState(apiKeyConfigured = true, playServicesAvailable = true)
        assertEquals(MapLayerStyle.SATELLITE, mapState.layerStyle)
        mapState.onGoogleMapReady()
        mapState.onGoogleMapTilesLoaded()
        assertEquals(MapLayerStyle.SATELLITE, mapState.layerStyle)

        val layoutFile = File("src/main/res/layout/activity_main.xml")
        assertTrue("Expected activity_main.xml at ${layoutFile.absolutePath}", layoutFile.isFile)
        val xml = layoutFile.readText()
        assertFalse("Confirm button must be removed", xml.contains("btnConfirmArea"))
        assertFalse("Clear button must be removed", xml.contains("btnClearArea"))
        assertFalse("Map layer toggle must be removed", xml.contains("btnToggleMapLayer"))
        assertFalse("Undo button must be removed", xml.contains("btnUndoAreaPoint"))
        assertFalse("MapDrawingOverlayView must be removed", xml.contains("MapDrawingOverlayView"))
        assertFalse("Local Grid toggle must be removed", xml.contains("btnToggleMapFallback"))
        assertTrue("Select Area button must be present", xml.contains("btnSelectArea"))
        assertTrue("Recenter GPS button must be present", xml.contains("btnRecenterMap"))
    }

    @Test
    fun finishSelectionAndClosingTapExitDrawingModeReliably() {
        val s = WorkAreaSession()
        // Exiting selection while incomplete clears partial vertices and returns to NONE
        s.beginNewSelection()
        s.addVertex(p(0f, 0f))
        s.addVertex(p(10f, 0f))
        assertFalse(s.isClosingTap(0f, 0f, 0f, 0f, 80f))
        assertFalse(s.finishSelection())
        assertFalse(s.drawingModeEnabled)
        assertEquals(WorkAreaState.NONE, s.state)
        assertTrue(s.vertices.isEmpty())

        // Drawing 3+ valid vertices allows closing tap near vertex 0 to auto-exit selection mode
        s.beginNewSelection()
        s.addRect(0f, 0f, 10f, 10f)
        assertEquals(WorkAreaState.VALID, s.state)
        assertTrue(s.drawingModeEnabled)
        assertFalse(s.isClosingTap(200f, 200f, 10f, 10f, 80f))
        assertTrue(s.isClosingTap(20f, 25f, 10f, 10f, 80f))
        assertTrue(s.finishSelection())
        assertFalse(s.drawingModeEnabled)
        assertEquals(WorkAreaState.VALID, s.state)
        assertEquals(4, s.activeVertices.size)

        // Further taps while selection mode is inactive are ignored (map panning works normally)
        assertFalse(s.addVertex(p(50f, 50f)))
        assertEquals(4, s.activeVertices.size)

        // Activating Select Area again replaces previous polygon cleanly
        s.beginNewSelection()
        assertTrue(s.drawingModeEnabled)
        assertTrue(s.vertices.isEmpty())
        assertEquals(WorkAreaState.DRAWING_INCOMPLETE, s.state)
    }
}
