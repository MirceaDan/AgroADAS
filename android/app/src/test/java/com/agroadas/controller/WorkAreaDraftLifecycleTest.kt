package com.agroadas.controller

import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test
import java.io.File

/**
 * Model, persistence-migration, and layout tests for the simplified single-work-area
 * Satellite-only map UI. Live Google Maps overlay rendering still requires on-device verification.
 */
class WorkAreaDraftLifecycleTest {
    private val anchor = GeoAnchor(46.7712, 23.6236)
    private fun p(x: Float, y: Float) = anchor.localToGeo(Point2D(x, y))

    private fun WorkAreaSession.rect(x0: Float, y0: Float, w: Float, h: Float) {
        addGeoPoint(p(x0, y0)); addGeoPoint(p(x0 + w, y0))
        addGeoPoint(p(x0 + w, y0 + h)); addGeoPoint(p(x0, y0 + h))
    }

    private fun drawing() = WorkAreaSession().also { it.setDrawingMode(true) }

    @Test
    fun onlySatelliteViewAndNoUndoOrLocalGridInLayout() {
        assertEquals(listOf(MapLayerStyle.SATELLITE), MapLayerStyle.values().toList())
        assertFalse(MapRenderMode.values().any { it.name.contains("GRID") || it.name.contains("FALLBACK") })

        val layoutFile = File("src/main/res/layout/activity_main.xml")
        assertTrue("Expected activity_main.xml at ${layoutFile.absolutePath}", layoutFile.isFile)
        val xml = layoutFile.readText()
        assertFalse("Undo button must be removed", xml.contains("btnUndoAreaPoint"))
        assertFalse("Standard/Satellite toggle must be removed", xml.contains("btnToggleMapType"))
        assertFalse("Local Grid toggle must be removed", xml.contains("btnToggleMapFallback"))
        assertFalse("Local Grid view must be removed", xml.contains("robotMapView"))
        assertTrue("Clear button must remain", xml.contains("btnClearArea"))
        assertTrue("Recenter GPS button must remain", xml.contains("btnRecenterMap"))
    }

    @Test
    fun clearRemovesAllDraftAndConfirmedWorkAreaGeometry() {
        val s = drawing()
        s.addGeoPoint(p(0f, 0f)); s.addGeoPoint(p(5f, 0f))
        s.clear()
        assertTrue(s.vertices.isEmpty())
        assertFalse(s.hasDraft)
        assertEquals(0.0, s.areaSqMeters(), 0.0)
        assertFalse(s.validate().valid)

        s.rect(0f, 0f, 10f, 10f)
        assertTrue(s.confirm())
        assertTrue(s.confirmed)
        assertEquals(4, s.confirmedVertices.size)

        // Single active work area: Clear removes everything (draft + confirmed)
        s.clear()
        assertTrue(s.vertices.isEmpty())
        assertTrue(s.draftVertices.isEmpty())
        assertTrue(s.confirmedVertices.isEmpty())
        assertFalse(s.confirmed)
        assertFalse(s.canConfirm())
        assertFalse(s.confirm())
        assertEquals(0.0, s.areaSqMeters(), 0.0)
        assertTrue(s.toLocalMetricPolygon(anchor).isEmpty())
    }

    @Test
    fun redrawAfterClearContainsOnlyNewPolygonVertices() {
        val s = drawing()
        s.rect(0f, 0f, 10f, 10f)
        assertTrue(s.confirm())
        s.clear()

        s.setDrawingMode(true)
        s.rect(500f, 500f, 4f, 3f)
        assertEquals(4, s.vertices.size)
        assertEquals(12.0, s.areaSqMeters(), 0.2)
        assertTrue(s.validate().valid)
        assertTrue(s.confirm())
        assertEquals(4, s.confirmedVertices.size)
        s.confirmedVertices.forEach { v ->
            val l = anchor.geoToLocal(v)
            assertTrue("Expected only polygon B vertices, got $l", l.x > 400f && l.y > 400f)
        }
        val persisted = WorkAreaPersistence.fromJson(
            WorkAreaPersistence.toJson(PersistedWorkArea(s.confirmedVertices, anchor, s.areaSqMeters(), 1L))
        )
        assertNotNull(persisted)
        assertEquals(4, persisted!!.vertices.size)
        assertEquals(12.0, persisted.areaSqMeters, 0.2)
    }

    @Test
    fun obsoleteV1PersistedWorkAreaIsMigratedAwayWithoutDeletingOtherFiles() {
        val tempDir = File(System.getProperty("java.io.tmpdir"), "agroadas_mig_${System.nanoTime()}")
        tempDir.mkdirs()
        try {
            val workAreaFile = File(tempDir, "work_area.json")
            val unrelatedFile = File(tempDir, "other_user_data.txt")
            unrelatedFile.writeText("keep-me")

            // Legacy v1 work_area.json from earlier build
            val v1Json = """
                {
                  "version": 1,
                  "saved_at_ms": 1700000000000,
                  "area_sq_m": 100.0,
                  "anchor": {"lat": 46.7712, "lng": 23.6236},
                  "vertices": [
                    {"lat": 46.7712, "lng": 23.6236},
                    {"lat": 46.7712, "lng": 23.6238},
                    {"lat": 46.7714, "lng": 23.6238},
                    {"lat": 46.7714, "lng": 23.6236}
                  ]
                }
            """.trimIndent()
            workAreaFile.writeText(v1Json)

            // Migration rejects v1, deletes only obsolete work_area.json, preserves unrelated files
            assertNull(WorkAreaPersistence.migrateAndLoadFromFile(workAreaFile))
            assertFalse("Obsolete v1 work_area.json must be removed", workAreaFile.exists())
            assertTrue("Unrelated user file must not be touched", unrelatedFile.exists())
            assertEquals("keep-me", unrelatedFile.readText())

            // Reopening after saving v2 loads the new single confirmed work area
            val s = drawing()
            s.rect(10f, 10f, 8f, 6f)
            assertTrue(s.confirm())
            WorkAreaPersistence.saveToFile(
                workAreaFile,
                PersistedWorkArea(s.confirmedVertices, anchor, s.areaSqMeters(), 2L)
            )
            val loaded = WorkAreaPersistence.migrateAndLoadFromFile(workAreaFile)
            assertNotNull(loaded)
            assertEquals(4, loaded!!.vertices.size)
            assertEquals(48.0, loaded.areaSqMeters, 0.5)
        } finally {
            tempDir.deleteRecursively()
        }
    }

    @Test
    fun newDrawingSessionDoesNotAppendToAbandonedDraft() {
        val s = drawing()
        s.rect(0f, 0f, 10f, 10f); assertTrue(s.confirm())
        s.setDrawingMode(true)
        s.addGeoPoint(p(50f, 50f)); s.addGeoPoint(p(60f, 50f))
        s.setDrawingMode(false)
        s.setDrawingMode(true) // abandoned draft must not carry over
        assertTrue(s.draftVertices.isEmpty())
        s.rect(200f, 200f, 5f, 5f)
        assertEquals(4, s.draftVertices.size)
        assertEquals(25.0, s.areaSqMeters(), 0.3)
        assertTrue(s.confirm())
        assertEquals(4, s.confirmedVertices.size)
    }

    @Test
    fun plannerConsumesOnlySingleConfirmedWorkAreaAndNeverEmptyOrDraft() {
        val s = drawing()
        assertTrue(s.toLocalMetricPolygon(anchor).isEmpty())
        s.rect(0f, 0f, 10f, 10f)
        assertTrue(s.toLocalMetricPolygon(anchor).isEmpty()) // unconfirmed draft never consumed

        assertTrue(s.confirm())
        assertEquals(4, s.toLocalMetricPolygon(anchor).size)

        // Starting a new unconfirmed draft does not change planner's confirmed polygon
        s.setDrawingMode(true)
        s.rect(300f, 300f, 5f, 5f)
        val metricBeforeConfirm = s.toLocalMetricPolygon(anchor)
        assertTrue(metricBeforeConfirm.all { it.x <= 10.5f && it.y <= 10.5f })

        // Confirming replaces the single confirmed work area
        assertTrue(s.confirm())
        val metricAfterConfirm = s.toLocalMetricPolygon(anchor)
        assertTrue(metricAfterConfirm.all { it.x >= 299f && it.y >= 299f })

        // Clearing leaves planner with empty geometry
        s.clear()
        assertTrue(s.toLocalMetricPolygon(anchor).isEmpty())
    }

    @Test
    fun reconnectOrReopenAfterClearDoesNotRestoreObsoleteGeometry() {
        val tempDir = File(System.getProperty("java.io.tmpdir"), "agroadas_reopen_${System.nanoTime()}")
        tempDir.mkdirs()
        try {
            val file = File(tempDir, "work_area.json")
            val s1 = drawing()
            s1.rect(0f, 0f, 10f, 10f)
            assertTrue(s1.confirm())
            WorkAreaPersistence.saveToFile(file, PersistedWorkArea(s1.confirmedVertices, anchor, s1.areaSqMeters(), 1L))

            // Simulate Clear button: clear session + delete file
            s1.clear()
            file.delete()

            // Simulate app reopen + TCP reconnect telemetry update
            val s2 = WorkAreaSession()
            val reloaded = WorkAreaPersistence.migrateAndLoadFromFile(file)
            assertNull(reloaded)
            assertTrue(s2.vertices.isEmpty())
            assertTrue(s2.toLocalMetricPolygon(anchor).isEmpty())
            // Preflight blocks autonomous start with empty work area
            val report = PreflightGate.evaluate(
                telemetry = SimulatedRobotBackend().currentTelemetry(),
                workAreaMetric = s2.toLocalMetricPolygon(anchor),
                task = "MOWING"
            )
            assertFalse(report.authorizedToStart)
            assertFalse(report.workAreaValid)
        } finally {
            tempDir.deleteRecursively()
        }
    }
}
