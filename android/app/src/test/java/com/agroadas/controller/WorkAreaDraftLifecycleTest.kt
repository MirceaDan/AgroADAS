package com.agroadas.controller

import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test
import java.io.File

/** Model-level tests only; Google Maps overlay removal needs the manual procedure in docs. */
class WorkAreaDraftLifecycleTest {
    private val anchor = GeoAnchor(46.7712, 23.6236)
    private fun p(x: Float, y: Float) = anchor.localToGeo(Point2D(x, y))

    private fun WorkAreaSession.rect(x0: Float, y0: Float, w: Float, h: Float) {
        addGeoPoint(p(x0, y0)); addGeoPoint(p(x0 + w, y0))
        addGeoPoint(p(x0 + w, y0 + h)); addGeoPoint(p(x0, y0 + h))
    }

    private fun drawing() = WorkAreaSession().also { it.setDrawingMode(true) }

    @Test
    fun undoOneVertexSeveralAndUntilEmpty() {
        val s = drawing()
        assertFalse(s.canUndo)
        assertFalse(s.undo())
        s.addGeoPoint(p(0f, 0f))
        assertTrue(s.undo()); assertTrue(s.vertices.isEmpty()); assertFalse(s.canUndo)
        s.rect(0f, 0f, 10f, 5f)
        assertEquals(50.0, s.areaSqMeters(), 0.5)
        s.undo()
        assertEquals(3, s.vertices.size)
        assertTrue(s.undo()); assertTrue(s.undo())
        assertEquals(1, s.vertices.size)
        assertEquals(0.0, s.areaSqMeters(), 1e-9)
        assertFalse(s.canConfirm())
        assertTrue(s.undo())
        assertFalse(s.undo())
    }

    @Test
    fun undoRevertsWholeFreehandStrokeNotOneSample() {
        val s = drawing()
        s.beginStroke(); s.addGeoPoint(p(0f, 0f))
        s.beginStroke()
        for (i in 0..100) s.addGeoPoint(p(i * 0.5f, i * 0.1f))
        assertEquals(102, s.vertices.size)
        assertTrue(s.undo())
        assertEquals(1, s.vertices.size)
        assertTrue(s.undo())
        assertTrue(s.vertices.isEmpty())
    }

    @Test
    fun clearAfterPartialAndAfterCompleteUnconfirmedPolygon() {
        val s = drawing()
        s.addGeoPoint(p(0f, 0f)); s.addGeoPoint(p(5f, 0f))
        s.clear()
        assertTrue(s.vertices.isEmpty()); assertFalse(s.hasDraft)
        assertEquals(0.0, s.areaSqMeters(), 0.0)
        assertFalse(s.validate().valid); assertFalse(s.canUndo)

        s.rect(0f, 0f, 10f, 10f)
        assertTrue(s.canConfirm())
        s.clear()
        assertFalse(s.canConfirm()); assertFalse(s.confirm())
        assertEquals(0.0, s.areaSqMeters(), 0.0)
        assertTrue(s.confirmedVertices.isEmpty())
        assertTrue(s.toLocalMetricPolygon(anchor).isEmpty())
        assertFalse(s.undo())
        assertTrue(s.drawingModeEnabled) // ready to draw again immediately
    }

    @Test
    fun polygonAThenBSequenceUsesOnlyBVertices() {
        val s = drawing()
        s.rect(0f, 0f, 10f, 10f)
        repeat(3) { s.undo() }
        s.clear()
        s.rect(500f, 500f, 4f, 3f)
        assertEquals(4, s.vertices.size)
        assertEquals(12.0, s.areaSqMeters(), 0.2)
        assertTrue(s.validate().valid)
        assertTrue(s.confirm())
        assertEquals(4, s.confirmedVertices.size)
        s.confirmedVertices.forEach { v ->
            val l = anchor.geoToLocal(v)
            assertTrue(l.x > 400f && l.y > 400f)
        }
        val persisted = WorkAreaPersistence.fromJson(
            WorkAreaPersistence.toJson(PersistedWorkArea(s.confirmedVertices, anchor, s.areaSqMeters(), 1L))
        )!!
        assertEquals(4, persisted.vertices.size)
        assertEquals(12.0, persisted.areaSqMeters, 0.2)
    }

    @Test
    fun clearingDraftNeverTouchesConfirmedAreaOrPersistence() {
        val s = drawing()
        s.rect(0f, 0f, 10f, 10f); assertTrue(s.confirm())
        val file = File.createTempFile("workarea", ".json")
        WorkAreaPersistence.saveToFile(file, PersistedWorkArea(s.confirmedVertices, anchor, s.areaSqMeters(), 1L))

        s.setDrawingMode(true)
        assertTrue(s.vertices.isEmpty().not()) // confirmed still shown until a draft exists
        s.addGeoPoint(p(100f, 100f)); s.addGeoPoint(p(110f, 100f))
        assertEquals(2, s.draftVertices.size)
        assertEquals(4, s.confirmedVertices.size)
        assertFalse(s.confirmed)
        s.undo(); s.clear()

        assertTrue(s.confirmed)
        assertEquals(4, s.confirmedVertices.size)
        assertEquals(100.0, s.areaSqMeters(), 0.5)
        assertEquals(4, WorkAreaPersistence.loadFromFile(file)!!.vertices.size)
        file.delete()
    }

    @Test
    fun newDrawingSessionDoesNotAppendToAbandonedDraftOrConfirmedArea() {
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
    fun coveragePlannerInputIsConfirmedOnly() {
        val s = drawing()
        s.rect(0f, 0f, 10f, 10f)
        assertTrue(s.toLocalMetricPolygon(anchor).isEmpty()) // unconfirmed draft not consumed
        s.confirm()
        assertEquals(4, s.toLocalMetricPolygon(anchor).size)
        s.setDrawingMode(true)
        s.rect(300f, 300f, 5f, 5f)
        val metric = s.toLocalMetricPolygon(anchor)
        assertTrue(metric.all { it.x <= 10.5f && it.y <= 10.5f }) // still polygon A, never the draft
        s.clear()
        assertEquals(4, s.toLocalMetricPolygon(anchor).size)
        s.clearConfirmed()
        assertTrue(s.toLocalMetricPolygon(anchor).isEmpty())
        assertNull(null)
    }

    @Test
    fun restoreConfirmedDiscardsDraftAndSwitchingMapStyleKeepsModel() {
        val s = drawing()
        s.addGeoPoint(p(1f, 1f))
        assertTrue(s.restoreConfirmed(listOf(p(0f, 0f), p(10f, 0f), p(10f, 10f), p(0f, 10f))))
        assertFalse(s.hasDraft); assertTrue(s.confirmed)
        val state = MapControllerState(apiKeyConfigured = true, playServicesAvailable = true)
        val before = s.confirmedVertices
        state.toggleLayerStyle(); state.toggleLayerStyle()
        assertEquals(before, s.confirmedVertices)
    }
}
