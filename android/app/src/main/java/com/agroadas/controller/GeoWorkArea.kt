package com.agroadas.controller

import org.json.JSONArray
import org.json.JSONObject
import java.io.File
import java.util.Locale
import kotlin.math.PI
import kotlin.math.abs
import kotlin.math.cos
import kotlin.math.hypot
import kotlin.math.max
import kotlin.math.min
import kotlin.math.sin

private const val EARTH_RADIUS_M = 6378137.0
private const val DEG_TO_RAD = PI / 180.0
private const val RAD_TO_DEG = 180.0 / PI

/** Pure geographic coordinate (WGS84 latitude / longitude in degrees). */
data class GeoPoint(val lat: Double, val lng: Double)

data class PolygonValidationResult(val valid: Boolean, val reason: String = "")

/**
 * Local East-North-Up (ENU) metric tangent plane anchored at a geographic origin.
 * Allows converting geographic polygons selected on Google Maps into local metric
 * coordinates (meters) for the C++ CoveragePlanner / SimulatedRobotBackend, and
 * projecting planned routes and robot pose back onto Google Maps.
 */
data class GeoAnchor(val originLat: Double, val originLng: Double) {
    private val cosOriginLat: Double = cos(originLat * DEG_TO_RAD).coerceAtLeast(1e-6)

    fun geoToLocal(point: GeoPoint): Point2D {
        val northM = (point.lat - originLat) * DEG_TO_RAD * EARTH_RADIUS_M
        val eastM = (point.lng - originLng) * DEG_TO_RAD * EARTH_RADIUS_M * cosOriginLat
        return Point2D(eastM.toFloat(), northM.toFloat())
    }

    fun localToGeo(local: Point2D): GeoPoint {
        val dLat = (local.y.toDouble() / EARTH_RADIUS_M) * RAD_TO_DEG
        val dLng = (local.x.toDouble() / (EARTH_RADIUS_M * cosOriginLat)) * RAD_TO_DEG
        return GeoPoint(originLat + dLat, originLng + dLng)
    }

    companion object {
        // Default fallback anchor (Cluj-Napoca region) when GPS is not yet available
        val DEFAULT = GeoAnchor(46.7712, 23.6236)
    }
}

/** Projects touch screen coordinates (pixels) to geographic coordinates. */
fun interface ScreenToGeoProjector {
    fun fromScreen(screenX: Float, screenY: Float): GeoPoint?
}

/** Computes approximate geodesic surface area of a geographic polygon in square meters. */
object GeoAreaCalculator {
    fun computeAreaSqMeters(vertices: List<GeoPoint>): Double {
        if (vertices.size < 3) return 0.0
        val meanLat = vertices.map { it.lat }.average()
        val meanLng = vertices.map { it.lng }.average()
        val anchor = GeoAnchor(meanLat, meanLng)
        val local = vertices.map { anchor.geoToLocal(it) }

        var sum = 0.0
        for (i in local.indices) {
            val a = local[i]
            val b = local[(i + 1) % local.size]
            sum += (a.x.toDouble() * b.y.toDouble()) - (b.x.toDouble() * a.y.toDouble())
        }
        return abs(sum) * 0.5
    }

    fun distanceMeters(a: GeoPoint, b: GeoPoint): Double {
        val anchor = GeoAnchor(a.lat, a.lng)
        val p = anchor.geoToLocal(b)
        return hypot(p.x.toDouble(), p.y.toDouble())
    }

    fun formatArea(areaSqMeters: Double): String =
        if (areaSqMeters >= 10_000.0) {
            String.format(Locale.US, "%.2f ha (%.0f m²)", areaSqMeters / 10_000.0, areaSqMeters)
        } else {
            String.format(Locale.US, "%.1f m²", areaSqMeters)
        }

    fun validatePolygon(vertices: List<GeoPoint>, minAreaSqMeters: Double = 0.5): PolygonValidationResult {
        if (vertices.size < 3) {
            return PolygonValidationResult(false, "Select at least 3 boundary points.")
        }
        for (v in vertices) {
            if (!v.lat.isFinite() || !v.lng.isFinite() || v.lat !in -90.0..90.0 || v.lng !in -180.0..180.0) {
                return PolygonValidationResult(false, "Polygon contains invalid geographic coordinates.")
            }
        }
        // Check for self-intersecting non-adjacent edges first (signed shoelace area of a bowtie can cancel to 0)
        val anchor = GeoAnchor(vertices.map { it.lat }.average(), vertices.map { it.lng }.average())
        val pts = vertices.map { anchor.geoToLocal(it) }
        val n = pts.size
        for (i in 0 until n) {
            val a1 = pts[i]
            val a2 = pts[(i + 1) % n]
            for (j in i + 2 until n) {
                if (i == 0 && j == n - 1) continue // adjacent closing edge
                val b1 = pts[j]
                val b2 = pts[(j + 1) % n]
                if (segmentsIntersect(a1, a2, b1, b2)) {
                    return PolygonValidationResult(false, "Polygon edges intersect; please clear or undo and redraw.")
                }
            }
        }

        val area = computeAreaSqMeters(vertices)
        if (area < minAreaSqMeters) {
            return PolygonValidationResult(
                false,
                String.format(Locale.US, "Selected area is too small or degenerate (%.2f m² < %.1f m²).", area, minAreaSqMeters)
            )
        }
        return PolygonValidationResult(true, "")
    }

    private fun segmentsIntersect(p1: Point2D, p2: Point2D, q1: Point2D, q2: Point2D): Boolean {
        fun orient(a: Point2D, b: Point2D, c: Point2D): Double =
            (b.x - a.x).toDouble() * (c.y - a.y).toDouble() - (b.y - a.y).toDouble() * (c.x - a.x).toDouble()

        fun onSeg(a: Point2D, b: Point2D, p: Point2D): Boolean =
            p.x <= max(a.x, b.x) + 1e-4f && p.x >= min(a.x, b.x) - 1e-4f &&
                p.y <= max(a.y, b.y) + 1e-4f && p.y >= min(a.y, b.y) - 1e-4f

        val o1 = orient(p1, p2, q1)
        val o2 = orient(p1, p2, q2)
        val o3 = orient(q1, q2, p1)
        val o4 = orient(q1, q2, p2)

        if ((o1 > 0 && o2 < 0 || o1 < 0 && o2 > 0) && (o3 > 0 && o4 < 0 || o3 < 0 && o4 > 0)) return true
        if (abs(o1) < 1e-6 && onSeg(p1, p2, q1)) return true
        if (abs(o2) < 1e-6 && onSeg(p1, p2, q2)) return true
        if (abs(o3) < 1e-6 && onSeg(q1, q2, p1)) return true
        if (abs(o4) < 1e-6 && onSeg(q1, q2, p2)) return true
        return false
    }
}

data class PersistedWorkArea(
    val vertices: List<GeoPoint>,
    val anchor: GeoAnchor,
    val areaSqMeters: Double,
    val savedAtMs: Long
)

/** Persists confirmed geographic work areas as WGS84 JSON (never screen pixels). */
object WorkAreaPersistence {
    fun toJson(area: PersistedWorkArea): String {
        val vertsArr = JSONArray()
        for (v in area.vertices) {
            vertsArr.put(JSONObject().put("lat", v.lat).put("lng", v.lng))
        }
        return JSONObject()
            .put("version", 1)
            .put("saved_at_ms", area.savedAtMs)
            .put("area_sq_m", area.areaSqMeters)
            .put("anchor", JSONObject().put("lat", area.anchor.originLat).put("lng", area.anchor.originLng))
            .put("vertices", vertsArr)
            .toString(2)
    }

    fun fromJson(json: String): PersistedWorkArea? {
        return try {
            val obj = JSONObject(json)
            val anchorObj = obj.getJSONObject("anchor")
            val anchor = GeoAnchor(anchorObj.getDouble("lat"), anchorObj.getDouble("lng"))
            val vertsArr = obj.getJSONArray("vertices")
            val verts = mutableListOf<GeoPoint>()
            for (i in 0 until vertsArr.length()) {
                val p = vertsArr.getJSONObject(i)
                verts.add(GeoPoint(p.getDouble("lat"), p.getDouble("lng")))
            }
            if (!GeoAreaCalculator.validatePolygon(verts).valid) return null
            PersistedWorkArea(
                vertices = verts,
                anchor = anchor,
                areaSqMeters = GeoAreaCalculator.computeAreaSqMeters(verts),
                savedAtMs = obj.optLong("saved_at_ms", 0L)
            )
        } catch (_: Exception) {
            null
        }
    }

    fun saveToFile(file: File, area: PersistedWorkArea) {
        file.parentFile?.mkdirs()
        file.writeText(toJson(area))
    }

    fun loadFromFile(file: File): PersistedWorkArea? {
        if (!file.isFile) return null
        return fromJson(file.readText())
    }
}

/**
 * Manages the geographic work-area polygon lifecycle independently of MapView/screen state.
 * Because vertices are stored strictly as WGS84 [GeoPoint]s, zooming or panning the map
 * never distorts or resets the selected work area.
 */
class WorkAreaSession(
    private val minSampleSpacingM: Double = 0.45
) {
    var drawingModeEnabled: Boolean = false
        private set

    var confirmed: Boolean = false
        private set

    private val _vertices = mutableListOf<GeoPoint>()
    val vertices: List<GeoPoint>
        get() = _vertices.toList()

    fun setDrawingMode(enabled: Boolean) {
        drawingModeEnabled = enabled
        if (enabled) {
            confirmed = false
        }
    }

    fun addPointFromScreen(
        screenX: Float,
        screenY: Float,
        projector: ScreenToGeoProjector,
        enforceMinSpacing: Boolean = false
    ): Boolean {
        if (!drawingModeEnabled) return false
        val geo = projector.fromScreen(screenX, screenY) ?: return false
        return addGeoPoint(geo, enforceMinSpacing)
    }

    fun addGeoPoint(geo: GeoPoint, enforceMinSpacing: Boolean = false): Boolean {
        if (!drawingModeEnabled) return false
        if (enforceMinSpacing && _vertices.isNotEmpty()) {
            val dist = GeoAreaCalculator.distanceMeters(_vertices.last(), geo)
            if (dist < minSampleSpacingM) return false
        }
        confirmed = false
        _vertices.add(geo)
        return true
    }

    fun replaceVertex(index: Int, newPoint: GeoPoint): Boolean {
        if (index !in _vertices.indices) return false
        confirmed = false
        _vertices[index] = newPoint
        return true
    }

    fun undoLastPoint(): Boolean {
        if (_vertices.isEmpty()) return false
        confirmed = false
        _vertices.removeAt(_vertices.lastIndex)
        return true
    }

    fun clear() {
        _vertices.clear()
        confirmed = false
    }

    fun validate(): PolygonValidationResult = GeoAreaCalculator.validatePolygon(_vertices)

    fun canConfirm(): Boolean = validate().valid

    fun confirm(): Boolean {
        if (!canConfirm()) return false
        confirmed = true
        drawingModeEnabled = false
        return true
    }

    fun restoreConfirmed(persistedVertices: List<GeoPoint>): Boolean {
        if (!GeoAreaCalculator.validatePolygon(persistedVertices).valid) return false
        _vertices.clear()
        _vertices.addAll(persistedVertices)
        drawingModeEnabled = false
        confirmed = true
        return true
    }

    fun areaSqMeters(): Double = GeoAreaCalculator.computeAreaSqMeters(_vertices)

    fun formattedArea(): String = GeoAreaCalculator.formatArea(areaSqMeters())

    fun toLocalMetricPolygon(anchor: GeoAnchor): List<Point2D> =
        _vertices.map { anchor.geoToLocal(it) }

    fun localRouteToGeo(route: List<Point2D>, anchor: GeoAnchor): List<GeoPoint> =
        route.map { anchor.localToGeo(it) }

    fun localPoseToGeo(x: Float, y: Float, anchor: GeoAnchor): GeoPoint =
        anchor.localToGeo(Point2D(x, y))
}
