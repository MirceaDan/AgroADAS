package com.agroadas.controller

import kotlin.math.PI
import kotlin.math.abs
import kotlin.math.cos
import kotlin.math.hypot
import kotlin.math.sin

private const val EARTH_RADIUS_M = 6378137.0
private const val DEG_TO_RAD = PI / 180.0
private const val RAD_TO_DEG = 180.0 / PI

/** Pure geographic coordinate (WGS84 latitude / longitude in degrees). */
data class GeoPoint(val lat: Double, val lng: Double)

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

    fun canConfirm(): Boolean = _vertices.size >= 3 && areaSqMeters() >= 0.5

    fun confirm(): Boolean {
        if (!canConfirm()) return false
        confirmed = true
        drawingModeEnabled = false
        return true
    }

    fun areaSqMeters(): Double = GeoAreaCalculator.computeAreaSqMeters(_vertices)

    fun toLocalMetricPolygon(anchor: GeoAnchor): List<Point2D> =
        _vertices.map { anchor.geoToLocal(it) }

    fun localRouteToGeo(route: List<Point2D>, anchor: GeoAnchor): List<GeoPoint> =
        route.map { anchor.localToGeo(it) }

    fun localPoseToGeo(x: Float, y: Float, anchor: GeoAnchor): GeoPoint =
        anchor.localToGeo(Point2D(x, y))
}
