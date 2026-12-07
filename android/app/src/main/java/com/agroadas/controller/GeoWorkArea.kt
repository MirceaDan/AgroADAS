package com.agroadas.controller

import java.io.File
import java.util.Locale
import kotlin.math.PI
import kotlin.math.abs
import kotlin.math.cos
import kotlin.math.hypot
import kotlin.math.max
import kotlin.math.min

private const val EARTH_RADIUS_M = 6378137.0
private const val DEG_TO_RAD = PI / 180.0
private const val RAD_TO_DEG = 180.0 / PI

/** Pure geographic coordinate (WGS84 latitude / longitude in degrees). */
data class GeoPoint(val lat: Double, val lng: Double)

data class PolygonValidationResult(val valid: Boolean, val reason: String = "")

/** Explicit lifecycle state for the single authoritative work area. */
enum class WorkAreaState {
    /** No work area selected and not currently drawing. */
    NONE,
    /** User is drawing a new work area and has placed fewer than 3 vertices. */
    DRAWING_INCOMPLETE,
    /** 3 or more vertices exist, but the polygon fails geometry validation (e.g. self-intersecting or zero area). */
    INVALID,
    /** 3 or more vertices exist and pass validation; this is the sole active work area. */
    VALID
}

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

/** Computes approximate geodesic surface area of a geographic polygon in square meters. */
object GeoAreaCalculator {
    private const val DISTINCT_VERTEX_EPS_M = 0.05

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
        // Require at least 3 spatially distinct vertices
        val distinct = mutableListOf<GeoPoint>()
        for (v in vertices) {
            if (distinct.none { distanceMeters(it, v) < DISTINCT_VERTEX_EPS_M }) {
                distinct.add(v)
            }
        }
        if (distinct.size < 3) {
            return PolygonValidationResult(false, "Select at least 3 distinct boundary points.")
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
                    return PolygonValidationResult(false, "Polygon edges intersect; tap Select Area to redraw.")
                }
            }
        }

        val area = computeAreaSqMeters(vertices)
        if (!area.isFinite() || area < minAreaSqMeters) {
            return PolygonValidationResult(
                false,
                String.format(Locale.US, "Selected area is zero or too small (%.2f m² < %.1f m²).", area, minAreaSqMeters)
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

/**
 * Deletes any legacy persisted `work_area.json` left by older builds so a stale polygon
 * can never silently become the active work area, without touching unrelated files.
 */
object LegacyWorkAreaCleanup {
    fun deleteObsoleteWorkAreaFile(file: File) {
        try {
            if (file.isFile && file.name == "work_area.json") {
                file.delete()
            }
        } catch (_: Exception) {
        }
    }
}

/**
 * Single authoritative source of truth for the active geographic work area.
 *
 * Lifecycle (no Confirm, Save, or Clear buttons):
 *  - Starts in [WorkAreaState.NONE] with empty vertices.
 *  - [beginNewSelection] is idempotent: it unconditionally clears all previous vertices,
 *    area calculation, and validation state, and enters drawing mode ([WorkAreaState.DRAWING_INCOMPLETE]).
 *  - [addVertex] adds a WGS84 vertex while drawing mode is active and immediately recalculates
 *    validation and [state]. As soon as 3+ valid vertices exist, [state] becomes [WorkAreaState.VALID]
 *    and that polygon is the sole active work area.
 *  - [validateForStart] validates the single active polygon against geometry rules before Start;
 *    when valid, exits drawing mode so accidental taps no longer mutate the running work area.
 *  - [toLocalMetricPolygon] exposes ONLY a validated [WorkAreaState.VALID] polygon to the planner
 *    (returns empty list in [WorkAreaState.NONE], [WorkAreaState.DRAWING_INCOMPLETE], or [WorkAreaState.INVALID]).
 */
class WorkAreaSession {
    var drawingModeEnabled: Boolean = false
        private set

    private val _vertices = mutableListOf<GeoPoint>()

    /** All vertices currently being drawn or forming the active polygon (authoritative). */
    val vertices: List<GeoPoint> get() = _vertices.toList()

    /** Explicit validation result for the current vertex list. */
    var validation: PolygonValidationResult = PolygonValidationResult(false, "Tap Select Area to draw a work area.")
        private set

    /** Explicit lifecycle state derived solely from [drawingModeEnabled], [_vertices], and [validation]. */
    var state: WorkAreaState = WorkAreaState.NONE
        private set

    /** True only when the current polygon is complete and passes all geometry validation rules. */
    val hasValidArea: Boolean get() = state == WorkAreaState.VALID

    /**
     * Authoritative vertices of the sole active valid work area, or empty if no valid work area exists.
     */
    val activeVertices: List<GeoPoint>
        get() = if (state == WorkAreaState.VALID) _vertices.toList() else emptyList()

    /**
     * Idempotent reset + start of a fresh work-area selection.
     * Unconditionally removes all previous vertices, area, and validation state.
     */
    fun beginNewSelection() {
        _vertices.clear()
        drawingModeEnabled = true
        recomputeState()
    }

    /**
     * Adds a WGS84 vertex to the active selection when [drawingModeEnabled] is true.
     * Returns true if the vertex was recorded.
     */
    fun addVertex(geo: GeoPoint): Boolean {
        if (!drawingModeEnabled) return false
        if (!geo.lat.isFinite() || !geo.lng.isFinite() || geo.lat !in -90.0..90.0 || geo.lng !in -180.0..180.0) {
            return false
        }
        _vertices.add(geo)
        recomputeState()
        return true
    }

    /**
     * Exits selection mode cleanly:
     * - If the current polygon is [WorkAreaState.VALID], keeps it as the sole active work area.
     * - Otherwise (incomplete or invalid), clears the partial vertices and returns to [WorkAreaState.NONE].
     */
    fun finishSelection(): Boolean {
        if (!drawingModeEnabled) return hasValidArea
        drawingModeEnabled = false
        if (state != WorkAreaState.VALID) {
            _vertices.clear()
        }
        recomputeState()
        return hasValidArea
    }

    /**
     * Checks whether a tap in screen pixel coordinates is close enough to the first vertex
     * to close and auto-complete a valid polygon (requires >= 3 vertices and [WorkAreaState.VALID]).
     */
    fun isClosingTap(
        tapX: Float,
        tapY: Float,
        firstVertexX: Float,
        firstVertexY: Float,
        thresholdPx: Float
    ): Boolean {
        if (!drawingModeEnabled || state != WorkAreaState.VALID || _vertices.size < 3) return false
        return hypot((tapX - firstVertexX).toDouble(), (tapY - firstVertexY).toDouble()) <= thresholdPx
    }

    /**
     * Authoritative validation gate for Start.
     * Rejects empty, incomplete, self-intersecting, or degenerate polygons with a clear reason.
     * When valid, exits drawing mode so further map taps do not accidentally edit the active area.
     */
    fun validateForStart(): PolygonValidationResult {
        recomputeState()
        return when (state) {
            WorkAreaState.NONE ->
                PolygonValidationResult(false, "No work area selected. Tap Select Area and tap at least 3 points on the map.")
            WorkAreaState.DRAWING_INCOMPLETE ->
                PolygonValidationResult(false, "Work area is incomplete (${_vertices.size}/3 points). Tap at least 3 distinct points.")
            WorkAreaState.INVALID ->
                PolygonValidationResult(false, validation.reason)
            WorkAreaState.VALID -> {
                drawingModeEnabled = false
                PolygonValidationResult(true, "")
            }
        }
    }

    /** Area in square meters for the current polygon (0.0 when fewer than 3 vertices or invalid). */
    fun areaSqMeters(): Double =
        if (state == WorkAreaState.VALID) GeoAreaCalculator.computeAreaSqMeters(_vertices) else 0.0

    fun formattedArea(): String = GeoAreaCalculator.formatArea(areaSqMeters())

    /**
     * Coverage-planner input: returns metric vertices ONLY when [state] is [WorkAreaState.VALID].
     * Never exposes an empty, incomplete, or invalid/self-intersecting polygon.
     */
    fun toLocalMetricPolygon(anchor: GeoAnchor): List<Point2D> =
        if (state == WorkAreaState.VALID) _vertices.map { anchor.geoToLocal(it) } else emptyList()

    fun localRouteToGeo(route: List<Point2D>, anchor: GeoAnchor): List<GeoPoint> =
        route.map { anchor.localToGeo(it) }

    fun localPoseToGeo(x: Float, y: Float, anchor: GeoAnchor): GeoPoint =
        anchor.localToGeo(Point2D(x, y))

    private fun recomputeState() {
        when {
            _vertices.isEmpty() -> {
                validation = PolygonValidationResult(
                    false,
                    if (drawingModeEnabled) "Tap the Satellite map to place at least 3 boundary points."
                    else "No work area selected."
                )
                state = if (drawingModeEnabled) WorkAreaState.DRAWING_INCOMPLETE else WorkAreaState.NONE
            }
            _vertices.size < 3 -> {
                validation = PolygonValidationResult(
                    false,
                    "Select at least 3 boundary points (${_vertices.size}/3)."
                )
                state = WorkAreaState.DRAWING_INCOMPLETE
            }
            else -> {
                val check = GeoAreaCalculator.validatePolygon(_vertices)
                validation = check
                state = if (check.valid) WorkAreaState.VALID else WorkAreaState.INVALID
            }
        }
    }
}
