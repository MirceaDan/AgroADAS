package com.agroadas.controller

import kotlin.math.abs
import kotlin.math.ceil
import kotlin.math.cos
import kotlin.math.hypot
import kotlin.math.max
import kotlin.math.min
import kotlin.math.sin

data class CoveragePlannerConfig(
    val swathWidthM: Double = 0.55,
    val overlapRatio: Double = 0.10,
    val boundaryMarginM: Double = 0.25,
    val minSegmentLengthM: Double = 0.35,
    val minTurnRadiusM: Double = 0.0,
    val boundaryToleranceM: Double = 0.05,
    val passHeadingRad: Double = 0.0,
    val waypointSpacingM: Double = 0.75
) {
    companion object {
        fun forTask(task: String): CoveragePlannerConfig = when (task) {
            "PLOWING" -> CoveragePlannerConfig(swathWidthM = 0.50, overlapRatio = 0.08, boundaryMarginM = 0.25)
            "MOWING" -> CoveragePlannerConfig(swathWidthM = 0.65, overlapRatio = 0.15, boundaryMarginM = 0.20)
            "SNOW_REMOVAL" -> CoveragePlannerConfig(swathWidthM = 0.80, overlapRatio = 0.12, boundaryMarginM = 0.20)
            else -> CoveragePlannerConfig()
        }
    }
}

data class CoverageWaypoint(
    val point: Point2D,
    val toolActive: Boolean,
    val passIndex: Int
)

data class CoveragePlanResult(
    val valid: Boolean,
    val waypoints: List<CoverageWaypoint> = emptyList(),
    val entryPoint: Point2D? = null,
    val totalPasses: Int = 0,
    val areaSqMeters: Double = 0.0,
    val error: String = ""
) {
    fun toRoutePoints(): List<Point2D> = waypoints.map { it.point }
}

data class TransitPlanResult(
    val valid: Boolean,
    val executable: Boolean,
    val obstaclesVerified: Boolean,
    val waypoints: List<Point2D> = emptyList(),
    val estimatedLengthM: Double = 0.0,
    val reason: String = ""
)

/**
 * Polygon-constrained coverage planner & separate transit planner.
 * Supports convex, concave, elongated, and irregular polygons via even-odd scanline clipping.
 * Never treats the bounding rectangle as the authorized work area.
 */
object PolygonCoveragePlanner {

    fun validatePolygon(polygon: List<Point2D>, minAreaSqM: Double = 0.5): PolygonValidationResult {
        if (polygon.size < 3) {
            return PolygonValidationResult(false, "Work area polygon must have at least 3 vertices.")
        }
        for (p in polygon) {
            if (!p.x.isFinite() || !p.y.isFinite()) {
                return PolygonValidationResult(false, "Work area polygon contains non-finite coordinates.")
            }
        }
        val n = polygon.size
        for (i in 0 until n) {
            val a1 = polygon[i]
            val a2 = polygon[(i + 1) % n]
            if (hypot((a2.x - a1.x).toDouble(), (a2.y - a1.y).toDouble()) < 1e-5) {
                return PolygonValidationResult(false, "Work area polygon contains a zero-length edge.")
            }
            for (j in i + 2 until n) {
                if (i == 0 && j == n - 1) continue
                val b1 = polygon[j]
                val b2 = polygon[(j + 1) % n]
                if (segmentsIntersect(a1, a2, b1, b2)) {
                    return PolygonValidationResult(false, "Work area polygon is self-intersecting.")
                }
            }
        }
        val area = polygonArea(polygon)
        if (area < minAreaSqM) {
            return PolygonValidationResult(false, "Work area polygon is too small or degenerate.")
        }
        return PolygonValidationResult(true, "")
    }

    fun polygonArea(polygon: List<Point2D>): Double {
        if (polygon.size < 3) return 0.0
        var sum = 0.0
        for (i in polygon.indices) {
            val a = polygon[i]
            val b = polygon[(i + 1) % polygon.size]
            sum += a.x.toDouble() * b.y.toDouble() - b.x.toDouble() * a.y.toDouble()
        }
        return abs(sum) * 0.5
    }

    fun isPointInsidePolygon(p: Point2D, polygon: List<Point2D>, toleranceM: Double = 0.05): Boolean {
        val n = polygon.size
        if (n < 3) return false
        for (i in 0 until n) {
            if (pointToSegmentDistance(p, polygon[i], polygon[(i + 1) % n]) <= toleranceM) {
                return true
            }
        }
        var inside = false
        var j = n - 1
        for (i in 0 until n) {
            val vi = polygon[i]
            val vj = polygon[j]
            val intersects = ((vi.y > p.y) != (vj.y > p.y)) &&
                (p.x < (vj.x - vi.x) * (p.y - vi.y) / (vj.y - vi.y) + vi.x)
            if (intersects) inside = !inside
            j = i
        }
        return inside
    }

    fun distancePointToPolygon(p: Point2D, polygon: List<Point2D>): Double {
        if (isPointInsidePolygon(p, polygon, 0.0)) return 0.0
        var best = Double.POSITIVE_INFINITY
        for (i in polygon.indices) {
            best = min(best, pointToSegmentDistance(p, polygon[i], polygon[(i + 1) % polygon.size]))
        }
        return best
    }

    fun generatePlan(polygon: List<Point2D>, config: CoveragePlannerConfig = CoveragePlannerConfig()): CoveragePlanResult {
        val validation = validatePolygon(polygon)
        if (!validation.valid) {
            return CoveragePlanResult(valid = false, error = validation.reason)
        }
        if (config.swathWidthM <= 0.05 || config.overlapRatio < 0.0 || config.overlapRatio >= 0.9) {
            return CoveragePlanResult(valid = false, error = "Invalid swath width or overlap ratio.")
        }

        val area = polygonArea(polygon)
        val rot = polygon.map { rotatePoint(it, -config.passHeadingRad) }
        val minY = rot.minOf { it.y.toDouble() }
        val maxY = rot.maxOf { it.y.toDouble() }
        val polyWidth = maxY - minY

        val startY = minY + config.boundaryMarginM
        val endY = maxY - config.boundaryMarginM
        if (startY > endY) {
            return CoveragePlanResult(valid = false, areaSqMeters = area, error = "Boundary margin exceeds polygon width.")
        }
        if (config.minTurnRadiusM > 0.0 && (2.0 * config.minTurnRadiusM) > polyWidth + 1e-6) {
            return CoveragePlanResult(
                valid = false,
                areaSqMeters = area,
                error = "Infeasible turning constraint: polygon width narrower than minimum turning diameter."
            )
        }

        val step = config.swathWidthM * (1.0 - config.overlapRatio)
        val clipped = mutableListOf<Pair<Point2D, Point2D>>()
        val n = rot.size
        var y = startY
        while (y <= endY + 1e-6) {
            val xs = mutableListOf<Double>()
            for (i in 0 until n) {
                val a = rot[i]
                val b = rot[(i + 1) % n]
                val ay = a.y.toDouble()
                val by = b.y.toDouble()
                if ((ay <= y && by > y) || (by <= y && ay > y)) {
                    val t = (y - ay) / (by - ay)
                    xs.add(a.x.toDouble() + t * (b.x.toDouble() - a.x.toDouble()))
                }
            }
            xs.sort()
            var k = 0
            while (k + 1 < xs.size) {
                val x0 = xs[k] + config.boundaryMarginM
                val x1 = xs[k + 1] - config.boundaryMarginM
                if (x1 - x0 >= max(0.05, config.minSegmentLengthM)) {
                    val w0 = rotatePoint(Point2D(x0.toFloat(), y.toFloat()), config.passHeadingRad)
                    val w1 = rotatePoint(Point2D(x1.toFloat(), y.toFloat()), config.passHeadingRad)
                    val mid = Point2D((w0.x + w1.x) * 0.5f, (w0.y + w1.y) * 0.5f)
                    if (isPointInsidePolygon(w0, polygon, config.boundaryToleranceM) &&
                        isPointInsidePolygon(mid, polygon, config.boundaryToleranceM) &&
                        isPointInsidePolygon(w1, polygon, config.boundaryToleranceM)
                    ) {
                        clipped.add(w0 to w1)
                    }
                }
                k += 2
            }
            y += step
        }

        if (clipped.isEmpty()) {
            return CoveragePlanResult(valid = false, areaSqMeters = area, error = "No valid coverage passes fit inside polygon.")
        }

        // Nearest-endpoint segment ordering
        val used = BooleanArray(clipped.size)
        val ordered = ArrayList<Pair<Point2D, Point2D>>(clipped.size)
        used[0] = true
        ordered.add(clipped[0])
        var curEnd = clipped[0].second

        for (c in 1 until clipped.size) {
            var bestIdx = -1
            var flip = false
            var bestDist = Double.POSITIVE_INFINITY
            for (i in clipped.indices) {
                if (used[i]) continue
                val dStart = hypot((clipped[i].first.x - curEnd.x).toDouble(), (clipped[i].first.y - curEnd.y).toDouble())
                if (dStart < bestDist) {
                    bestDist = dStart
                    bestIdx = i
                    flip = false
                }
                val dEnd = hypot((clipped[i].second.x - curEnd.x).toDouble(), (clipped[i].second.y - curEnd.y).toDouble())
                if (dEnd < bestDist) {
                    bestDist = dEnd
                    bestIdx = i
                    flip = true
                }
            }
            used[bestIdx] = true
            val seg = if (flip) clipped[bestIdx].second to clipped[bestIdx].first else clipped[bestIdx]
            ordered.add(seg)
            curEnd = seg.second
        }

        val waypoints = mutableListOf<CoverageWaypoint>()
        ordered.forEachIndexed { passIdx, (s, e) ->
            if (waypoints.isNotEmpty()) {
                waypoints.add(CoverageWaypoint(point = s, toolActive = false, passIndex = passIdx))
            }
            val len = hypot((e.x - s.x).toDouble(), (e.y - s.y).toDouble())
            val steps = max(1, ceil(len / max(0.2, config.waypointSpacingM)).toInt())
            for (i in 0..steps) {
                val f = i.toDouble() / steps.toDouble()
                val pt = Point2D(
                    (s.x + f * (e.x - s.x)).toFloat(),
                    (s.y + f * (e.y - s.y)).toFloat()
                )
                if (!isPointInsidePolygon(pt, polygon, config.boundaryToleranceM)) {
                    return CoveragePlanResult(
                        valid = false,
                        areaSqMeters = area,
                        error = "Generated coverage waypoint fell outside permitted polygon."
                    )
                }
                waypoints.add(CoverageWaypoint(point = pt, toolActive = true, passIndex = passIdx))
            }
        }

        return CoveragePlanResult(
            valid = true,
            waypoints = waypoints,
            entryPoint = waypoints.first().point,
            totalPasses = ordered.size,
            areaSqMeters = area
        )
    }

    fun planTransit(
        localization: LocalizationTelemetry,
        robotPose: Point2D?,
        coveragePlan: CoveragePlanResult,
        obstacles: List<ObstacleDto> = emptyList(),
        obstacleMapVerified: Boolean = false,
        obstacleClearanceM: Double = 0.60
    ): TransitPlanResult {
        val entry = coveragePlan.entryPoint
        if (!coveragePlan.valid || entry == null) {
            return TransitPlanResult(
                valid = false,
                executable = false,
                obstaclesVerified = obstacleMapVerified,
                reason = "TRANSIT PATH NOT AVAILABLE: coverage plan has no valid entry point."
            )
        }
        if (localization.status == "DISCONNECTED") {
            return TransitPlanResult(false, false, obstacleMapVerified, reason = "ROBOT DISCONNECTED")
        }
        if (!localization.hasPose2d || robotPose == null || localization.status != "RELATIVE_POSE_2D") {
            return TransitPlanResult(
                valid = false,
                executable = false,
                obstaclesVerified = obstacleMapVerified,
                reason = "TRANSIT PATH NOT AVAILABLE: 2D robot pose is not observable from single-link RSSI."
            )
        }
        for (obs in obstacles) {
            val d = pointToSegmentDistance(Point2D(obs.x, obs.y), robotPose, entry)
            if (d < obs.radiusM + obstacleClearanceM) {
                return TransitPlanResult(
                    valid = false,
                    executable = false,
                    obstaclesVerified = obstacleMapVerified,
                    reason = "TRANSIT PATH NOT AVAILABLE: obstacle blocks approach to work area entry."
                )
            }
        }
        val dist = hypot((entry.x - robotPose.x).toDouble(), (entry.y - robotPose.y).toDouble())
        val steps = max(1, ceil(dist / 0.75).toInt())
        val pts = (0..steps).map { i ->
            val f = i.toDouble() / steps.toDouble()
            Point2D(
                (robotPose.x + f * (entry.x - robotPose.x)).toFloat(),
                (robotPose.y + f * (entry.y - robotPose.y)).toFloat()
            )
        }
        return TransitPlanResult(
            valid = true,
            executable = obstacleMapVerified,
            obstaclesVerified = obstacleMapVerified,
            waypoints = pts,
            estimatedLengthM = dist,
            reason = if (obstacleMapVerified) {
                "Transit path validated (tool disengaged during transit)."
            } else {
                "UNVERIFIED TRANSIT PATH: obstacle-free corridor not verified on hardware."
            }
        )
    }

    private fun rotatePoint(p: Point2D, angleRad: Double): Point2D {
        val c = cos(angleRad)
        val s = sin(angleRad)
        return Point2D((p.x * c - p.y * s).toFloat(), (p.x * s + p.y * c).toFloat())
    }

    private fun pointToSegmentDistance(p: Point2D, a: Point2D, b: Point2D): Double {
        val dx = (b.x - a.x).toDouble()
        val dy = (b.y - a.y).toDouble()
        val len2 = dx * dx + dy * dy
        if (len2 < 1e-12) return hypot((p.x - a.x).toDouble(), (p.y - a.y).toDouble())
        val t = (((p.x - a.x) * dx + (p.y - a.y) * dy) / len2).coerceIn(0.0, 1.0)
        return hypot(p.x - (a.x + t * dx), p.y - (a.y + t * dy))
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

        if ((o1 > 1e-6 && o2 < -1e-6 || o1 < -1e-6 && o2 > 1e-6) &&
            (o3 > 1e-6 && o4 < -1e-6 || o3 < -1e-6 && o4 > 1e-6)
        ) return true
        if (abs(o1) <= 1e-6 && onSeg(p1, p2, q1)) return true
        if (abs(o2) <= 1e-6 && onSeg(p1, p2, q2)) return true
        if (abs(o3) <= 1e-6 && onSeg(q1, q2, p1)) return true
        if (abs(o4) <= 1e-6 && onSeg(q1, q2, p2)) return true
        return false
    }
}
