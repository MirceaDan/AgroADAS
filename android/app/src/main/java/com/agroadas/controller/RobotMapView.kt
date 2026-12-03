package com.agroadas.controller

import android.content.Context
import android.graphics.Canvas
import android.graphics.Color
import android.graphics.Paint
import android.graphics.Path
import android.util.AttributeSet
import android.view.MotionEvent
import android.view.View
import kotlin.math.cos
import kotlin.math.min
import kotlin.math.sin

/**
 * Interactive 2D world map view showing:
 *  - Robot position and orientation
 *  - Mapped boundaries & obstacles
 *  - Planned coverage route & completed progress
 *  - Touch-based work-area polygon drawing
 */
class RobotMapView @JvmOverloads constructor(
    context: Context,
    attrs: AttributeSet? = null
) : View(context, attrs) {

    private var telemetry: TelemetrySnapshot? = null
    private val drawnAreaVertices = mutableListOf<Point2D>()

    private val bgPaint = Paint().apply { color = Color.rgb(24, 30, 26) }
    private val boundaryPaint = Paint().apply {
        color = Color.rgb(120, 200, 120)
        style = Paint.Style.STROKE
        strokeWidth = 3f
    }
    private val userAreaPaint = Paint().apply {
        color = Color.rgb(255, 200, 40)
        style = Paint.Style.STROKE
        strokeWidth = 4f
    }
    private val routePaint = Paint().apply {
        color = Color.rgb(66, 165, 245)
        style = Paint.Style.STROKE
        strokeWidth = 3f
    }
    private val completedRoutePaint = Paint().apply {
        color = Color.rgb(76, 175, 80)
        style = Paint.Style.STROKE
        strokeWidth = 5f
    }
    private val obstaclePaint = Paint().apply {
        color = Color.rgb(239, 83, 80)
        style = Paint.Style.FILL
    }
    private val robotPaint = Paint().apply {
        color = Color.WHITE
        style = Paint.Style.FILL
        strokeWidth = 4f
    }

    private val worldExtentM = 11f

    fun updateTelemetry(snapshot: TelemetrySnapshot) {
        telemetry = snapshot
        invalidate()
    }

    fun getDrawnWorkArea(): List<Point2D> = drawnAreaVertices.toList()

    fun clearDrawnWorkArea() {
        drawnAreaVertices.clear()
        invalidate()
    }

    private fun worldToScreen(pt: Point2D): Pair<Float, Float> {
        val pad = 32f
        val scale = (min(width, height) - 2f * pad) / worldExtentM
        val sx = pad + pt.x * scale
        val sy = height - pad - pt.y * scale
        return sx to sy
    }

    private fun screenToWorld(sx: Float, sy: Float): Point2D {
        val pad = 32f
        val scale = ((min(width, height) - 2f * pad) / worldExtentM).coerceAtLeast(1f)
        val wx = ((sx - pad) / scale).coerceIn(0f, worldExtentM)
        val wy = ((height - pad - sy) / scale).coerceIn(0f, worldExtentM)
        return Point2D(wx, wy)
    }

    override fun onTouchEvent(event: MotionEvent): Boolean {
        if (event.action == MotionEvent.ACTION_DOWN) {
            drawnAreaVertices.add(screenToWorld(event.x, event.y))
            invalidate()
            return true
        }
        return super.onTouchEvent(event)
    }

    override fun onDraw(canvas: Canvas) {
        super.onDraw(canvas)
        canvas.drawRect(0f, 0f, width.toFloat(), height.toFloat(), bgPaint)

        val snap = telemetry ?: return

        // Mapped boundaries
        for (poly in snap.mappedBoundaries) {
            drawPolygon(canvas, poly, boundaryPaint, close = true)
        }

        // User-selected work area
        if (drawnAreaVertices.size >= 2) {
            drawPolygon(canvas, drawnAreaVertices, userAreaPaint, close = drawnAreaVertices.size >= 3)
        }

        // Planned route & completed portion
        if (snap.plannedRoute.size >= 2) {
            drawPolygon(canvas, snap.plannedRoute, routePaint, close = false)
            if (snap.completedWaypoints >= 2) {
                drawPolygon(
                    canvas,
                    snap.plannedRoute.take(snap.completedWaypoints),
                    completedRoutePaint,
                    close = false
                )
            }
        }

        // Obstacles
        val scale = (min(width, height) - 64f) / worldExtentM
        for (obs in snap.obstacles) {
            val (ox, oy) = worldToScreen(Point2D(obs.x, obs.y))
            canvas.drawCircle(ox, oy, obs.radiusM * scale, obstaclePaint)
        }

        // Robot pose & heading vector
        val (rx, ry) = worldToScreen(Point2D(snap.x, snap.y))
        canvas.drawCircle(rx, ry, 14f, robotPaint)
        val hx = rx + cos(snap.yawRad) * 28f
        val hy = ry - sin(snap.yawRad) * 28f
        canvas.drawLine(rx, ry, hx, hy, robotPaint)
    }

    private fun drawPolygon(canvas: Canvas, pts: List<Point2D>, paint: Paint, close: Boolean) {
        if (pts.isEmpty()) return
        val path = Path()
        val (x0, y0) = worldToScreen(pts[0])
        path.moveTo(x0, y0)
        for (i in 1 until pts.size) {
            val (xi, yi) = worldToScreen(pts[i])
            path.lineTo(xi, yi)
        }
        if (close) path.close()
        canvas.drawPath(path, paint)
    }
}
