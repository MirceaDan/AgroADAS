package com.agroadas.controller

import android.content.Context
import android.graphics.Canvas
import android.graphics.Color
import android.graphics.Paint
import android.graphics.Path
import android.util.AttributeSet
import android.view.MotionEvent
import android.view.View

/**
 * Transparent touch overlay placed above Google Maps.
 *
 * - When [drawingEnabled] is false, returns false from [onTouchEvent] so all pinch-to-zoom,
 *   pan, and rotate gestures pass directly to Google Maps.
 * - When [drawingEnabled] is true, captures finger strokes/taps without moving the map and
 *   forwards screen coordinates to the listener for projection to WGS84 LatLng.
 */
class MapDrawingOverlayView @JvmOverloads constructor(
    context: Context,
    attrs: AttributeSet? = null
) : View(context, attrs) {

    interface Listener {
        fun onDrawStart(screenX: Float, screenY: Float)
        fun onDrawMove(screenX: Float, screenY: Float)
        fun onDrawEnd()
    }

    var drawingEnabled: Boolean = false
        set(value) {
            field = value
            if (!value) {
                strokePoints.clear()
            }
            invalidate()
        }

    fun clearStroke() {
        strokePoints.clear()
        invalidate()
    }

    var listener: Listener? = null

    private val strokePoints = mutableListOf<Pair<Float, Float>>()
    private val strokePaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        color = Color.argb(220, 255, 213, 79)
        style = Paint.Style.STROKE
        strokeWidth = 6f
        strokeCap = Paint.Cap.ROUND
        strokeJoin = Paint.Join.ROUND
    }

    override fun onTouchEvent(event: MotionEvent): Boolean {
        if (!drawingEnabled) {
            return false
        }
        parent?.requestDisallowInterceptTouchEvent(true)
        when (event.actionMasked) {
            MotionEvent.ACTION_DOWN -> {
                strokePoints.clear()
                strokePoints.add(event.x to event.y)
                listener?.onDrawStart(event.x, event.y)
                invalidate()
                return true
            }
            MotionEvent.ACTION_MOVE -> {
                strokePoints.add(event.x to event.y)
                listener?.onDrawMove(event.x, event.y)
                invalidate()
                return true
            }
            MotionEvent.ACTION_UP, MotionEvent.ACTION_CANCEL -> {
                strokePoints.clear()
                listener?.onDrawEnd()
                invalidate()
                return true
            }
        }
        return true
    }

    override fun onDraw(canvas: Canvas) {
        super.onDraw(canvas)
        if (!drawingEnabled || strokePoints.size < 2) return
        val path = Path()
        path.moveTo(strokePoints[0].first, strokePoints[0].second)
        for (i in 1 until strokePoints.size) {
            path.lineTo(strokePoints[i].first, strokePoints[i].second)
        }
        canvas.drawPath(path, strokePaint)
    }
}
