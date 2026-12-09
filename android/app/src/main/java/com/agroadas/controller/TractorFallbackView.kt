package com.agroadas.controller

import android.content.Context
import android.graphics.Canvas
import android.graphics.Color
import android.graphics.LinearGradient
import android.graphics.Paint
import android.graphics.Path
import android.graphics.RectF
import android.graphics.Shader
import android.util.AttributeSet
import android.view.View

/**
 * Graceful 2D vector fallback rendered when OpenGL ES 3D rendering is unavailable
 * or the GLB asset cannot be loaded.
 */
class TractorFallbackView @JvmOverloads constructor(
    context: Context,
    attrs: AttributeSet? = null
) : View(context, attrs) {

    var statusNote: String = "2D Preview Fallback"
        set(value) {
            field = value
            invalidate()
        }

    var christmasThemeEnabled: Boolean = false
        set(value) {
            if (field != value) {
                field = value
                invalidate()
            }
        }

    private val bodyGreen = Paint(Paint.ANTI_ALIAS_FLAG).apply { color = Color.rgb(43, 74, 56) }
    private val charcoal = Paint(Paint.ANTI_ALIAS_FLAG).apply { color = Color.rgb(32, 37, 42) }
    private val tirePaint = Paint(Paint.ANTI_ALIAS_FLAG).apply { color = Color.rgb(22, 24, 27) }
    private val hubPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply { color = Color.rgb(74, 84, 92) }
    private val solarPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply { color = Color.rgb(26, 51, 86) }
    private val ledPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply { color = Color.rgb(242, 250, 255) }
    private val beaconPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply { color = Color.rgb(211, 47, 47) }
    private val shadowPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply { color = Color.argb(140, 8, 12, 16) }
    private val notePaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        color = Color.rgb(160, 178, 190)
        textSize = 26f
        textAlign = Paint.Align.CENTER
    }
    private val snowPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply { color = Color.argb(95, 224, 240, 255) }
    private val bulbPaint = Paint(Paint.ANTI_ALIAS_FLAG)
    private val bulbRgb = FloatArray(3)

    override fun onDraw(canvas: Canvas) {
        super.onDraw(canvas)
        val w = width.toFloat()
        val h = height.toFloat()
        val bg = Paint().apply {
            shader = LinearGradient(0f, 0f, 0f, h, Color.rgb(15, 22, 28), Color.rgb(24, 34, 42), Shader.TileMode.CLAMP)
        }
        canvas.drawRect(0f, 0f, w, h, bg)

        val cx = w * 0.5f
        val cy = h * 0.54f
        val s = minOf(w, h) * 0.36f

        if (christmasThemeEnabled) {
            for (i in 0 until 24) {
                val sx = (((i * 0.61803398875) % 1.0) * w).toFloat()
                val sy = ((((i + 5) * 0.38196601125) % 1.0) * h).toFloat()
                canvas.drawCircle(sx, sy, 2.5f + (i % 3), snowPaint)
            }
        }

        // Ground shadow
        canvas.drawOval(RectF(cx - s * 1.15f, cy + s * 0.38f, cx + s * 1.15f, cy + s * 0.62f), shadowPaint)

        // Rear cultivator attachment
        canvas.drawRect(cx - s * 1.18f, cy + s * 0.05f, cx - s * 0.72f, cy + s * 0.16f, bodyGreen)
        for (i in 0..2) {
            val dx = cx - s * (1.12f - i * 0.14f)
            canvas.drawCircle(dx, cy + s * 0.30f, s * 0.12f, hubPaint)
        }

        // Charcoal lower chassis
        canvas.drawRoundRect(RectF(cx - s * 0.75f, cy - s * 0.05f, cx + s * 0.85f, cy + s * 0.32f), 14f, 14f, charcoal)

        // Angular dark-green upper body
        val bodyPath = Path().apply {
            moveTo(cx - s * 0.72f, cy + s * 0.02f)
            lineTo(cx - s * 0.58f, cy - s * 0.44f)
            lineTo(cx + s * 0.32f, cy - s * 0.44f)
            lineTo(cx + s * 0.82f, cy - s * 0.16f)
            lineTo(cx + s * 0.84f, cy + s * 0.04f)
            close()
        }
        canvas.drawPath(bodyPath, bodyGreen)

        // Solar panel on roof
        canvas.drawRoundRect(RectF(cx - s * 0.48f, cy - s * 0.48f, cx + s * 0.28f, cy - s * 0.38f), 6f, 6f, solarPaint)
        // Red safety beacon
        canvas.drawRoundRect(RectF(cx - s * 0.60f, cy - s * 0.52f, cx - s * 0.42f, cy - s * 0.44f), 5f, 5f, beaconPaint)
        // Front LED light strip
        canvas.drawRoundRect(RectF(cx + s * 0.62f, cy - s * 0.16f, cx + s * 0.86f, cy - s * 0.09f), 4f, 4f, ledPaint)

        // Rear wheel & large front drive wheel
        canvas.drawCircle(cx - s * 0.44f, cy + s * 0.28f, s * 0.22f, tirePaint)
        canvas.drawCircle(cx - s * 0.44f, cy + s * 0.28f, s * 0.11f, hubPaint)
        canvas.drawCircle(cx + s * 0.42f, cy + s * 0.22f, s * 0.30f, tirePaint)
        canvas.drawCircle(cx + s * 0.42f, cy + s * 0.22f, s * 0.16f, hubPaint)

        if (christmasThemeEnabled) {
            val bulbCoords = arrayOf(
                floatArrayOf(cx - s * 0.52f, cy - s * 0.44f),
                floatArrayOf(cx - s * 0.30f, cy - s * 0.44f),
                floatArrayOf(cx - s * 0.08f, cy - s * 0.44f),
                floatArrayOf(cx + s * 0.14f, cy - s * 0.44f),
                floatArrayOf(cx + s * 0.34f, cy - s * 0.40f),
                floatArrayOf(cx + s * 0.56f, cy - s * 0.29f),
                floatArrayOf(cx + s * 0.76f, cy - s * 0.17f)
            )
            val bulbR = (s * 0.036f).coerceAtLeast(4f)
            for (i in bulbCoords.indices) {
                SeasonalTheme.evaluateBulbColor(i, 0f, bulbRgb)
                bulbPaint.color = Color.rgb(
                    (bulbRgb[0] * 255f).toInt(),
                    (bulbRgb[1] * 255f).toInt(),
                    (bulbRgb[2] * 255f).toInt()
                )
                canvas.drawCircle(bulbCoords[i][0], bulbCoords[i][1], bulbR, bulbPaint)
            }
        }

        canvas.drawText(statusNote, cx, h - 22f, notePaint)
    }
}
