package com.agroadas.controller

import java.time.Clock
import java.time.LocalDate
import java.time.Month
import kotlin.math.PI
import kotlin.math.sin

data class ChristmasLightBulb(
    val x: Float,
    val y: Float,
    val z: Float,
    val phaseOffset: Float
)

/**
 * Seasonal theme rules and deterministic visual helpers for the AgroADAS main screen.
 *
 * Christmas theme is active every year from November 15 through January 6 (inclusive)
 * based on the device's local date.
 */
object SeasonalTheme {

    const val BULB_RADIUS = 0.017f

    private val FESTIVE_PALETTE = arrayOf(
        floatArrayOf(0.98f, 0.16f, 0.18f), // Festive red
        floatArrayOf(1.00f, 0.78f, 0.18f), // Warm gold
        floatArrayOf(0.14f, 0.90f, 0.36f), // Emerald green
        floatArrayOf(0.22f, 0.68f, 1.00f), // Ice blue
        floatArrayOf(0.95f, 0.28f, 0.78f)  // Berry magenta
    )

    /**
     * Returns true if [date] falls within the annual Christmas season:
     * November 15 through January 6, inclusive.
     */
    fun isChristmasSeason(date: LocalDate = LocalDate.now()): Boolean =
        when (date.month) {
            Month.NOVEMBER -> date.dayOfMonth >= 15
            Month.DECEMBER -> true
            Month.JANUARY -> date.dayOfMonth <= 6
            else -> false
        }

    fun isChristmasSeason(clock: Clock): Boolean = isChristmasSeason(LocalDate.now(clock))

    /**
     * Bulb anchor coordinates fitted to the AgroADAS tractor GLB geometry
     * (roof perimeter, sloped hood brow, front fenders, and rear cultivator toolbar).
     */
    val TRACTOR_LIGHT_BULBS: List<ChristmasLightBulb> = buildList {
        fun addBulb(x: Float, y: Float, z: Float) {
            val idx = size
            add(ChristmasLightBulb(x, y, z, phaseOffset = idx * 0.65f))
        }

        // Right & left roof rails (outside the flush roof solar panel trim)
        for (z in listOf(0.16f, 0.04f, -0.08f, -0.20f, -0.31f)) {
            addBulb(0.212f, 0.596f, z)
            addBulb(-0.212f, 0.596f, z)
        }

        // Front roof crest
        for (x in listOf(-0.14f, -0.05f, 0.05f, 0.14f)) {
            addBulb(x, 0.596f, 0.188f)
        }

        // Rear roof crest (flanking the red safety beacon)
        for (x in listOf(-0.15f, -0.095f, 0.095f, 0.15f)) {
            addBulb(x, 0.596f, -0.322f)
        }

        // Sloped hood side edges
        addBulb(0.222f, 0.545f, 0.31f)
        addBulb(-0.222f, 0.545f, 0.31f)
        addBulb(0.228f, 0.508f, 0.435f)
        addBulb(-0.228f, 0.508f, 0.435f)

        // Front hood brow (above the LED light bar and camera pod)
        for (x in listOf(-0.14f, -0.07f, 0.0f, 0.07f, 0.14f)) {
            addBulb(x, 0.508f, 0.448f)
        }

        // Sculpted front wheel fenders
        for (z in listOf(0.13f, 0.24f, 0.35f)) {
            addBulb(0.302f, 0.455f, z)
            addBulb(-0.302f, 0.455f, z)
        }

        // Rear cultivator cross toolbar
        for (x in listOf(-0.26f, -0.13f, 0.0f, 0.13f, 0.26f)) {
            addBulb(x, 0.305f, -0.73f)
        }
    }

    /**
     * Computes a gently animated RGB color (each channel in [0f, 1f]) for [bulbIndex]
     * at elapsed time [timeSec], writing into [outRgb] (length >= 3).
     */
    fun evaluateBulbColor(bulbIndex: Int, timeSec: Float, outRgb: FloatArray) {
        val paletteSize = FESTIVE_PALETTE.size
        val shifted = ((bulbIndex.toFloat() + timeSec * 0.22f) % paletteSize + paletteSize) % paletteSize
        val idxA = shifted.toInt() % paletteSize
        val idxB = (idxA + 1) % paletteSize
        val frac = shifted - idxA
        // Smoothstep easing for gentle color transitions
        val t = frac * frac * (3f - 2f * frac)

        val cA = FESTIVE_PALETTE[idxA]
        val cB = FESTIVE_PALETTE[idxB]
        val twinkle = 0.78f + 0.22f * sin(timeSec * 1.9f + bulbIndex * 0.85f)

        outRgb[0] = ((cA[0] + (cB[0] - cA[0]) * t) * twinkle).coerceIn(0f, 1f)
        outRgb[1] = ((cA[1] + (cB[1] - cA[1]) * t) * twinkle).coerceIn(0f, 1f)
        outRgb[2] = ((cA[2] + (cB[2] - cA[2]) * t) * twinkle).coerceIn(0f, 1f)
    }
}

/**
 * Lightweight, allocation-free 2D NDC snowfield for subtle background falling snow.
 * Each particle emits 4 floats: (x, y, pointSizePx, alpha).
 */
class BackgroundSnowField(val count: Int = 56) {

    private val baseX = FloatArray(count)
    private val yPos = FloatArray(count)
    private val fallSpeed = FloatArray(count)
    private val driftAmp = FloatArray(count)
    private val driftFreq = FloatArray(count)
    private val phase = FloatArray(count)
    private val baseSize = FloatArray(count)
    private val alpha = FloatArray(count)

    init {
        for (i in 0 until count) {
            // Quasi-random golden-ratio sequence for even, natural spread
            val u1 = ((i * 0.61803398875) % 1.0).toFloat()
            val u2 = (((i + 7) * 0.38196601125) % 1.0).toFloat()
            val u3 = (((i + 13) * 0.75487766625) % 1.0).toFloat()
            baseX[i] = -0.96f + u1 * 1.92f
            yPos[i] = -1.0f + u2 * 2.0f
            fallSpeed[i] = 0.06f + u3 * 0.10f
            driftAmp[i] = 0.015f + u1 * 0.030f
            driftFreq[i] = 0.6f + u2 * 0.8f
            phase[i] = (u3 * 2.0 * PI).toFloat()
            baseSize[i] = 2.6f + u3 * 3.4f
            alpha[i] = 0.22f + u2 * 0.26f
        }
    }

    /**
     * Advances snowflakes by [dtSec] and writes packed (x, y, sizePx, alpha) tuples
     * into [outBuffer] (length >= count * 4).
     */
    fun step(dtSec: Float, timeSec: Float, sizeScale: Float, outBuffer: FloatArray) {
        val clampedDt = dtSec.coerceIn(0f, 0.1f)
        val scale = sizeScale.coerceIn(0.6f, 2.4f)
        for (i in 0 until count) {
            var y = yPos[i] - fallSpeed[i] * clampedDt
            if (y < -1.08f) {
                y += 2.16f
            }
            yPos[i] = y
            val x = baseX[i] + driftAmp[i] * sin(timeSec * driftFreq[i] + phase[i])
            val base = i * 4
            outBuffer[base] = x
            outBuffer[base + 1] = y
            outBuffer[base + 2] = baseSize[i] * scale
            outBuffer[base + 3] = alpha[i]
        }
    }
}
