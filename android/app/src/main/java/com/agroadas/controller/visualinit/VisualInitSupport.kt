package com.agroadas.controller.visualinit

import com.agroadas.controller.TelemetrySnapshot
import kotlin.math.hypot
import kotlin.math.max
import kotlin.math.min

/**
 * Decoder for Ultralytics YOLOv8/YOLO11 detection exports (ONNX/TFLite "raw" head).
 * Output tensor layout: [1, 4 + numClasses, numAnchors], channel-first; rows 0..3 are
 * cx, cy, w, h in letterboxed-input pixels, rows 4.. are per-class scores (already sigmoid'ed).
 * Verified against models/tractor/best.pt: output (1, 6, 8400), names {0: haybale, 1: tractor}.
 */
object YoloDecoder {
    fun decode(
        output: FloatArray,
        numClasses: Int,
        numAnchors: Int,
        inputSize: Int,
        imageWidth: Int,
        imageHeight: Int,
        labels: List<String>,
        confThreshold: Float = 0.25f,
        iouThreshold: Float = 0.45f
    ): List<TractorDetection> {
        require(output.size == (4 + numClasses) * numAnchors) { "Unexpected YOLO output size" }
        // Letterbox: scale to fit, pad evenly (Ultralytics default, center=True).
        val scale = min(inputSize.toFloat() / imageWidth, inputSize.toFloat() / imageHeight)
        val padX = (inputSize - imageWidth * scale) / 2f
        val padY = (inputSize - imageHeight * scale) / 2f
        val raw = ArrayList<TractorDetection>()
        for (a in 0 until numAnchors) {
            var bestC = -1
            var bestS = confThreshold
            for (c in 0 until numClasses) {
                val s = output[(4 + c) * numAnchors + a]
                if (s >= bestS) {
                    bestS = s
                    bestC = c
                }
            }
            if (bestC < 0) continue
            val cx = output[a]
            val cy = output[numAnchors + a]
            val w = output[2 * numAnchors + a]
            val h = output[3 * numAnchors + a]
            val l = ((cx - w / 2f - padX) / scale).toDouble().coerceIn(0.0, imageWidth.toDouble())
            val t = ((cy - h / 2f - padY) / scale).toDouble().coerceIn(0.0, imageHeight.toDouble())
            val r = ((cx + w / 2f - padX) / scale).toDouble().coerceIn(0.0, imageWidth.toDouble())
            val bt = ((cy + h / 2f - padY) / scale).toDouble().coerceIn(0.0, imageHeight.toDouble())
            if (r - l < 1.0 || bt - t < 1.0) continue
            raw.add(TractorDetection(PixelBox(l, t, r, bt), bestS.toDouble(), bestC, labels.getOrElse(bestC) { "class$bestC" }))
        }
        return nms(raw, iouThreshold)
    }

    fun nms(dets: List<TractorDetection>, iouThreshold: Float): List<TractorDetection> {
        val kept = ArrayList<TractorDetection>()
        for (d in dets.sortedByDescending { it.confidence }) {
            if (kept.none { it.classId == d.classId && iou(it.box, d.box) > iouThreshold }) kept.add(d)
        }
        return kept
    }

    fun iou(a: PixelBox, b: PixelBox): Double {
        val iw = max(0.0, min(a.right, b.right) - max(a.left, b.left))
        val ih = max(0.0, min(a.bottom, b.bottom) - max(a.top, b.top))
        val inter = iw * ih
        val union = a.width * a.height + b.width * b.height - inter
        return if (union <= 0.0) 0.0 else inter / union
    }
}

/**
 * Optional temporal consistency check over consecutive single-frame estimates. It only gates
 * confirmation; it never produces a metric depth by itself (each frame has its own metric range
 * from the ground-plane model).
 */
class ObservationConsistency(
    private val windowSize: Int = 5,
    private val minValid: Int = 3,
    private val maxSpreadM: Double = 3.0
) {
    private val window = ArrayDeque<VisualInitResult>()

    fun add(r: VisualInitResult) {
        window.addLast(r)
        while (window.size > windowSize) window.removeFirst()
    }

    fun reset() = window.clear()

    /** Null when consistent; otherwise the reason confirmation should stay disabled. */
    fun inconsistencyReason(): String? {
        val valid = window.filter { it.confirmable }
        if (window.size < minValid || valid.size < minValid) {
            return "Need $minValid valid frames (have ${valid.size})"
        }
        val lat0 = valid.map { it.latitudeDeg!! }.average()
        val lon0 = valid.map { it.longitudeDeg!! }.average()
        val spread = valid.maxOf {
            val (e, n) = GeoEnu.geoToEnu(lat0, lon0, it.latitudeDeg!!, it.longitudeDeg!!)
            hypot(e, n)
        }
        return if (spread > maxSpreadM) "Estimates disagree by %.1f m across frames".format(spread) else null
    }
}

enum class InitialPositionValidity(val label: String) {
    NONE("No visual initial position"),
    CONFIRMED_INITIAL("Confirmed initial position (one-shot, not a tracked pose)"),
    POTENTIALLY_STALE("Initial position potentially stale - tractor may have moved")
}

data class ConfirmedInitialPosition(
    val latitudeDeg: Double,
    val longitudeDeg: Double,
    val confirmedAtMs: Long,
    val result: VisualInitResult,
    /** Robot-reported local pose when confirmed, used to detect later motion. */
    val robotX: Float,
    val robotY: Float
)

/**
 * Phone-side record of the user-confirmed visual initial position. Deliberately NOT part of
 * TelemetrySnapshot / LocalizationTelemetry and never consulted by PreflightGate, so it cannot
 * authorise autonomous movement. It also never reports a pose as "valid" after the robot moves.
 */
class VisualInitSession(private val maxAgeMs: Long = 5 * 60_000L, private val motionThresholdM: Double = 0.5) {
    var confirmed: ConfirmedInitialPosition? = null
        private set

    /** Returns false (and stores nothing) unless the result is a confirmable valid experimental estimate. */
    fun confirm(result: VisualInitResult, nowMs: Long, telemetry: TelemetrySnapshot?): Boolean {
        if (!result.confirmable) return false
        confirmed = ConfirmedInitialPosition(
            result.latitudeDeg!!, result.longitudeDeg!!, nowMs, result,
            telemetry?.x ?: 0f, telemetry?.y ?: 0f
        )
        return true
    }

    fun clear() {
        confirmed = null
    }

    fun validity(nowMs: Long, telemetry: TelemetrySnapshot?): InitialPositionValidity {
        val c = confirmed ?: return InitialPositionValidity.NONE
        if (nowMs - c.confirmedAtMs > maxAgeMs || nowMs < c.confirmedAtMs) return InitialPositionValidity.POTENTIALLY_STALE
        if (telemetry != null) {
            if (telemetry.state == "ACTIVE") return InitialPositionValidity.POTENTIALLY_STALE
            if (hypot((telemetry.x - c.robotX).toDouble(), (telemetry.y - c.robotY).toDouble()) > motionThresholdM) {
                return InitialPositionValidity.POTENTIALLY_STALE
            }
        }
        return InitialPositionValidity.CONFIRMED_INITIAL
    }
}
