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
 * Pure coordinate mapper between CameraX's native sensor buffer (bufW x bufH) and the upright
 * display image obtained by rotating the native buffer clockwise by [rotationDeg] (0, 90, 180, 270).
 *
 * Running the YOLO detector on the upright image prevents portrait-mode sideways-tractor misses,
 * while mapping detected boxes back to native-buffer coordinates preserves [VisualGeolocator]'s
 * exact camera-intrinsics geometry without modification.
 */
object UprightFrameMapper {
    fun normalizeRotation(rotationDeg: Int): Int = ((rotationDeg % 360) + 360) % 360

    fun uprightDimensions(bufW: Int, bufH: Int, rotationDeg: Int): Pair<Int, Int> =
        if (normalizeRotation(rotationDeg) % 180 == 0) Pair(bufW, bufH) else Pair(bufH, bufW)

    /** Maps a point (u, v) in native buffer pixels to upright image pixels (x, y). */
    fun nativeToUprightPoint(u: Double, v: Double, bufW: Int, bufH: Int, rotationDeg: Int): Pair<Double, Double> =
        when (normalizeRotation(rotationDeg)) {
            90 -> Pair(bufH - v, u)
            180 -> Pair(bufW - u, bufH - v)
            270 -> Pair(v, bufW - u)
            else -> Pair(u, v)
        }

    /** Inverse of [nativeToUprightPoint]: maps upright pixel (x, y) back to native buffer (u, v). */
    fun uprightToNativePoint(x: Double, y: Double, bufW: Int, bufH: Int, rotationDeg: Int): Pair<Double, Double> =
        when (normalizeRotation(rotationDeg)) {
            90 -> Pair(y, bufH - x)
            180 -> Pair(bufW - x, bufH - y)
            270 -> Pair(bufW - y, x)
            else -> Pair(x, y)
        }

    /** Maps an axis-aligned box in upright pixels back to an axis-aligned box in native buffer pixels. */
    fun uprightToNativeBox(box: PixelBox, bufW: Int, bufH: Int, rotationDeg: Int): PixelBox {
        val c1 = uprightToNativePoint(box.left, box.top, bufW, bufH, rotationDeg)
        val c2 = uprightToNativePoint(box.right, box.bottom, bufW, bufH, rotationDeg)
        val l = min(c1.first, c2.first).coerceIn(0.0, bufW.toDouble())
        val r = max(c1.first, c2.first).coerceIn(0.0, bufW.toDouble())
        val t = min(c1.second, c2.second).coerceIn(0.0, bufH.toDouble())
        val b = max(c1.second, c2.second).coerceIn(0.0, bufH.toDouble())
        return PixelBox(l, t, r, b)
    }
}

/**
 * Normalizes a SensorEvent.timestamp (nanoseconds) into the elapsedRealtime millisecond clock
 * domain used by Location.elapsedRealtimeNanos and SystemClock.elapsedRealtime().
 *
 * Most Android devices use elapsedRealtimeNanos for SensorEvent.timestamp, but some sensor HALs
 * report uptimeNanos or epoch nanoseconds. When the hardware timestamp is within [maxDomainDeltaMs]
 * of [nowElapsedMs] we preserve it; otherwise we fall back to [nowElapsedMs] to prevent bogus
 * negative or multi-second ages from mismatched clock domains.
 */
object SensorTimestampNormalizer {
    fun toElapsedRealtimeMs(
        eventTimestampNanos: Long,
        nowElapsedMs: Long,
        maxDomainDeltaMs: Long = 5_000L
    ): Long {
        if (eventTimestampNanos <= 0L) return nowElapsedMs
        val candidateMs = eventTimestampNanos / 1_000_000L
        return if (kotlin.math.abs(candidateMs - nowElapsedMs) <= maxDomainDeltaMs) {
            candidateMs
        } else {
            nowElapsedMs
        }
    }
}

data class VisualInitConfirmUiState(
    val canConfirm: Boolean,
    val blockingReason: String?
)

/**
 * Pure confirmation gate for the VisualInitActivity UI button. Never depends on Raspberry Pi
 * connectivity, TCP state, or robot telemetry.
 */
object VisualInitConfirmationEvaluator {
    fun evaluate(
        detectorAvailable: Boolean,
        detectorLoadError: String?,
        result: VisualInitResult?,
        consistencyReason: String?,
        resultAgeMs: Long,
        maxConfirmFreshnessMs: Long = 3_000L
    ): VisualInitConfirmUiState {
        if (!detectorAvailable) {
            return VisualInitConfirmUiState(false, detectorLoadError ?: "Tractor detector model unavailable")
        }
        if (result == null) {
            return VisualInitConfirmUiState(false, "Waiting for first camera frame")
        }
        if (!result.confirmable) {
            return VisualInitConfirmUiState(false, "${result.status.label}: ${result.reason}")
        }
        if (resultAgeMs > maxConfirmFreshnessMs || resultAgeMs < 0L) {
            return VisualInitConfirmUiState(false, "Estimate expired (${resultAgeMs} ms old); hold steady for a fresh frame")
        }
        if (consistencyReason != null) {
            return VisualInitConfirmUiState(false, consistencyReason)
        }
        return VisualInitConfirmUiState(true, null)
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

/**
 * Pure presentation state for the map's experimental visual-init tractor marker,
 * kept completely independent from phone GPS location and robot telemetry markers.
 */
data class TractorMarkerState(
    val visible: Boolean,
    val latitudeDeg: Double? = null,
    val longitudeDeg: Double? = null,
    val stale: Boolean = false,
    val statusLabel: String,
    val title: String? = null,
    val snippet: String? = null
)

object TractorMarkerResolver {
    fun resolve(
        session: VisualInitSession,
        nowMs: Long,
        telemetry: TelemetrySnapshot?
    ): TractorMarkerState {
        val c = session.confirmed ?: return TractorMarkerState(
            visible = false,
            statusLabel = "UNAVAILABLE"
        )
        val validity = session.validity(nowMs, telemetry)
        val stale = validity == InitialPositionValidity.POTENTIALLY_STALE
        return TractorMarkerState(
            visible = true,
            latitudeDeg = c.latitudeDeg,
            longitudeDeg = c.longitudeDeg,
            stale = stale,
            statusLabel = if (stale) "STALE" else "ESTIMATED (USER-CONFIRMED)",
            title = if (stale) {
                "Tractor visual estimate (POTENTIALLY STALE)"
            } else {
                "Tractor visual estimate (experimental, user-confirmed)"
            },
            snippet = if (stale) {
                "Stale camera estimate — tractor may have moved; not a verified pose"
            } else {
                "Camera ground-contact estimate; not a tracked robot pose"
            }
        )
    }
}
