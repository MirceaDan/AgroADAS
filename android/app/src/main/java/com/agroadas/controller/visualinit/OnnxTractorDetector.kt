package com.agroadas.controller.visualinit

import android.content.Context
import android.graphics.Bitmap
import android.graphics.Canvas
import android.graphics.Color
import android.graphics.Paint
import android.graphics.Rect
import android.os.SystemClock
import ai.onnxruntime.OnnxTensor
import ai.onnxruntime.OrtEnvironment
import ai.onnxruntime.OrtSession
import java.nio.FloatBuffer
import kotlin.math.min

/**
 * ONNX Runtime implementation of [TractorDetector] for an Ultralytics YOLOv8/YOLO11 export.
 *
 * Defaults to the retrained single-class AgroADAS tractor detector bundled at
 * `assets/models/tractor_detector.onnx` (class 0 = `tractor`, 640x640 RGB CHW, opset 12).
 * Keeps optional rollback compatibility with the legacy 2-class `models/tractor_best.onnx`
 * (`{0: haybale, 1: tractor}`) if explicitly requested or if the primary asset is absent.
 *
 * Captures explicit [loadError], [lastInferenceError], [lastInferenceMs], and [executionProvider]
 * so the UI can distinguish model-loading failures, runtime errors, and genuine missed detections.
 */
class OnnxTractorDetector(
    context: Context,
    private val assetName: String = PRIMARY_ASSET,
    private val labels: List<String> = PRIMARY_LABELS,
    val tractorClassId: Int = PRIMARY_TRACTOR_CLASS_ID,
    private val inputSize: Int = 640
) : TractorDetector {
    var activeAssetName: String = assetName
        private set
    var activeLabels: List<String> = labels
        private set
    var activeTractorClassId: Int = tractorClassId
        private set
    val executionProvider: String = "CPU"
    var loadError: String? = null
        private set
    @Volatile var lastInferenceError: String? = null
        private set
    @Volatile var lastInferenceMs: Double? = null
        private set

    override val name: String
        get() = "YOLO11n ONNX ($activeAssetName, $executionProvider)"

    private val env: OrtEnvironment?
    private val session: OrtSession?

    init {
        val e = runCatching { OrtEnvironment.getEnvironment() }
            .onFailure { loadError = "ONNX Runtime init failed: ${it.javaClass.simpleName}: ${it.message}" }
            .getOrNull()
        env = e
        session = if (e != null) {
            loadSession(context, e, assetName, labels, tractorClassId)
                ?: if (assetName == PRIMARY_ASSET && assetExists(context, LEGACY_ROLLBACK_ASSET)) {
                    loadSession(context, e, LEGACY_ROLLBACK_ASSET, LEGACY_LABELS, LEGACY_TRACTOR_CLASS_ID)
                } else {
                    null
                }
        } else {
            null
        }
    }

    private fun assetExists(context: Context, path: String): Boolean =
        runCatching { context.assets.open(path).close(); true }.getOrDefault(false)

    private fun loadSession(
        context: Context,
        e: OrtEnvironment,
        path: String,
        lbls: List<String>,
        tractorCls: Int
    ): OrtSession? {
        return try {
            val bytes = context.assets.open(path).use { it.readBytes() }
            val opts = OrtSession.SessionOptions().apply {
                setIntraOpNumThreads(2)
            }
            val s = e.createSession(bytes, opts)
            activeAssetName = path
            activeLabels = lbls
            activeTractorClassId = tractorCls
            loadError = null
            s
        } catch (t: Throwable) {
            loadError = "Model load failed ($path): ${t.javaClass.simpleName}: ${t.message}"
            null
        }
    }

    override fun isAvailable() = session != null

    override fun detect(frame: DetectorFrame): List<TractorDetection> {
        val s = session ?: return emptyList()
        val e = env ?: return emptyList()
        return try {
            val t0 = SystemClock.elapsedRealtimeNanos()
            val input = preprocess(frame)
            val dets = OnnxTensor.createTensor(
                e,
                FloatBuffer.wrap(input),
                longArrayOf(1, 3, inputSize.toLong(), inputSize.toLong())
            ).use { t ->
                s.run(mapOf(s.inputNames.first() to t)).use { out ->
                    @Suppress("UNCHECKED_CAST")
                    val raw = (out[0].value as Array<Array<FloatArray>>)[0] // [4 + nc][anchors]
                    val numClasses = raw.size - 4
                    val numAnchors = raw[0].size
                    val flat = FloatArray(raw.size * numAnchors)
                    for (r in raw.indices) System.arraycopy(raw[r], 0, flat, r * numAnchors, numAnchors)
                    YoloDecoder.decode(flat, numClasses, numAnchors, inputSize, frame.width, frame.height, activeLabels)
                }
            }
            lastInferenceMs = (SystemClock.elapsedRealtimeNanos() - t0) / 1_000_000.0
            lastInferenceError = null
            dets
        } catch (t: Throwable) {
            lastInferenceError = "Inference error: ${t.javaClass.simpleName}: ${t.message}"
            emptyList()
        }
    }

    /** Letterbox (centre, grey 114) to inputSize, RGB, CHW, 0..1 - matches Ultralytics preprocessing. */
    private fun preprocess(frame: DetectorFrame): FloatArray {
        val src = Bitmap.createBitmap(frame.argb, frame.width, frame.height, Bitmap.Config.ARGB_8888)
        val scale = min(inputSize.toFloat() / frame.width, inputSize.toFloat() / frame.height)
        val w = Math.round(frame.width * scale)
        val h = Math.round(frame.height * scale)
        val padX = (inputSize - frame.width * scale) / 2f
        val padY = (inputSize - frame.height * scale) / 2f
        val canvasBmp = Bitmap.createBitmap(inputSize, inputSize, Bitmap.Config.ARGB_8888)
        val c = Canvas(canvasBmp)
        c.drawColor(Color.rgb(114, 114, 114))
        val left = Math.round(padX - 0.1f)
        val top = Math.round(padY - 0.1f)
        c.drawBitmap(src, null, Rect(left, top, left + w, top + h), Paint(Paint.FILTER_BITMAP_FLAG))
        val px = IntArray(inputSize * inputSize)
        canvasBmp.getPixels(px, 0, inputSize, 0, 0, inputSize, inputSize)
        val plane = inputSize * inputSize
        val out = FloatArray(3 * plane)
        for (i in px.indices) {
            out[i] = ((px[i] shr 16) and 0xFF) / 255f
            out[plane + i] = ((px[i] shr 8) and 0xFF) / 255f
            out[2 * plane + i] = (px[i] and 0xFF) / 255f
        }
        src.recycle(); canvasBmp.recycle()
        return out
    }

    companion object {
        const val PRIMARY_ASSET = "models/tractor_detector.onnx"
        val PRIMARY_LABELS = listOf("tractor")
        const val PRIMARY_TRACTOR_CLASS_ID = 0

        const val LEGACY_ROLLBACK_ASSET = "models/tractor_best.onnx"
        val LEGACY_LABELS = listOf("haybale", "tractor")
        const val LEGACY_TRACTOR_CLASS_ID = 1
    }
}
