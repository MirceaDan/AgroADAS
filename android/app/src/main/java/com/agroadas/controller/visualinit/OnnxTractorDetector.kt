package com.agroadas.controller.visualinit

import android.content.Context
import android.graphics.Bitmap
import android.graphics.Canvas
import android.graphics.Color
import android.graphics.Paint
import android.graphics.Rect
import ai.onnxruntime.OnnxTensor
import ai.onnxruntime.OrtEnvironment
import ai.onnxruntime.OrtSession
import java.nio.FloatBuffer
import kotlin.math.min

/**
 * ONNX Runtime implementation of [TractorDetector] for an Ultralytics YOLOv8/YOLO11 export.
 *
 * The model file is NOT bundled in the repository. Export it from models/tractor/best.pt
 * (scripts/inspect_tractor_detector.py --export-onnx, opset 12, imgsz 640) and copy it to
 * android/app/src/main/assets/models/tractor_best.onnx. Without the asset [isAvailable] is false.
 * The supplied weights have NOT been validated for ground-level tractor imagery
 * (see docs/research/AGROADAS_VISUAL_GEOLOCALIZATION.md, Sec. 3).
 */
class OnnxTractorDetector(
    context: Context,
    private val assetName: String = "models/tractor_best.onnx",
    private val labels: List<String> = listOf("haybale", "tractor"),
    private val inputSize: Int = 640
) : TractorDetector {
    override val name = "YOLO11n ONNX ($assetName)"
    private val env: OrtEnvironment? = runCatching { OrtEnvironment.getEnvironment() }.getOrNull()
    private val session: OrtSession? = runCatching {
        val bytes = context.assets.open(assetName).use { it.readBytes() }
        env?.createSession(bytes, OrtSession.SessionOptions())
    }.getOrNull()

    override fun isAvailable() = session != null

    override fun detect(frame: DetectorFrame): List<TractorDetection> {
        val s = session ?: return emptyList()
        val e = env ?: return emptyList()
        val input = preprocess(frame)
        OnnxTensor.createTensor(e, FloatBuffer.wrap(input), longArrayOf(1, 3, inputSize.toLong(), inputSize.toLong())).use { t ->
            s.run(mapOf(s.inputNames.first() to t)).use { out ->
                @Suppress("UNCHECKED_CAST")
                val raw = (out[0].value as Array<Array<FloatArray>>)[0] // [4 + nc][anchors]
                val numClasses = raw.size - 4
                val numAnchors = raw[0].size
                val flat = FloatArray(raw.size * numAnchors)
                for (r in raw.indices) System.arraycopy(raw[r], 0, flat, r * numAnchors, numAnchors)
                return YoloDecoder.decode(flat, numClasses, numAnchors, inputSize, frame.width, frame.height, labels)
            }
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
}
