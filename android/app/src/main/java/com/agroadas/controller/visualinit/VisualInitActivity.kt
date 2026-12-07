package com.agroadas.controller.visualinit

import android.Manifest
import android.content.Context
import android.content.pm.PackageManager
import android.graphics.Bitmap
import android.graphics.Canvas
import android.graphics.Color
import android.graphics.Matrix
import android.graphics.Paint
import android.hardware.Sensor
import android.hardware.SensorEvent
import android.hardware.SensorEventListener
import android.hardware.SensorManager
import android.hardware.camera2.CameraCharacteristics
import android.hardware.camera2.CameraMetadata
import android.location.Location
import android.hardware.GeomagneticField
import android.os.Bundle
import android.os.Looper
import android.os.SystemClock
import android.text.InputType
import android.util.Size
import android.view.Gravity
import android.view.View
import android.widget.Button
import android.widget.EditText
import android.widget.FrameLayout
import android.widget.LinearLayout
import android.widget.TextView
import androidx.appcompat.app.AppCompatActivity
import androidx.camera.camera2.interop.Camera2CameraInfo
import androidx.camera.camera2.interop.ExperimentalCamera2Interop
import androidx.camera.core.Camera
import androidx.camera.core.CameraSelector
import androidx.camera.core.ImageAnalysis
import androidx.camera.core.ImageProxy
import androidx.camera.core.Preview
import androidx.camera.lifecycle.ProcessCameraProvider
import androidx.camera.view.PreviewView
import androidx.core.content.ContextCompat
import com.google.android.gms.location.LocationCallback
import com.google.android.gms.location.LocationRequest
import com.google.android.gms.location.LocationResult
import com.google.android.gms.location.LocationServices
import com.google.android.gms.location.Priority
import java.util.Locale
import java.util.concurrent.Executors
import kotlin.math.min

/**
 * Hand-off of a user-confirmed visual initial estimate from [VisualInitActivity] to the map.
 * The receiver must still pass it through [VisualInitSession.confirm], which re-checks validity.
 */
object VisualInitHandoff {
    @Volatile
    var pending: VisualInitResult? = null
}

/**
 * Experimental camera flow: live tractor detection + localization status + explicit user confirm.
 * It only produces a candidate initial position for the map. It never sends robot commands and
 * has no access to the TCP client.
 */
@OptIn(ExperimentalCamera2Interop::class)
class VisualInitActivity : AppCompatActivity(), SensorEventListener {

    private lateinit var previewView: PreviewView
    private lateinit var overlay: DetectionOverlayView
    private lateinit var tvStatus: TextView
    private lateinit var etHeight: EditText
    private lateinit var btnConfirm: Button

    private val analysisExecutor = Executors.newSingleThreadExecutor()
    private lateinit var geolocator: VisualGeolocator
    private val consistency = ObservationConsistency()
    private lateinit var detector: OnnxTractorDetector
    private lateinit var sensorManager: SensorManager
    private val fused by lazy { LocationServices.getFusedLocationProviderClient(this) }

    @Volatile private var lastOrientation: DeviceOrientationSample? = null
    @Volatile private var lastLocation: PhoneLocationSample? = null
    @Volatile private var lastLocationRaw: Location? = null
    @Volatile private var sensorAccuracy: Int = SensorManager.SENSOR_STATUS_UNRELIABLE
    @Volatile private var calibration: CameraCalibration? = null
    @Volatile private var calibrationNote: String = "Camera calibration not yet read"
    @Volatile private var lastResult: VisualInitResult? = null
    @Volatile private var lastResultAtMs: Long = 0L
    @Volatile private var cameraHeightM: Double? = null

    private val locationCallback = object : LocationCallback() {
        override fun onLocationResult(result: LocationResult) {
            val l = result.lastLocation ?: return
            lastLocationRaw = l
            lastLocation = PhoneLocationSample(
                l.latitude, l.longitude,
                if (l.hasAccuracy()) l.accuracy.toDouble() else null,
                l.elapsedRealtimeNanos / 1_000_000L
            )
        }
    }

    private val permissionLauncher = registerForActivityResult(
        androidx.activity.result.contract.ActivityResultContracts.RequestPermission()
    ) { granted ->
        if (granted) startCamera() else tvStatus.text = "Camera permission denied - visual initialization unavailable."
    }

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        detector = OnnxTractorDetector(this)
        geolocator = VisualGeolocator(VisualGeolocatorConfig(tractorClassId = detector.activeTractorClassId))
        sensorManager = getSystemService(Context.SENSOR_SERVICE) as SensorManager
        buildUi()
        if (!detector.isAvailable()) {
            tvStatus.text = "${detector.loadError ?: "Tractor detector model unavailable."}\nNo position can be proposed."
        }
        if (ContextCompat.checkSelfPermission(this, Manifest.permission.CAMERA) == PackageManager.PERMISSION_GRANTED) {
            startCamera()
        } else {
            permissionLauncher.launch(Manifest.permission.CAMERA)
        }
    }

    private fun buildUi() {
        val root = LinearLayout(this).apply { orientation = LinearLayout.VERTICAL; setBackgroundColor(Color.BLACK) }
        val frame = FrameLayout(this)
        previewView = PreviewView(this).apply { scaleType = PreviewView.ScaleType.FIT_CENTER }
        overlay = DetectionOverlayView(this)
        frame.addView(previewView, FrameLayout.LayoutParams(-1, -1))
        frame.addView(overlay, FrameLayout.LayoutParams(-1, -1))
        root.addView(frame, LinearLayout.LayoutParams(-1, 0, 1f))

        tvStatus = TextView(this).apply {
            setTextColor(Color.WHITE); textSize = 13f; setPadding(24, 12, 24, 12)
            text = "Starting..."
        }
        root.addView(tvStatus, LinearLayout.LayoutParams(-1, -2))

        etHeight = EditText(this).apply {
            hint = "Camera height above ground (m) - required"
            setHintTextColor(Color.GRAY); setTextColor(Color.WHITE)
            inputType = InputType.TYPE_CLASS_NUMBER or InputType.TYPE_NUMBER_FLAG_DECIMAL
            setOnFocusChangeListener { _, _ -> cameraHeightM = text.toString().toDoubleOrNull() }
            addTextChangedListener(object : android.text.TextWatcher {
                override fun afterTextChanged(s: android.text.Editable?) { cameraHeightM = s?.toString()?.toDoubleOrNull() }
                override fun beforeTextChanged(s: CharSequence?, a: Int, b: Int, c: Int) {}
                override fun onTextChanged(s: CharSequence?, a: Int, b: Int, c: Int) {}
            })
        }
        root.addView(etHeight, LinearLayout.LayoutParams(-1, -2).apply { setMargins(24, 0, 24, 0) })

        val row = LinearLayout(this).apply { orientation = LinearLayout.HORIZONTAL; gravity = Gravity.CENTER }
        btnConfirm = Button(this).apply {
            text = "Confirm initial position"; isEnabled = false
            setOnClickListener { confirm() }
        }
        val btnCancel = Button(this).apply { text = "Cancel"; setOnClickListener { finish() } }
        row.addView(btnConfirm, LinearLayout.LayoutParams(0, -2, 1f))
        row.addView(btnCancel, LinearLayout.LayoutParams(0, -2, 1f))
        root.addView(row, LinearLayout.LayoutParams(-1, -2))
        setContentView(root)
    }

    private fun confirm() {
        val r = lastResult
        val ageMs = if (lastResultAtMs > 0L) SystemClock.elapsedRealtime() - lastResultAtMs else Long.MAX_VALUE
        val uiState = VisualInitConfirmationEvaluator.evaluate(
            detectorAvailable = detector.isAvailable(),
            detectorLoadError = detector.loadError,
            result = r,
            consistencyReason = consistency.inconsistencyReason(),
            resultAgeMs = ageMs,
            maxConfirmFreshnessMs = CONFIRM_FRESHNESS_MS
        )
        if (!uiState.canConfirm || r == null) {
            btnConfirm.isEnabled = false
            tvStatus.text = "Cannot confirm: ${uiState.blockingReason ?: "no fresh valid estimate"}"
            return
        }
        VisualInitHandoff.pending = r
        setResult(RESULT_OK)
        finish() // closes the camera (lifecycle-bound use cases are unbound on destroy)
    }

    // ---- Sensors / location -----------------------------------------------------------------

    override fun onResume() {
        super.onResume()
        sensorManager.getDefaultSensor(Sensor.TYPE_ROTATION_VECTOR)?.let {
            sensorManager.registerListener(this, it, SensorManager.SENSOR_DELAY_GAME)
        } ?: run { tvStatus.text = "No rotation-vector sensor: orientation unavailable." }
        if (ContextCompat.checkSelfPermission(this, Manifest.permission.ACCESS_FINE_LOCATION) == PackageManager.PERMISSION_GRANTED) {
            val req = LocationRequest.Builder(Priority.PRIORITY_HIGH_ACCURACY, 1000L).setMinUpdateIntervalMillis(500L).build()
            try { fused.requestLocationUpdates(req, locationCallback, Looper.getMainLooper()) } catch (_: SecurityException) {}
        }
    }

    override fun onPause() {
        super.onPause()
        sensorManager.unregisterListener(this)
        fused.removeLocationUpdates(locationCallback)
    }

    override fun onDestroy() {
        analysisExecutor.shutdown()
        super.onDestroy()
    }

    override fun onAccuracyChanged(sensor: Sensor?, accuracy: Int) {
        sensorAccuracy = accuracy
    }

    override fun onSensorChanged(event: SensorEvent) {
        if (event.sensor.type != Sensor.TYPE_ROTATION_VECTOR) return
        val r = FloatArray(9)
        SensorManager.getRotationMatrixFromVector(r, event.values)
        val loc = lastLocationRaw
        val decl = loc?.let {
            GeomagneticField(it.latitude.toFloat(), it.longitude.toFloat(), if (it.hasAltitude()) it.altitude.toFloat() else 0f, System.currentTimeMillis()).declination.toDouble()
        }
        val headingAcc = if (event.values.size > 4 && event.values[4] >= 0f) event.values[4].toDouble() else null
        val timestampMs = SensorTimestampNormalizer.toElapsedRealtimeMs(
            eventTimestampNanos = event.timestamp,
            nowElapsedMs = SystemClock.elapsedRealtime()
        )
        lastOrientation = DeviceOrientationSample(
            Mat3(DoubleArray(9) { r[it].toDouble() }),
            timestampMs,
            if (event.accuracy >= 0) event.accuracy else sensorAccuracy,
            headingAcc,
            decl
        )
    }

    // ---- Camera ------------------------------------------------------------------------------

    private fun startCamera() {
        val future = ProcessCameraProvider.getInstance(this)
        future.addListener({
            val provider = future.get()
            val preview = Preview.Builder().build().also { it.setSurfaceProvider(previewView.surfaceProvider) }
            val analysis = ImageAnalysis.Builder()
                .setTargetResolution(Size(480, 640))
                .setBackpressureStrategy(ImageAnalysis.STRATEGY_KEEP_ONLY_LATEST)
                .setOutputImageFormat(ImageAnalysis.OUTPUT_IMAGE_FORMAT_RGBA_8888)
                .build()
            analysis.setAnalyzer(analysisExecutor) { image -> analyze(image) }
            provider.unbindAll()
            val camera = provider.bindToLifecycle(this, CameraSelector.DEFAULT_BACK_CAMERA, preview, analysis)
            readCharacteristics(camera)
        }, ContextCompat.getMainExecutor(this))
    }

    private fun readCharacteristics(camera: Camera) {
        val info = Camera2CameraInfo.from(camera.cameraInfo)
        pendingChars = PendingCharacteristics(
            info.getCameraCharacteristic(CameraCharacteristics.LENS_INTRINSIC_CALIBRATION),
            info.getCameraCharacteristic(CameraCharacteristics.SENSOR_INFO_ACTIVE_ARRAY_SIZE),
            info.getCameraCharacteristic(CameraCharacteristics.SENSOR_INFO_PHYSICAL_SIZE),
            info.getCameraCharacteristic(CameraCharacteristics.LENS_INFO_AVAILABLE_FOCAL_LENGTHS)?.firstOrNull(),
            info.getCameraCharacteristic(CameraCharacteristics.SENSOR_ORIENTATION) ?: 0,
            info.getCameraCharacteristic(CameraCharacteristics.LENS_FACING) == CameraMetadata.LENS_FACING_BACK
        )
    }

    private class PendingCharacteristics(
        val intrinsics: FloatArray?, val activeArray: android.graphics.Rect?, val physicalSize: android.util.SizeF?,
        val focalLengthMm: Float?, val sensorOrientation: Int, val backFacing: Boolean
    )

    @Volatile private var pendingChars: PendingCharacteristics? = null

    private fun analyze(image: ImageProxy) {
        try {
            // Snapshot frame timestamp and concurrent phone sensor state BEFORE running CPU ONNX
            // inference (~300-600 ms on mobile CPU). Reading lastOrientation after inference caused
            // negative orientation ages (e.g. -472 ms) because the rotation sensor kept advancing.
            val frameTimestampMs = SystemClock.elapsedRealtime()
            val locationAtFrame = lastLocation
            val orientationAtFrame = lastOrientation
            val heightAtFrame = cameraHeightM
            val w = image.width
            val h = image.height
            val pc = pendingChars
            if (pc != null && calibration == null) {
                val cal = if (pc.backFacing && pc.activeArray != null) {
                    CameraCalibration.fromCamera2(
                        pc.intrinsics, pc.activeArray.width(), pc.activeArray.height(), w, h,
                        pc.focalLengthMm, pc.physicalSize?.width, pc.physicalSize?.height, pc.sensorOrientation
                    )
                } else null
                calibration = cal
                calibrationNote = cal?.let { "Intrinsics: ${it.source}" }
                    ?: "Intrinsics unavailable or image crop differs from the sensor array"
            }
            if (!detector.isAvailable()) {
                val err = detector.loadError ?: "Tractor detector model unavailable."
                runOnUiThread {
                    overlay.setDetections(emptyList(), null, w, h, image.imageInfo.rotationDegrees, false)
                    btnConfirm.isEnabled = false
                    tvStatus.text = "Confirm blocked: $err\n$calibrationNote"
                }
                return
            }

            val rotation = image.imageInfo.rotationDegrees
            val nativeBmp = image.toBitmap()
            val uprightBmp = if (UprightFrameMapper.normalizeRotation(rotation) != 0) {
                val m = Matrix().apply { postRotate(rotation.toFloat()) }
                Bitmap.createBitmap(nativeBmp, 0, 0, w, h, m, true)
            } else {
                nativeBmp
            }
            val upW = uprightBmp.width
            val upH = uprightBmp.height
            val px = IntArray(upW * upH)
            uprightBmp.getPixels(px, 0, upW, 0, 0, upW, upH)
            if (uprightBmp !== nativeBmp) uprightBmp.recycle()
            nativeBmp.recycle()

            val uprightDets = detector.detect(DetectorFrame(upW, upH, px))
            val dets = uprightDets.map { d ->
                d.copy(box = UprightFrameMapper.uprightToNativeBox(d.box, w, h, rotation))
            }
            val result = geolocator.estimate(
                VisualInitInputs(
                    detections = dets,
                    imageTimestampMs = frameTimestampMs,
                    calibration = calibration,
                    phoneLocation = locationAtFrame,
                    orientation = orientationAtFrame,
                    cameraHeightM = heightAtFrame,
                    detectorName = detector.name
                )
            )
            consistency.add(result)
            lastResult = result
            lastResultAtMs = SystemClock.elapsedRealtime()
            runOnUiThread { render(result, dets, w, h, rotation) }
        } catch (t: Throwable) {
            runOnUiThread { tvStatus.text = "Analysis error: ${t.javaClass.simpleName}" }
        } finally {
            image.close()
        }
    }

    private fun render(r: VisualInitResult, dets: List<TractorDetection>, w: Int, h: Int, rotationDeg: Int) {
        overlay.setDetections(dets, r.detection, w, h, rotationDeg, r.confirmable)
        val uiState = VisualInitConfirmationEvaluator.evaluate(
            detectorAvailable = detector.isAvailable(),
            detectorLoadError = detector.loadError,
            result = r,
            consistencyReason = consistency.inconsistencyReason(),
            resultAgeMs = 0L,
            maxConfirmFreshnessMs = CONFIRM_FRESHNESS_MS
        )
        btnConfirm.isEnabled = uiState.canConfirm
        tvStatus.text = buildString {
            detector.lastInferenceError?.let { appendLine(it) }
            if (uiState.canConfirm) {
                appendLine("Ready to confirm initial position (Pi connection not required)")
            } else {
                appendLine("Confirm blocked: ${uiState.blockingReason}")
            }
            val latStr = detector.lastInferenceMs?.let { "%.0f ms (%s)".format(Locale.US, it, detector.executionProvider) } ?: "n/a"
            appendLine("$calibrationNote | Inference: $latStr")
            r.detection?.let { appendLine("Detector score %.2f (NOT position confidence) - %s".format(Locale.US, it.confidence, r.detectorName)) }
            r.gpsAccuracyM?.let { append("GPS ±%.1f m (age %d ms) ".format(Locale.US, it, r.gpsAgeMs ?: -1)) }
            r.orientationSensorAccuracy?.let { append("| compass acc %d/3 (age %d ms)".format(Locale.US, it, r.orientationAgeMs ?: -1)) }
            appendLine()
            if (r.confirmable) {
                appendLine("Range %.1f m, bearing %.0f° true  (sensitivity: %.1f m/° tilt, %.1f m/° heading)".format(
                    Locale.US, r.rangeM, r.bearingTrueDeg, r.rangeSensitivityMPerDeg, r.lateralSensitivityMPerDeg))
                appendLine("Lat %.6f  Lon %.6f".format(Locale.US, r.latitudeDeg, r.longitudeDeg))
                r.warnings.forEach { appendLine("• $it") }
            } else if (cameraHeightM == null) {
                appendLine("Enter the camera height above ground (0.3–3.0 m) to enable ranging.")
            }
        }
    }

    companion object {
        private const val CONFIRM_FRESHNESS_MS = 3_000L
    }
}

/** Draws detector boxes over the FIT_CENTER preview. Boxes arrive in native-buffer pixels. */
class DetectionOverlayView(context: Context) : View(context) {
    private var dets: List<TractorDetection> = emptyList()
    private var selected: TractorDetection? = null
    private var bufW = 0
    private var bufH = 0
    private var rot = 90
    private var valid = false
    private val paint = Paint().apply { style = Paint.Style.STROKE; strokeWidth = 5f }
    private val text = Paint().apply { color = Color.WHITE; textSize = 32f }

    fun setDetections(d: List<TractorDetection>, sel: TractorDetection?, w: Int, h: Int, rotationDeg: Int, ok: Boolean) {
        dets = d; selected = sel; bufW = w; bufH = h; rot = rotationDeg; valid = ok
        invalidate()
    }

    override fun onDraw(canvas: Canvas) {
        if (bufW == 0) return
        val upW = if (rot % 180 == 0) bufW else bufH
        val upH = if (rot % 180 == 0) bufH else bufW
        val scale = min(width.toFloat() / upW, height.toFloat() / upH)
        val offX = (width - upW * scale) / 2f
        val offY = (height - upH * scale) / 2f
        fun map(u: Double, v: Double): Pair<Float, Float> {
            // native buffer pixel -> upright pixel (clockwise rotation by rot)
            val (x, y) = when (rot) {
                90 -> Pair(bufH - v, u)
                180 -> Pair(bufW - u, bufH - v)
                270 -> Pair(v, bufW - u)
                else -> Pair(u, v)
            }
            return Pair((offX + x * scale).toFloat(), (offY + y * scale).toFloat())
        }
        for (d in dets) {
            val (x1, y1) = map(d.box.left, d.box.top)
            val (x2, y2) = map(d.box.right, d.box.bottom)
            paint.color = when {
                d === selected && valid -> Color.GREEN
                d === selected -> Color.YELLOW
                else -> Color.GRAY
            }
            canvas.drawRect(min(x1, x2), min(y1, y2), maxOf(x1, x2), maxOf(y1, y2), paint)
            canvas.drawText("${d.label} %.2f".format(Locale.US, d.confidence), min(x1, x2), min(y1, y2) - 8f, text)
        }
    }
}
