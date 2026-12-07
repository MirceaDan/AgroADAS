package com.agroadas.controller.visualinit

import kotlin.math.PI
import kotlin.math.abs
import kotlin.math.atan2
import kotlin.math.cos
import kotlin.math.hypot
import kotlin.math.sin
import kotlin.math.sqrt
import kotlin.math.tan

/*
 * Experimental visual tractor geolocation: pure, Android-free geometry.
 *
 * Method: ground-plane back-projection of a ground-contact pixel (Han et al. 2026, Sec. 3.5,
 * Eqs. 14-18, generalised to a full 3-D attitude from the phone rotation vector) followed by the
 * ray -> local-frame -> geographic chain of Lee et al. 2022 (Sec. 2.3, Eqs. 1-6), with the local
 * frame being ENU instead of ECEF. See docs/research/AGROADAS_VISUAL_GEOLOCALIZATION.md.
 *
 * Frames (all right-handed):
 *  - Native sensor image : u right, v down (pixels, buffer as delivered by the camera).
 *  - Camera (native)     : x right, y down, z forward along the optical axis (OpenCV convention).
 *  - Upright camera      : native camera frame rotated clockwise by SENSOR_ORIENTATION about z.
 *  - Device (Android)    : x right, y toward top of the phone, z out of the screen. Back camera
 *                          looks along -z; its upright image has right=+x, down=-y.
 *  - World (Android)     : X east, Y MAGNETIC north, Z up (SensorManager rotation matrix;
 *                          v_world = R * v_device).
 *  - ENU (true north)    : world frame rotated about Z by the magnetic declination.
 */

data class Vec3(val x: Double, val y: Double, val z: Double) {
    fun norm() = sqrt(x * x + y * y + z * z)
}

/** Row-major 3x3 matrix. */
class Mat3(val m: DoubleArray) {
    init {
        require(m.size == 9) { "Mat3 needs 9 elements" }
    }

    operator fun times(v: Vec3) = Vec3(
        m[0] * v.x + m[1] * v.y + m[2] * v.z,
        m[3] * v.x + m[4] * v.y + m[5] * v.z,
        m[6] * v.x + m[7] * v.y + m[8] * v.z
    )

    fun isFinite() = m.all { it.isFinite() }

    /** Rotation matrices must be orthonormal; reject corrupt sensor data. */
    fun isRotation(tol: Double = 1e-3): Boolean {
        if (!isFinite()) return false
        for (i in 0..2) for (j in 0..2) {
            var dot = 0.0
            for (k in 0..2) dot += m[i * 3 + k] * m[j * 3 + k]
            if (abs(dot - if (i == j) 1.0 else 0.0) > tol) return false
        }
        val det = m[0] * (m[4] * m[8] - m[5] * m[7]) -
            m[1] * (m[3] * m[8] - m[5] * m[6]) +
            m[2] * (m[3] * m[7] - m[4] * m[6])
        return abs(det - 1.0) < tol
    }

    companion object {
        val IDENTITY = Mat3(doubleArrayOf(1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0))
    }
}

/** WGS84 local tangent-plane conversions (Han et al. 2026 Eqs. 22-25 with N=cos / E=sin corrected). */
object GeoEnu {
    private const val A = 6378137.0
    private const val E2 = 0.00669437999014

    private fun rLat(latRad: Double): Double {
        val s = sin(latRad)
        return A * (1 - E2) / Math.pow(1 - E2 * s * s, 1.5)
    }

    private fun rLon(latRad: Double): Double {
        val s = sin(latRad)
        return A / sqrt(1 - E2 * s * s)
    }

    /** Offsets in metres (east, north) from (lat0, lon0) -> (lat, lon) in degrees. */
    fun enuToGeo(lat0Deg: Double, lon0Deg: Double, eastM: Double, northM: Double): Pair<Double, Double> {
        val lat0 = Math.toRadians(lat0Deg)
        val dLat = northM / rLat(lat0)
        val dLon = eastM / (rLon(lat0) * cos(lat0))
        return Pair(lat0Deg + Math.toDegrees(dLat), lon0Deg + Math.toDegrees(dLon))
    }

    /** Inverse of [enuToGeo]; returns (east, north) metres of (lat, lon) relative to (lat0, lon0). */
    fun geoToEnu(lat0Deg: Double, lon0Deg: Double, latDeg: Double, lonDeg: Double): Pair<Double, Double> {
        val lat0 = Math.toRadians(lat0Deg)
        val n = Math.toRadians(latDeg - lat0Deg) * rLat(lat0)
        val e = Math.toRadians(lonDeg - lon0Deg) * rLon(lat0) * cos(lat0)
        return Pair(e, n)
    }

    /** Great-circle distance (haversine, Han et al. Eqs. 30-31) in metres. */
    fun haversineM(lat1: Double, lon1: Double, lat2: Double, lon2: Double): Double {
        val p1 = Math.toRadians(lat1)
        val p2 = Math.toRadians(lat2)
        val dp = p2 - p1
        val dl = Math.toRadians(lon2 - lon1)
        val a = sin(dp / 2).let { it * it } + cos(p1) * cos(p2) * sin(dl / 2).let { it * it }
        return 2 * 6371008.8 * atan2(sqrt(a), sqrt(1 - a))
    }
}

/** Image/camera frame helpers. */
object CameraFrames {
    /**
     * Rotates a vector from the native camera frame (x right, y down) into the upright camera
     * frame, i.e. the frame of the image after rotating it clockwise by [sensorOrientationDeg]
     * (Camera2 SENSOR_ORIENTATION). In y-down coordinates a clockwise rotation by theta is
     * x' = x cos - y sin, y' = x sin + y cos.
     */
    fun nativeToUpright(v: Vec3, sensorOrientationDeg: Int): Vec3 {
        val t = Math.toRadians(sensorOrientationDeg.toDouble())
        val c = Math.round(cos(t)).toDouble()
        val s = Math.round(sin(t)).toDouble()
        return Vec3(v.x * c - v.y * s, v.x * s + v.y * c, v.z)
    }

    /** Upright camera (x right, y down, z forward) -> Android device frame for a back camera. */
    fun uprightBackCameraToDevice(v: Vec3) = Vec3(v.x, -v.y, -v.z)

    fun nativeBackCameraToDevice(v: Vec3, sensorOrientationDeg: Int) =
        uprightBackCameraToDevice(nativeToUpright(v, sensorOrientationDeg))

    /** Applies the magnetic declination (east-positive) to turn magnetic-north world into true-north ENU. */
    fun worldToEnu(v: Vec3, declinationDeg: Double): Vec3 {
        val d = Math.toRadians(declinationDeg)
        return Vec3(
            v.x * cos(d) + v.y * sin(d),
            -v.x * sin(d) + v.y * cos(d),
            v.z
        )
    }
}

enum class CalibrationSource { LENS_INTRINSIC_CALIBRATION, FOV_APPROXIMATION, MANUAL }

/** Pinhole intrinsics in pixels of the native image buffer. Distortion is NOT modelled. */
data class CameraCalibration(
    val fx: Double,
    val fy: Double,
    val cx: Double,
    val cy: Double,
    val imageWidth: Int,
    val imageHeight: Int,
    val sensorOrientationDeg: Int,
    val source: CalibrationSource
) {
    /** Null if usable, otherwise the reason it is not. */
    fun invalidReason(): String? = when {
        !(fx.isFinite() && fy.isFinite() && cx.isFinite() && cy.isFinite()) -> "non-finite intrinsics"
        fx <= 0.0 || fy <= 0.0 -> "non-positive focal length"
        imageWidth <= 0 || imageHeight <= 0 -> "invalid image size"
        cx < 0 || cx > imageWidth || cy < 0 || cy > imageHeight -> "principal point outside image"
        sensorOrientationDeg !in intArrayOf(0, 90, 180, 270) -> "unsupported sensor orientation $sensorOrientationDeg"
        abs(fx / fy - 1.0) > 0.1 -> "implausible fx/fy ratio"
        else -> null
    }

    companion object {
        /**
         * Builds calibration from Camera2 metadata. [lensIntrinsics] is LENS_INTRINSIC_CALIBRATION
         * [fx, fy, cx, cy, s] in pixels of the active pixel array. It is only rescaled to the buffer
         * if the buffer has the same aspect ratio as the array (no crop); otherwise the principal
         * point would shift and null is returned. Falls back to a pure FOV model from the physical
         * focal length and sensor size when the intrinsics are missing.
         */
        fun fromCamera2(
            lensIntrinsics: FloatArray?,
            activeArrayWidth: Int,
            activeArrayHeight: Int,
            bufferWidth: Int,
            bufferHeight: Int,
            focalLengthMm: Float?,
            sensorWidthMm: Float?,
            sensorHeightMm: Float?,
            sensorOrientationDeg: Int
        ): CameraCalibration? {
            if (bufferWidth <= 0 || bufferHeight <= 0 || activeArrayWidth <= 0 || activeArrayHeight <= 0) return null
            val aspectArray = activeArrayWidth.toDouble() / activeArrayHeight
            val aspectBuf = bufferWidth.toDouble() / bufferHeight
            if (abs(aspectArray / aspectBuf - 1.0) > 0.01) return null
            val sx = bufferWidth.toDouble() / activeArrayWidth
            val sy = bufferHeight.toDouble() / activeArrayHeight
            if (lensIntrinsics != null && lensIntrinsics.size >= 4 && lensIntrinsics[0] > 0f && lensIntrinsics[1] > 0f) {
                return CameraCalibration(
                    lensIntrinsics[0] * sx, lensIntrinsics[1] * sy,
                    lensIntrinsics[2] * sx, lensIntrinsics[3] * sy,
                    bufferWidth, bufferHeight, sensorOrientationDeg, CalibrationSource.LENS_INTRINSIC_CALIBRATION
                )
            }
            if (focalLengthMm != null && sensorWidthMm != null && sensorHeightMm != null &&
                focalLengthMm > 0f && sensorWidthMm > 0f && sensorHeightMm > 0f
            ) {
                return CameraCalibration(
                    focalLengthMm / sensorWidthMm.toDouble() * bufferWidth,
                    focalLengthMm / sensorHeightMm.toDouble() * bufferHeight,
                    bufferWidth / 2.0, bufferHeight / 2.0,
                    bufferWidth, bufferHeight, sensorOrientationDeg, CalibrationSource.FOV_APPROXIMATION
                )
            }
            return null
        }
    }
}

/** Bounding box in native image pixels (origin top-left, v down). */
data class PixelBox(val left: Double, val top: Double, val right: Double, val bottom: Double) {
    val width get() = right - left
    val height get() = bottom - top
}

data class TractorDetection(
    val box: PixelBox,
    /** Detector class score. NOT a geographic confidence. */
    val confidence: Double,
    val classId: Int,
    val label: String
)

/** Replaceable detector runtime. Implementations must return boxes in native-buffer pixels. */
interface TractorDetector {
    val name: String
    fun isAvailable(): Boolean
    fun detect(frame: DetectorFrame): List<TractorDetection>
}

/** ARGB_8888 pixels of the native (un-rotated) camera buffer. */
class DetectorFrame(val width: Int, val height: Int, val argb: IntArray)

/** Phone fix. All timestamps are in the same monotonic ms clock (elapsedRealtime). */
data class PhoneLocationSample(
    val latitudeDeg: Double,
    val longitudeDeg: Double,
    val accuracyM: Double?,
    val timestampMs: Long
)

/**
 * Phone attitude from the Android rotation-vector sensor. [worldFromDevice] is the matrix R of
 * SensorManager.getRotationMatrixFromVector (v_world = R * v_device, world = East/MagneticNorth/Up).
 * [sensorAccuracy] is SensorManager.SENSOR_STATUS_ACCURACY_* (0..3). [headingAccuracyRad] is
 * event.values[4] when the sensor provides it.
 */
data class DeviceOrientationSample(
    val worldFromDevice: Mat3,
    val timestampMs: Long,
    val sensorAccuracy: Int,
    val headingAccuracyRad: Double?,
    val magneticDeclinationDeg: Double?
)

data class VisualInitInputs(
    val detections: List<TractorDetection>,
    val imageTimestampMs: Long,
    val calibration: CameraCalibration?,
    val phoneLocation: PhoneLocationSample?,
    val orientation: DeviceOrientationSample?,
    /** Height of the camera above the ground at the tractor's ground-contact level, metres. */
    val cameraHeightM: Double?,
    val detectorName: String = "unknown"
)

data class VisualGeolocatorConfig(
    val tractorClassId: Int = 1,
    val minDetectionConfidence: Double = 0.5,
    val maxGpsAccuracyM: Double = 15.0,
    val maxGpsAgeMs: Long = 10_000L,
    val maxOrientationAgeMs: Long = 500L,
    /** Small bounded tolerance for hardware sensor/camera pipeline delivery jitter. */
    val maxSensorFutureSkewMs: Long = 100L,
    val minOrientationSensorAccuracy: Int = 2,
    val maxHeadingAccuracyDeg: Double = 15.0,
    /** Rays closer to the horizon than this are not intersected with the ground (range blows up). */
    val minDepressionDeg: Double = 3.0,
    /** Han et al. 2026 only validated < 40 m; beyond that their MAPE is ~19%. */
    val maxRangeM: Double = 40.0,
    val minCameraHeightM: Double = 0.3,
    val maxCameraHeightM: Double = 3.0,
    val bottomEdgeMarginPx: Double = 3.0
)

enum class VisualInitStatus(val label: String) {
    NO_DETECTION("No tractor detected"),
    DETECTION_NO_RANGE("Detected, no reliable range"),
    GPS_INVALID("Phone GPS invalid"),
    GPS_STALE("Phone GPS stale"),
    ORIENTATION_UNRELIABLE("Orientation unreliable"),
    INSUFFICIENT_CALIBRATION("Insufficient calibration"),
    VALID_EXPERIMENTAL("Valid experimental estimate (unverified)")
}

data class VisualInitResult(
    val status: VisualInitStatus,
    val reason: String,
    val latitudeDeg: Double? = null,
    val longitudeDeg: Double? = null,
    val rangeM: Double? = null,
    val bearingTrueDeg: Double? = null,
    val detection: TractorDetection? = null,
    val detectorName: String = "unknown",
    val imageTimestampMs: Long = 0L,
    val gpsAccuracyM: Double? = null,
    val gpsAgeMs: Long? = null,
    val orientationSensorAccuracy: Int? = null,
    val headingAccuracyDeg: Double? = null,
    val orientationAgeMs: Long? = null,
    val calibrationSource: CalibrationSource? = null,
    val cameraHeightM: Double? = null,
    /** d(range)/d(camera tilt) in metres per degree. A sensitivity, NOT a statistical error. */
    val rangeSensitivityMPerDeg: Double? = null,
    /** Lateral displacement per degree of heading error, metres per degree. A sensitivity. */
    val lateralSensitivityMPerDeg: Double? = null,
    val warnings: List<String> = emptyList()
) {
    val confirmable: Boolean
        get() = status == VisualInitStatus.VALID_EXPERIMENTAL && latitudeDeg != null && longitudeDeg != null
}

/** Single-observation baseline. No state, no Android dependencies. */
class VisualGeolocator(private val config: VisualGeolocatorConfig = VisualGeolocatorConfig()) {

    fun estimate(inputs: VisualInitInputs): VisualInitResult {
        val loc = inputs.phoneLocation
        val ori = inputs.orientation
        val gpsAge = loc?.let { inputs.imageTimestampMs - it.timestampMs }
        val oriAge = ori?.let { inputs.imageTimestampMs - it.timestampMs }
        val base = VisualInitResult(
            status = VisualInitStatus.NO_DETECTION,
            reason = "",
            detectorName = inputs.detectorName,
            imageTimestampMs = inputs.imageTimestampMs,
            gpsAccuracyM = loc?.accuracyM,
            gpsAgeMs = gpsAge,
            orientationSensorAccuracy = ori?.sensorAccuracy,
            headingAccuracyDeg = ori?.headingAccuracyRad?.let { Math.toDegrees(it) },
            orientationAgeMs = oriAge,
            calibrationSource = inputs.calibration?.source,
            cameraHeightM = inputs.cameraHeightM
        )
        fun reject(status: VisualInitStatus, reason: String, det: TractorDetection? = null) =
            base.copy(status = status, reason = reason, detection = det)

        val candidates = inputs.detections.filter { it.classId == config.tractorClassId }
        val best = candidates.maxByOrNull { it.confidence }
            ?: return reject(VisualInitStatus.NO_DETECTION, "No tractor-class detection in frame")
        if (!best.confidence.isFinite() || best.confidence < config.minDetectionConfidence) {
            return reject(
                VisualInitStatus.NO_DETECTION,
                "Best tractor detection %.2f is below threshold %.2f".format(best.confidence, config.minDetectionConfidence)
            )
        }

        // --- Calibration -------------------------------------------------------------------
        val cal = inputs.calibration
            ?: return reject(VisualInitStatus.INSUFFICIENT_CALIBRATION, "Camera intrinsics unavailable", best)
        cal.invalidReason()?.let {
            return reject(VisualInitStatus.INSUFFICIENT_CALIBRATION, "Camera calibration invalid: $it", best)
        }
        val h = inputs.cameraHeightM
        if (h == null || !h.isFinite() || h < config.minCameraHeightM || h > config.maxCameraHeightM) {
            return reject(
                VisualInitStatus.INSUFFICIENT_CALIBRATION,
                "Camera height above ground missing or outside %.1f-%.1f m".format(config.minCameraHeightM, config.maxCameraHeightM),
                best
            )
        }

        // --- Phone GPS ---------------------------------------------------------------------
        if (loc == null || !loc.latitudeDeg.isFinite() || !loc.longitudeDeg.isFinite() ||
            abs(loc.latitudeDeg) > 90.0 || abs(loc.longitudeDeg) > 180.0
        ) {
            return reject(VisualInitStatus.GPS_INVALID, "No valid phone location", best)
        }
        if (loc.accuracyM == null || !loc.accuracyM.isFinite() || loc.accuracyM <= 0.0) {
            return reject(VisualInitStatus.GPS_INVALID, "Phone location has no accuracy estimate", best)
        }
        if (loc.accuracyM > config.maxGpsAccuracyM) {
            return reject(
                VisualInitStatus.GPS_INVALID,
                "Phone GPS accuracy %.1f m exceeds %.1f m".format(loc.accuracyM, config.maxGpsAccuracyM), best
            )
        }
        if (gpsAge!! < -config.maxSensorFutureSkewMs) {
            return reject(
                VisualInitStatus.GPS_STALE,
                "Phone GPS timestamp is ${-gpsAge} ms ahead of camera frame (max skew ${config.maxSensorFutureSkewMs} ms)",
                best
            )
        }
        if (gpsAge > config.maxGpsAgeMs) {
            return reject(VisualInitStatus.GPS_STALE, "Phone GPS fix is ${gpsAge} ms old (max ${config.maxGpsAgeMs} ms)", best)
        }

        // --- Orientation -------------------------------------------------------------------
        if (ori == null) return reject(VisualInitStatus.ORIENTATION_UNRELIABLE, "No orientation sample", best)
        if (!ori.worldFromDevice.isRotation()) {
            return reject(VisualInitStatus.ORIENTATION_UNRELIABLE, "Orientation matrix is not a valid rotation", best)
        }
        if (oriAge!! < -config.maxSensorFutureSkewMs) {
            return reject(
                VisualInitStatus.ORIENTATION_UNRELIABLE,
                "Orientation timestamp is ${-oriAge} ms ahead of camera frame (sensor/clock mismatch; max skew ${config.maxSensorFutureSkewMs} ms)",
                best
            )
        }
        if (oriAge > config.maxOrientationAgeMs) {
            return reject(VisualInitStatus.ORIENTATION_UNRELIABLE, "Orientation sample is ${oriAge} ms old (max ${config.maxOrientationAgeMs} ms)", best)
        }
        if (ori.sensorAccuracy < config.minOrientationSensorAccuracy) {
            return reject(VisualInitStatus.ORIENTATION_UNRELIABLE, "Compass/rotation-vector accuracy level ${ori.sensorAccuracy} is too low (calibrate by moving the phone in a figure 8)", best)
        }
        ori.headingAccuracyRad?.let {
            if (it.isFinite() && it >= 0.0 && Math.toDegrees(it) > config.maxHeadingAccuracyDeg) {
                return reject(VisualInitStatus.ORIENTATION_UNRELIABLE, "Heading accuracy %.1f deg exceeds %.1f deg".format(Math.toDegrees(it), config.maxHeadingAccuracyDeg), best)
            }
        }
        val decl = ori.magneticDeclinationDeg
        if (decl == null || !decl.isFinite()) {
            return reject(VisualInitStatus.ORIENTATION_UNRELIABLE, "Magnetic declination unavailable", best)
        }

        // --- Ground-contact pixel ----------------------------------------------------------
        val b = best.box
        if (!(b.left.isFinite() && b.right.isFinite() && b.top.isFinite() && b.bottom.isFinite()) ||
            b.width <= 1.0 || b.height <= 1.0 || b.left < -1 || b.top < -1 ||
            b.right > cal.imageWidth + 1 || b.bottom > cal.imageHeight + 1
        ) {
            return reject(VisualInitStatus.DETECTION_NO_RANGE, "Bounding box invalid for the image size", best)
        }
        // For the native buffer, "bottom of the tractor" depends on sensor rotation; check the
        // box side that maps to the bottom of the upright image.
        val clipped = when (cal.sensorOrientationDeg) {
            0 -> b.bottom >= cal.imageHeight - config.bottomEdgeMarginPx
            90 -> b.right >= cal.imageWidth - config.bottomEdgeMarginPx
            180 -> b.top <= config.bottomEdgeMarginPx
            else -> b.left <= config.bottomEdgeMarginPx
        }
        if (clipped) {
            return reject(VisualInitStatus.DETECTION_NO_RANGE, "Tractor touches the lower image edge; ground-contact point not visible", best)
        }
        val (u, v) = groundContactPixel(b, cal.sensorOrientationDeg)

        // --- Ray -> ENU --------------------------------------------------------------------
        val enu = pixelToEnuRay(u, v, cal, ori.worldFromDevice, decl)
        val horiz = hypot(enu.x, enu.y)
        val depression = Math.toDegrees(atan2(-enu.z, horiz))
        if (enu.z >= 0.0 || depression < config.minDepressionDeg) {
            return reject(
                VisualInitStatus.DETECTION_NO_RANGE,
                "Ground-contact ray depression %.1f deg is below %.1f deg (at/above horizon or camera tilt unfavourable)".format(depression, config.minDepressionDeg),
                best
            )
        }
        // Han et al. Eq. 17 reduces, for a level ground plane at height h below the camera, to
        // t = h / (-d_up); horizontal range = t * |d_horizontal| = h / tan(depression).
        val range = h / tan(Math.toRadians(depression))
        if (range > config.maxRangeM) {
            return reject(VisualInitStatus.DETECTION_NO_RANGE, "Range %.1f m exceeds validated limit %.1f m".format(range, config.maxRangeM), best)
        }
        val eastM = range * enu.x / horiz
        val northM = range * enu.y / horiz
        val (lat, lon) = GeoEnu.enuToGeo(loc.latitudeDeg, loc.longitudeDeg, eastM, northM)
        val bearing = (Math.toDegrees(atan2(enu.x, enu.y)) + 360.0) % 360.0
        val sinB = sin(Math.toRadians(depression))
        val warnings = buildList {
            if (cal.source != CalibrationSource.LENS_INTRINSIC_CALIBRATION) add("Intrinsics are approximate (${cal.source}); lens distortion not modelled")
            add("Position is the ground-contact point of the visible tractor body, not its centre")
            add("Assumes level ground at the tractor and camera height as entered")
        }
        return base.copy(
            status = VisualInitStatus.VALID_EXPERIMENTAL,
            reason = "Experimental estimate; not independently validated",
            latitudeDeg = lat,
            longitudeDeg = lon,
            rangeM = range,
            bearingTrueDeg = bearing,
            detection = best,
            rangeSensitivityMPerDeg = h / (sinB * sinB) * PI / 180.0,
            lateralSensitivityMPerDeg = range * PI / 180.0,
            warnings = warnings
        )
    }

    companion object {
        /**
         * Bottom-centre of the box as seen in the upright image, expressed in native-buffer pixels.
         * With sensor orientation S the native buffer is rotated clockwise by S to become upright,
         * so the upright "bottom" edge is: 0 -> bottom, 90 -> right, 180 -> top, 270 -> left.
         */
        fun groundContactPixel(b: PixelBox, sensorOrientationDeg: Int): Pair<Double, Double> {
            val midU = (b.left + b.right) / 2.0
            val midV = (b.top + b.bottom) / 2.0
            return when (sensorOrientationDeg) {
                0 -> Pair(midU, b.bottom)
                90 -> Pair(b.right, midV)
                180 -> Pair(midU, b.top)
                else -> Pair(b.left, midV)
            }
        }

        /** Native pixel -> unit viewing ray in true-north ENU (x east, y north, z up). */
        fun pixelToEnuRay(
            u: Double,
            v: Double,
            cal: CameraCalibration,
            worldFromDevice: Mat3,
            declinationDeg: Double
        ): Vec3 {
            val cam = Vec3((u - cal.cx) / cal.fx, (v - cal.cy) / cal.fy, 1.0)
            val dev = CameraFrames.nativeBackCameraToDevice(cam, cal.sensorOrientationDeg)
            val world = worldFromDevice * dev
            val enu = CameraFrames.worldToEnu(world, declinationDeg)
            val n = enu.norm()
            return Vec3(enu.x / n, enu.y / n, enu.z / n)
        }
    }
}
