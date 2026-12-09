package com.agroadas.controller.visualinit

import com.agroadas.controller.LocalizationTelemetry
import com.agroadas.controller.PreflightGate
import com.agroadas.controller.PreflightState
import com.agroadas.controller.TelemetrySnapshot
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test
import kotlin.math.abs
import kotlin.math.cos
import kotlin.math.sin
import kotlin.math.tan

class VisualGeolocatorTest {

    private val lat0 = 46.7712
    private val lon0 = 23.6236
    private val h = 1.5
    private val tractor = 1

    /** Device->world matrix for a back camera with given true... MAGNETIC azimuth, pitch-down and roll (degrees). */
    private fun worldFromDevice(azDeg: Double, pitchDownDeg: Double, rollDeg: Double = 0.0): Mat3 {
        val az = Math.toRadians(azDeg)
        val p = Math.toRadians(pitchDownDeg)
        val f = Vec3(sin(az) * cos(p), cos(az) * cos(p), -sin(p))
        var r = Vec3(cos(az), -sin(az), 0.0)
        var u = cross(Vec3(-f.x, -f.y, -f.z), r)
        val rl = Math.toRadians(rollDeg)
        val r2 = Vec3(r.x * cos(rl) + u.x * sin(rl), r.y * cos(rl) + u.y * sin(rl), r.z * cos(rl) + u.z * sin(rl))
        val u2 = Vec3(u.x * cos(rl) - r.x * sin(rl), u.y * cos(rl) - r.y * sin(rl), u.z * cos(rl) - r.z * sin(rl))
        r = r2; u = u2
        val z = Vec3(-f.x, -f.y, -f.z)
        return Mat3(doubleArrayOf(r.x, u.x, z.x, r.y, u.y, z.y, r.z, u.z, z.z))
    }

    private fun cross(a: Vec3, b: Vec3) =
        Vec3(a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x)

    private fun cal(sensorOri: Int = 90) = CameraCalibration(500.0, 500.0, 320.0, 240.0, 640, 480, sensorOri, CalibrationSource.LENS_INTRINSIC_CALIBRATION)

    /** Independent forward projection: world point (E,N,U relative to camera, true-north ENU) -> native pixel. */
    private fun project(e: Double, n: Double, up: Double, rot: Mat3, declDeg: Double, c: CameraCalibration): Pair<Double, Double> {
        val d = Math.toRadians(declDeg)
        // true ENU -> magnetic world (inverse of declination rotation)
        val wx = e * cos(d) - n * sin(d)
        val wy = e * sin(d) + n * cos(d)
        val m = rot.m
        val dx = m[0] * wx + m[3] * wy + m[6] * up
        val dy = m[1] * wx + m[4] * wy + m[7] * up
        val dz = m[2] * wx + m[5] * wy + m[8] * up
        val ux = dx; val uy = -dy; val uz = -dz
        val t = Math.toRadians(c.sensorOrientationDeg.toDouble())
        val cs = Math.round(cos(t)).toDouble(); val sn = Math.round(sin(t)).toDouble()
        // native = inverse (counter-clockwise) rotation of upright
        val nx = ux * cs + uy * sn
        val ny = -ux * sn + uy * cs
        if (uz <= 0.0) return Pair(Double.NaN, Double.NaN) // behind the camera
        return Pair(c.fx * nx / uz + c.cx, c.fy * ny / uz + c.cy)
    }

    private fun boxAround(u: Double, v: Double, c: CameraCalibration, size: Double = 40.0): PixelBox {
        // Build a box whose upright-bottom-centre is exactly (u, v) for the given sensor orientation.
        return when (c.sensorOrientationDeg) {
            0 -> PixelBox(u - size, v - size, u + size, v)
            90 -> PixelBox(u - size, v - size, u, v + size)
            180 -> PixelBox(u - size, v, u + size, v + size)
            else -> PixelBox(u, v - size, u + size, v + size)
        }
    }

    private fun inputs(
        c: CameraCalibration? = cal(),
        rot: Mat3 = worldFromDevice(0.0, 25.0),
        decl: Double? = 0.0,
        box: PixelBox? = null,
        conf: Double = 0.8,
        cls: Int = tractor,
        loc: PhoneLocationSample? = PhoneLocationSample(lat0, lon0, 4.0, 1000),
        oriTs: Long = 1000,
        oriAcc: Int = 3,
        headAcc: Double? = Math.toRadians(5.0),
        height: Double? = h,
        imageTs: Long = 1100,
        detections: List<TractorDetection>? = null
    ): VisualInitInputs {
        val b = box ?: boxAround(c?.cx ?: 320.0, c?.cy ?: 240.0, c ?: cal())
        return VisualInitInputs(
            detections = detections ?: listOf(TractorDetection(b, conf, cls, "tractor")),
            imageTimestampMs = imageTs,
            calibration = c,
            phoneLocation = loc,
            orientation = DeviceOrientationSample(rot, oriTs, oriAcc, headAcc, decl),
            cameraHeightM = height,
            detectorName = "test"
        )
    }

    private val geolocator = VisualGeolocator()

    // ---- Coordinate transformations ------------------------------------------------------

    @Test
    fun cameraToDeviceAxes() {
        // Upright camera: right=x, down=-y_dev, forward=-z_dev
        val d0 = CameraFrames.nativeBackCameraToDevice(Vec3(1.0, 0.0, 0.0), 0)
        assertEquals(1.0, d0.x, 1e-12); assertEquals(0.0, d0.y, 1e-12); assertEquals(0.0, d0.z, 1e-12)
        val down = CameraFrames.nativeBackCameraToDevice(Vec3(0.0, 1.0, 0.0), 0)
        assertEquals(-1.0, down.y, 1e-12)
        val fwd = CameraFrames.nativeBackCameraToDevice(Vec3(0.0, 0.0, 1.0), 0)
        assertEquals(-1.0, fwd.z, 1e-12)
        // Sensor orientation 90 (typical phone): native image "right" points toward the bottom of the phone (-y_dev)
        val r90 = CameraFrames.nativeBackCameraToDevice(Vec3(1.0, 0.0, 0.0), 90)
        assertEquals(0.0, r90.x, 1e-12); assertEquals(-1.0, r90.y, 1e-12)
        // ... and native "down" points toward the phone's left (-x_dev)
        val d90 = CameraFrames.nativeBackCameraToDevice(Vec3(0.0, 1.0, 0.0), 90)
        assertEquals(-1.0, d90.x, 1e-12); assertEquals(0.0, d90.y, 1e-12)
        // 180 negates both image axes; 270 is the inverse of 90
        val r180 = CameraFrames.nativeToUpright(Vec3(1.0, 2.0, 3.0), 180)
        assertEquals(-1.0, r180.x, 1e-12); assertEquals(-2.0, r180.y, 1e-12)
        val r270 = CameraFrames.nativeToUpright(CameraFrames.nativeToUpright(Vec3(0.3, 0.7, 1.0), 90), 270)
        assertEquals(0.3, r270.x, 1e-12); assertEquals(0.7, r270.y, 1e-12)
    }

    @Test
    fun deviceToEnuPortraitPhoneFacingNorthLevelAndEast() {
        // Upright phone facing magnetic north: camera forward (-z_dev) must be +N.
        val facingNorth = worldFromDevice(0.0, 0.0)
        val fwd = facingNorth * Vec3(0.0, 0.0, -1.0)
        assertEquals(0.0, fwd.x, 1e-12); assertEquals(1.0, fwd.y, 1e-12)
        val east = worldFromDevice(90.0, 0.0) * Vec3(0.0, 0.0, -1.0)
        assertEquals(1.0, east.x, 1e-12); assertEquals(0.0, east.y, 1e-9)
        assertTrue(facingNorth.isRotation())
    }

    @Test
    fun declinationRotatesMagneticToTrueNorth() {
        // Magnetic north is 10 deg east of true north: a ray along magnetic north has true azimuth 10 deg.
        val v = CameraFrames.worldToEnu(Vec3(0.0, 1.0, 0.0), 10.0)
        assertEquals(sin(Math.toRadians(10.0)), v.x, 1e-12)
        assertEquals(cos(Math.toRadians(10.0)), v.y, 1e-12)
    }

    @Test
    fun enuGeoRoundTripAndKnownDistances() {
        val (lat, lon) = GeoEnu.enuToGeo(lat0, lon0, 30.0, -40.0)
        val (e, n) = GeoEnu.geoToEnu(lat0, lon0, lat, lon)
        assertEquals(30.0, e, 1e-6); assertEquals(-40.0, n, 1e-6)
        assertEquals(50.0, GeoEnu.haversineM(lat0, lon0, lat, lon), 0.05)
        // 1 deg latitude ~ 111.2 km; north offset must raise latitude, east offset raise longitude
        val (la, lo) = GeoEnu.enuToGeo(0.0, 0.0, 0.0, 111_000.0)
        assertTrue(la > 0.99 && la < 1.01 && abs(lo) < 1e-12)
        val (_, lo2) = GeoEnu.enuToGeo(lat0, lon0, 100.0, 0.0)
        assertTrue(lo2 > lon0)
    }

    // ---- Synthetic end-to-end geometry -----------------------------------------------------

    @Test
    fun centrePixelRangeEqualsHeightOverTanDepression() {
        val r = geolocator.estimate(inputs(rot = worldFromDevice(0.0, 25.0)))
        assertEquals(VisualInitStatus.VALID_EXPERIMENTAL, r.status)
        assertEquals(h / tan(Math.toRadians(25.0)), r.rangeM!!, 1e-9)
        assertEquals(0.0, r.bearingTrueDeg!!, 1e-6)
        // due north: longitude unchanged, latitude greater
        assertEquals(lon0, r.longitudeDeg!!, 1e-9)
        assertTrue(r.latitudeDeg!! > lat0)
        assertEquals(r.rangeM!!, GeoEnu.haversineM(lat0, lon0, r.latitudeDeg!!, r.longitudeDeg!!), 0.01)
    }

    @Test
    fun recoversKnownGroundPointForAllSensorOrientationsAzimuthsAndRoll() {
        var tested = 0
        for (so in intArrayOf(0, 90, 180, 270)) {
            for (az in doubleArrayOf(0.0, 37.0, 90.0, 200.0, 315.0)) {
                for (roll in doubleArrayOf(0.0, 12.0)) {
                    for (decl in doubleArrayOf(0.0, 6.5, -4.0)) {
                        val c = cal(so)
                        val rot = worldFromDevice(az, 20.0, roll)
                        // true-north ground point 12 m away at true bearing 30 deg
                        val e = 12.0 * sin(Math.toRadians(30.0)); val n = 12.0 * cos(Math.toRadians(30.0))
                        val (u, v) = project(e, n, -h, rot, decl, c)
                        if (u.isNaN()) continue
                        val box = boxAround(u, v, c)
                        if (box.left < 0 || box.top < 0 || box.right > 640 || box.bottom > 480) continue // outside this synthetic FOV
                        val r = geolocator.estimate(inputs(c = c, rot = rot, decl = decl, box = box))
                        assertEquals("so=$so az=$az roll=$roll decl=$decl ${r.reason}", VisualInitStatus.VALID_EXPERIMENTAL, r.status)
                        val (re, rn) = GeoEnu.geoToEnu(lat0, lon0, r.latitudeDeg!!, r.longitudeDeg!!)
                        assertEquals("E so=$so az=$az", e, re, 1e-3)
                        assertEquals("N so=$so az=$az", n, rn, 1e-3)
                        tested++
                    }
                }
            }
        }
        assertTrue("too few in-FOV synthetic cases: $tested", tested >= 20)
    }

    @Test
    fun imageRotationHandlingIsConsistentAcrossSensorOrientations() {
        // The same physical scene viewed via different sensor mountings must give the same answer.
        val e = -5.0; val n = 9.0
        var first: Pair<Double, Double>? = null
        for (so in intArrayOf(0, 90, 180, 270)) {
            val c = cal(so)
            // pose where the phone physically points at the same direction (az 340, pitch 25)
            val rot = worldFromDevice(340.0, 25.0)
            val (u, v) = project(e, n, -h, rot, 0.0, c)
            val r = geolocator.estimate(inputs(c = c, rot = rot, box = boxAround(u, v, c)))
            assertTrue("so=$so ${r.reason}", r.confirmable)
            val en = GeoEnu.geoToEnu(lat0, lon0, r.latitudeDeg!!, r.longitudeDeg!!)
            if (first == null) first = en else {
                assertEquals(first.first, en.first, 0.5); assertEquals(first.second, en.second, 0.5)
            }
        }
    }

    @Test
    fun boundingBoxWidthDoesNotAffectRange() {
        val a = geolocator.estimate(inputs(box = boxAround(320.0, 240.0, cal(), 20.0)))
        val b = geolocator.estimate(inputs(box = boxAround(320.0, 240.0, cal(), 100.0)))
        assertEquals(a.rangeM!!, b.rangeM!!, 1e-9)
    }

    @Test
    fun sensitivityMatchesNumericalDerivative() {
        val r = geolocator.estimate(inputs(rot = worldFromDevice(0.0, 25.0)))
        val dr = h / tan(Math.toRadians(24.0)) - h / tan(Math.toRadians(26.0))
        assertEquals(dr / 2.0, r.rangeSensitivityMPerDeg!!, 0.1)
    }

    // ---- Rejections ----------------------------------------------------------------------

    @Test
    fun noDetectionStatuses() {
        assertEquals(VisualInitStatus.NO_DETECTION, geolocator.estimate(inputs(detections = emptyList())).status)
        assertEquals(VisualInitStatus.NO_DETECTION, geolocator.estimate(inputs(cls = 0)).status) // haybale only
        assertEquals(VisualInitStatus.NO_DETECTION, geolocator.estimate(inputs(conf = 0.2)).status)
    }

    @Test
    fun rejectsMissingOrInvalidCalibration() {
        assertEquals(VisualInitStatus.INSUFFICIENT_CALIBRATION, geolocator.estimate(inputs(c = null).copy(calibration = null)).status)
        val bad = cal().copy(fx = 0.0)
        assertEquals(VisualInitStatus.INSUFFICIENT_CALIBRATION, geolocator.estimate(inputs(c = bad)).status)
        assertEquals(VisualInitStatus.INSUFFICIENT_CALIBRATION, geolocator.estimate(inputs(c = cal().copy(sensorOrientationDeg = 45))).status)
        assertEquals(VisualInitStatus.INSUFFICIENT_CALIBRATION, geolocator.estimate(inputs(height = null)).status)
        assertEquals(VisualInitStatus.INSUFFICIENT_CALIBRATION, geolocator.estimate(inputs(height = 12.0)).status)
    }

    @Test
    fun rejectsMissingInvalidOrStaleGps() {
        assertEquals(VisualInitStatus.GPS_INVALID, geolocator.estimate(inputs(loc = null)).status)
        assertEquals(VisualInitStatus.GPS_INVALID, geolocator.estimate(inputs(loc = PhoneLocationSample(Double.NaN, lon0, 3.0, 1000))).status)
        assertEquals(VisualInitStatus.GPS_INVALID, geolocator.estimate(inputs(loc = PhoneLocationSample(95.0, lon0, 3.0, 1000))).status)
        assertEquals(VisualInitStatus.GPS_INVALID, geolocator.estimate(inputs(loc = PhoneLocationSample(lat0, lon0, null, 1000))).status)
        assertEquals(VisualInitStatus.GPS_INVALID, geolocator.estimate(inputs(loc = PhoneLocationSample(lat0, lon0, 40.0, 1000))).status)
        assertEquals(VisualInitStatus.GPS_STALE, geolocator.estimate(inputs(loc = PhoneLocationSample(lat0, lon0, 3.0, 1000), imageTs = 30_000)).status)
    }

    @Test
    fun rejectsStaleOrUnreliableOrientation() {
        assertEquals(VisualInitStatus.ORIENTATION_UNRELIABLE, geolocator.estimate(inputs(oriTs = 100, imageTs = 2000, loc = PhoneLocationSample(lat0, lon0, 3.0, 1900))).status)
        assertEquals(VisualInitStatus.ORIENTATION_UNRELIABLE, geolocator.estimate(inputs(oriAcc = 1)).status)
        assertEquals(VisualInitStatus.ORIENTATION_UNRELIABLE, geolocator.estimate(inputs(headAcc = Math.toRadians(40.0))).status)
        assertEquals(VisualInitStatus.ORIENTATION_UNRELIABLE, geolocator.estimate(inputs(decl = null)).status)
        assertEquals(VisualInitStatus.ORIENTATION_UNRELIABLE, geolocator.estimate(inputs(rot = Mat3(DoubleArray(9) { 0.5 }))).status)
        assertEquals(VisualInitStatus.ORIENTATION_UNRELIABLE, geolocator.estimate(inputs(oriTs = 5000, imageTs = 1100)).status) // timestamp from the future
    }

    @Test
    fun noRangeWhenRayAtOrAboveHorizonTooFarOrBottomClipped() {
        // Camera level: centre ray is the horizon -> no ground intersection.
        val level = geolocator.estimate(inputs(rot = worldFromDevice(0.0, 0.0)))
        assertEquals(VisualInitStatus.DETECTION_NO_RANGE, level.status)
        assertNull(level.rangeM); assertNull(level.latitudeDeg)
        // Camera pitched up
        assertEquals(VisualInitStatus.DETECTION_NO_RANGE, geolocator.estimate(inputs(rot = worldFromDevice(0.0, -10.0))).status)
        // Depression 3.5 deg at h=3 m -> ~49 m: beyond the 40 m validated limit
        val far = geolocator.estimate(inputs(rot = worldFromDevice(0.0, 3.5), height = 3.0))
        assertEquals(VisualInitStatus.DETECTION_NO_RANGE, far.status)
        assertFalse(far.confirmable)
        // Box touching the lower edge (upright bottom == native right for sensor orientation 90)
        val clipped = geolocator.estimate(inputs(box = PixelBox(300.0, 100.0, 640.0, 300.0)))
        assertEquals(VisualInitStatus.DETECTION_NO_RANGE, clipped.status)
        // Degenerate box
        assertEquals(VisualInitStatus.DETECTION_NO_RANGE, geolocator.estimate(inputs(box = PixelBox(10.0, 10.0, 10.0, 10.0))).status)
    }

    @Test
    fun rejectedResultsNeverCarryAPositionOrConfirmation() {
        val rejected = listOf(
            inputs(detections = emptyList()), inputs(loc = null), inputs(oriAcc = 0),
            inputs(c = null), inputs(rot = worldFromDevice(0.0, 0.0))
        ).map { geolocator.estimate(it) }
        for (r in rejected) {
            assertNull(r.latitudeDeg); assertNull(r.longitudeDeg)
            assertFalse(r.confirmable)
            assertTrue(r.reason.isNotBlank())
        }
    }

    @Test
    fun resultKeepsDetectionGpsAndOrientationQuality() {
        val r = geolocator.estimate(inputs())
        assertEquals(0.8, r.detection!!.confidence, 1e-12)
        assertEquals(4.0, r.gpsAccuracyM!!, 1e-12)
        assertEquals(100L, r.gpsAgeMs); assertEquals(100L, r.orientationAgeMs)
        assertEquals(3, r.orientationSensorAccuracy)
        assertEquals(5.0, r.headingAccuracyDeg!!, 1e-9)
        assertEquals(CalibrationSource.LENS_INTRINSIC_CALIBRATION, r.calibrationSource)
        assertTrue(r.warnings.isNotEmpty())
    }

    @Test
    fun camera2CalibrationRescalesAndRejectsCrop() {
        val c = CameraCalibration.fromCamera2(floatArrayOf(3000f, 3000f, 2000f, 1500f, 0f), 4000, 3000, 640, 480, null, null, null, 90)!!
        assertEquals(480.0, c.fx, 1e-9); assertEquals(320.0, c.cx, 1e-9); assertEquals(240.0, c.cy, 1e-9)
        // 16:9 buffer from a 4:3 array is a crop: intrinsics cannot be rescaled safely
        assertNull(CameraCalibration.fromCamera2(floatArrayOf(3000f, 3000f, 2000f, 1500f, 0f), 4000, 3000, 1280, 720, null, null, null, 90))
        val fov = CameraCalibration.fromCamera2(null, 4000, 3000, 640, 480, 4.3f, 6.4f, 4.8f, 90)!!
        assertEquals(CalibrationSource.FOV_APPROXIMATION, fov.source)
        assertEquals(4.3 / 6.4 * 640, fov.fx, 1e-4)
        assertNull(CameraCalibration.fromCamera2(null, 4000, 3000, 640, 480, null, null, null, 90))
    }

    // ---- Decoder, consistency, session, safety ----------------------------------------------

    @Test
    fun yoloDecoderUndoesLetterboxAndAppliesNms() {
        val na = 3; val nc = 2
        val out = FloatArray((4 + nc) * na)
        fun set(a: Int, cx: Float, cy: Float, w: Float, h: Float, s0: Float, s1: Float) {
            out[a] = cx; out[na + a] = cy; out[2 * na + a] = w; out[3 * na + a] = h; out[4 * na + a] = s0; out[5 * na + a] = s1
        }
        // image 1280x720 -> scale 0.5, input 640: pad y = (640-360)/2 = 140
        set(0, 320f, 320f, 100f, 80f, 0.1f, 0.9f)      // centre of image
        set(1, 322f, 322f, 100f, 80f, 0.1f, 0.8f)      // duplicate, removed by NMS
        set(2, 50f, 50f, 20f, 20f, 0.1f, 0.1f)         // below threshold
        val d = YoloDecoder.decode(out, nc, na, 640, 1280, 720, listOf("haybale", "tractor"))
        assertEquals(1, d.size)
        assertEquals(1, d[0].classId); assertEquals("tractor", d[0].label)
        assertEquals(540.0, d[0].box.left, 1e-3); assertEquals(740.0, d[0].box.right, 1e-3)
        assertEquals(280.0, d[0].box.top, 1e-3); assertEquals(440.0, d[0].box.bottom, 1e-3)
    }

    @Test
    fun consistencyRequiresSeveralAgreeingValidFrames() {
        val oc = ObservationConsistency()
        val ok = geolocator.estimate(inputs())
        assertNotNull(oc.inconsistencyReason())
        repeat(3) { oc.add(ok) }
        assertNull(oc.inconsistencyReason())
        oc.add(geolocator.estimate(inputs(rot = worldFromDevice(90.0, 25.0)))) // different bearing, ~3 m away
        assertNotNull(oc.inconsistencyReason())
        oc.reset()
        repeat(5) { oc.add(geolocator.estimate(inputs(detections = emptyList()))) }
        assertNotNull(oc.inconsistencyReason())
    }

    private fun telemetry(state: String = "IDLE", x: Float = 0f, y: Float = 0f, loc: LocalizationTelemetry = LocalizationTelemetry(), stop: Boolean = false) =
        TelemetrySnapshot(
            connected = true, backendLabel = "TCP", task = "NONE", state = state, x = x, y = y, yawRad = 0f,
            scaleMode = "METRIC", batteryPercent = 80f, batteryValid = true, stopLatched = stop, faultActive = false,
            faultCode = "NONE", stopSource = "NONE", progressPercent = 0f, mappedBoundaries = emptyList(),
            obstacles = emptyList(), plannedRoute = emptyList(), completedWaypoints = 0, localization = loc
        )

    @Test
    fun sessionConfirmsOnlyValidEstimatesAndGoesStaleAfterMotionOrTime() {
        val s = VisualInitSession()
        assertEquals(InitialPositionValidity.NONE, s.validity(0, null))
        assertFalse(s.confirm(geolocator.estimate(inputs(detections = emptyList())), 1000, telemetry()))
        assertNull(s.confirmed)
        assertTrue(s.confirm(geolocator.estimate(inputs()), 1000, telemetry(x = 1f, y = 1f)))
        assertEquals(InitialPositionValidity.CONFIRMED_INITIAL, s.validity(2000, telemetry(x = 1f, y = 1.1f)))
        assertEquals(InitialPositionValidity.POTENTIALLY_STALE, s.validity(2000, telemetry(state = "ACTIVE", x = 1f, y = 1f)))
        assertEquals(InitialPositionValidity.POTENTIALLY_STALE, s.validity(2000, telemetry(x = 3f, y = 1f)))
        assertEquals(InitialPositionValidity.POTENTIALLY_STALE, s.validity(1000 + 6 * 60_000L, telemetry(x = 1f, y = 1f)))
    }

    @Test
    fun confirmedVisualInitDoesNotChangePreflightOrBypassStopLatch() {
        val s = VisualInitSession()
        assertTrue(s.confirm(geolocator.estimate(inputs()), 1000, telemetry()))
        val area = listOf(
            com.agroadas.controller.Point2D(0f, 0f), com.agroadas.controller.Point2D(10f, 0f),
            com.agroadas.controller.Point2D(10f, 10f), com.agroadas.controller.Point2D(0f, 10f)
        )
        // Robot reports no localization: preflight must still block, regardless of the visual init.
        val unknown = PreflightGate.evaluate(telemetry(loc = LocalizationTelemetry(status = "UNAVAILABLE")), area, "MOWING")
        assertEquals(PreflightState.ROBOT_POSITION_UNKNOWN, unknown.state)
        assertFalse(unknown.authorizedToStart)
        // STOP latch overrides everything.
        val stopped = PreflightGate.evaluate(telemetry(stop = true), area, "MOWING")
        assertEquals(PreflightState.STOP_LATCHED, stopped.state)
        assertFalse(stopped.authorizedToStart)
        // Same inputs without any visual init give identical gate outcomes (gate has no visual-init input).
        val fresh = PreflightGate.evaluate(telemetry(loc = LocalizationTelemetry(status = "UNAVAILABLE")), area, "MOWING")
        assertEquals(unknown.state, fresh.state)
    }

    @Test
    fun uprightFrameMapperRoundTripsAllRotations() {
        val bufW = 640
        val bufH = 480
        val uprightBox = PixelBox(100.0, 120.0, 260.0, 300.0)
        for (rot in intArrayOf(0, 90, 180, 270)) {
            val nativeBox = UprightFrameMapper.uprightToNativeBox(uprightBox, bufW, bufH, rot)
            val p1 = UprightFrameMapper.nativeToUprightPoint(nativeBox.left, nativeBox.top, bufW, bufH, rot)
            val p2 = UprightFrameMapper.nativeToUprightPoint(nativeBox.right, nativeBox.bottom, bufW, bufH, rot)
            val rtLeft = kotlin.math.min(p1.first, p2.first)
            val rtRight = kotlin.math.max(p1.first, p2.first)
            val rtTop = kotlin.math.min(p1.second, p2.second)
            val rtBottom = kotlin.math.max(p1.second, p2.second)
            assertEquals("rot=$rot left", uprightBox.left, rtLeft, 1e-6)
            assertEquals("rot=$rot right", uprightBox.right, rtRight, 1e-6)
            assertEquals("rot=$rot top", uprightBox.top, rtTop, 1e-6)
            assertEquals("rot=$rot bottom", uprightBox.bottom, rtBottom, 1e-6)
        }
    }

    @Test
    fun singleClassTractorDecoderAndGeolocatorWithClassIdZero() {
        val na = 2; val nc = 1
        val out = FloatArray((4 + nc) * na)
        // Anchor 0: high confidence tractor at center of 640x480 image (scale=1.0, padY=80)
        out[0] = 320f; out[na] = 320f; out[2 * na] = 120f; out[3 * na] = 100f; out[4 * na] = 0.88f
        // Anchor 1: below threshold
        out[1] = 100f; out[na + 1] = 100f; out[2 * na + 1] = 40f; out[3 * na + 1] = 40f; out[4 * na + 1] = 0.12f
        val dets = YoloDecoder.decode(out, nc, na, 640, 640, 480, listOf("tractor"))
        assertEquals(1, dets.size)
        assertEquals(0, dets[0].classId)
        assertEquals("tractor", dets[0].label)

        val singleClassGeo = VisualGeolocator(VisualGeolocatorConfig(tractorClassId = 0))
        val r = singleClassGeo.estimate(inputs(detections = dets))
        assertTrue("Single-class tractor (id=0) should produce valid estimate: ${r.reason}", r.confirmable)
    }

    @Test
    fun sensorTimestampNormalizerHandlesClockDomainsAndJitter() {
        assertEquals(10_040L, SensorTimestampNormalizer.toElapsedRealtimeMs(10_040_000_000L, nowElapsedMs = 10_000L))
        assertEquals(10_000L, SensorTimestampNormalizer.toElapsedRealtimeMs(1_700_000_000_000_000_000L, nowElapsedMs = 10_000L))
        assertEquals(10_000L, SensorTimestampNormalizer.toElapsedRealtimeMs(0L, nowElapsedMs = 10_000L))
    }

    @Test
    fun orientationAgeAllowsBoundedHardwareJitterButRejectsLargeNegativeSkew() {
        val jitterOk = geolocator.estimate(inputs(imageTs = 10_000L, oriTs = 10_050L, loc = PhoneLocationSample(lat0, lon0, 4.0, 9_500L)))
        assertTrue("Small sensor jitter should be accepted: ${jitterOk.reason}", jitterOk.confirmable)
        assertEquals(-50L, jitterOk.orientationAgeMs)

        val badNeg = geolocator.estimate(inputs(imageTs = 10_000L, oriTs = 10_472L, loc = PhoneLocationSample(lat0, lon0, 4.0, 9_500L)))
        assertEquals(VisualInitStatus.ORIENTATION_UNRELIABLE, badNeg.status)
        assertFalse(badNeg.confirmable)
    }

    @Test
    fun confirmationWorksWhilePiIsDisconnectedAndExposesBlockingReasons() {
        val ok = geolocator.estimate(inputs())
        assertTrue(ok.confirmable)

        val session = VisualInitSession()
        assertTrue(session.confirm(ok, nowMs = 2_000L, telemetry = null))
        assertEquals(InitialPositionValidity.CONFIRMED_INITIAL, session.validity(2_500L, telemetry = null))

        val disconnectedTelemetry = telemetry().copy(connected = false)
        assertTrue(session.confirm(ok, nowMs = 3_000L, telemetry = disconnectedTelemetry))
        assertEquals(InitialPositionValidity.CONFIRMED_INITIAL, session.validity(3_500L, disconnectedTelemetry))

        val missingModel = VisualInitConfirmationEvaluator.evaluate(false, "ONNX missing", ok, null, 0L)
        assertFalse(missingModel.canConfirm)
        assertTrue(missingModel.blockingReason!!.contains("ONNX missing"))

        val needFrames = VisualInitConfirmationEvaluator.evaluate(true, null, ok, "Need 3 valid frames (have 1)", 0L)
        assertFalse(needFrames.canConfirm)
        assertTrue(needFrames.blockingReason!!.contains("Need 3 valid frames"))

        val expired = VisualInitConfirmationEvaluator.evaluate(true, null, ok, null, 5_000L, maxConfirmFreshnessMs = 3_000L)
        assertFalse(expired.canConfirm)
        assertTrue(expired.blockingReason!!.contains("expired"))

        val ready = VisualInitConfirmationEvaluator.evaluate(true, null, ok, null, 200L, maxConfirmFreshnessMs = 3_000L)
        assertTrue(ready.canConfirm)
        assertNull(ready.blockingReason)
    }

    @Test
    fun tractorMarkerIsIndependentFromPhoneLocationAndHandlesInvalidStaleAndRepeatedUpdates() {
        val phoneLat = lat0
        val phoneLon = lon0
        val session = VisualInitSession(maxAgeMs = 60_000L, motionThresholdM = 0.5)
        val idleTelemetry = telemetry(state = "IDLE", x = 0.5f, y = 0.5f)

        // Initially unavailable -> no tractor marker shown
        val initial = TractorMarkerResolver.resolve(session, nowMs = 1_000L, telemetry = idleTelemetry)
        assertFalse(initial.visible)
        assertNull(initial.latitudeDeg)
        assertNull(initial.longitudeDeg)
        assertEquals("UNAVAILABLE", initial.statusLabel)

        // Detection without valid localization (e.g., missing GPS / horizon ray) must not create a marker
        val detNoGps = geolocator.estimate(inputs(loc = null))
        assertNotNull(detNoGps.detection)
        assertFalse(detNoGps.confirmable)
        assertFalse(session.confirm(detNoGps, nowMs = 1_500L, telemetry = idleTelemetry))
        assertFalse(TractorMarkerResolver.resolve(session, nowMs = 1_500L, telemetry = idleTelemetry).visible)

        val detNoRange = geolocator.estimate(inputs(rot = worldFromDevice(0.0, 0.0)))
        assertNotNull(detNoRange.detection)
        assertFalse(detNoRange.confirmable)
        assertFalse(session.confirm(detNoRange, nowMs = 1_600L, telemetry = idleTelemetry))
        assertFalse(TractorMarkerResolver.resolve(session, nowMs = 1_600L, telemetry = idleTelemetry).visible)

        // Valid geographic estimate makes tractor marker visible at a position distinct from phone GPS
        val firstEst = geolocator.estimate(inputs(rot = worldFromDevice(0.0, 25.0)))
        assertTrue(firstEst.confirmable)
        assertTrue(session.confirm(firstEst, nowMs = 2_000L, telemetry = idleTelemetry))
        val firstMarker = TractorMarkerResolver.resolve(session, nowMs = 2_500L, telemetry = idleTelemetry)
        assertTrue(firstMarker.visible)
        assertFalse(firstMarker.stale)
        assertEquals("ESTIMATED (USER-CONFIRMED)", firstMarker.statusLabel)
        assertEquals(firstEst.latitudeDeg!!, firstMarker.latitudeDeg!!, 1e-9)
        assertEquals(firstEst.longitudeDeg!!, firstMarker.longitudeDeg!!, 1e-9)
        // Phone and tractor have independent positions (tractor is north of phone, not at phone coords)
        assertTrue(GeoEnu.haversineM(phoneLat, phoneLon, firstMarker.latitudeDeg!!, firstMarker.longitudeDeg!!) > 2.0)

        // Stale estimate (time expired or robot active/moved) is clearly flagged as stale, not current
        val agedMarker = TractorMarkerResolver.resolve(session, nowMs = 70_000L, telemetry = idleTelemetry)
        assertTrue(agedMarker.visible)
        assertTrue(agedMarker.stale)
        assertEquals("STALE", agedMarker.statusLabel)
        assertTrue(agedMarker.title!!.contains("STALE"))

        val movedMarker = TractorMarkerResolver.resolve(session, nowMs = 3_000L, telemetry = telemetry(state = "IDLE", x = 2.0f, y = 0.5f))
        assertTrue(movedMarker.stale)
        assertEquals("STALE", movedMarker.statusLabel)

        // Repeated valid estimate updates the single tractor marker in-place and clears stale status
        val secondEst = geolocator.estimate(inputs(rot = worldFromDevice(90.0, 20.0)))
        assertTrue(secondEst.confirmable)
        assertTrue(session.confirm(secondEst, nowMs = 75_000L, telemetry = idleTelemetry))
        val updatedMarker = TractorMarkerResolver.resolve(session, nowMs = 75_500L, telemetry = idleTelemetry)
        assertTrue(updatedMarker.visible)
        assertFalse(updatedMarker.stale)
        assertEquals("ESTIMATED (USER-CONFIRMED)", updatedMarker.statusLabel)
        assertEquals(secondEst.latitudeDeg!!, updatedMarker.latitudeDeg!!, 1e-9)
        assertEquals(secondEst.longitudeDeg!!, updatedMarker.longitudeDeg!!, 1e-9)
        assertTrue(
            GeoEnu.haversineM(firstMarker.latitudeDeg!!, firstMarker.longitudeDeg!!, updatedMarker.latitudeDeg!!, updatedMarker.longitudeDeg!!) > 1.0
        )
    }
}
