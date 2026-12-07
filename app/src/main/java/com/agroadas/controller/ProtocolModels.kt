package com.agroadas.controller

import org.json.JSONArray
import org.json.JSONObject
import java.util.Base64

const val PROTOCOL_VERSION = "1.0"
const val DEFAULT_ROBOT_HOST = "192.168.4.1"
const val DEFAULT_ROBOT_PORT = 8765
const val HEARTBEAT_INTERVAL_MS = 500L
const val STALE_TELEMETRY_TIMEOUT_MS = 2000L

data class Point2D(val x: Float, val y: Float)

data class ObstacleDto(val x: Float, val y: Float, val radiusM: Float)

enum class CaptureStatus {
    IDLE,
    REQUEST_ACCEPTED,
    IN_PROGRESS,
    CAPTURE_SUCCEEDED,
    IMAGE_RETRIEVED,
    CAPTURE_FAILED
}

data class CaptureState(
    val status: CaptureStatus = CaptureStatus.IDLE,
    val requestId: String? = null,
    val imagePath: String? = null,
    val imageBytes: ByteArray? = null,
    val mimeType: String? = null,
    val errorMessage: String? = null,
    val exitCode: Int? = null,
    val updatedAtMs: Long = 0L
) {
    val isBusy: Boolean
        get() = status == CaptureStatus.REQUEST_ACCEPTED || status == CaptureStatus.IN_PROGRESS
}

enum class RecordingStatus {
    IDLE,
    STARTING,
    RECORDING,
    STOPPING,
    SAVED,
    FAILED
}

data class RecordingState(
    val status: RecordingStatus = RecordingStatus.IDLE,
    val requestId: String? = null,
    val startedAtMs: Long? = null,
    val filename: String? = null,
    val videoPath: String? = null,
    val storageLocation: String = "raspberry_pi",
    val durationSec: Double? = null,
    val sizeBytes: Long = 0L,
    val errorMessage: String? = null,
    val exitCode: Int? = null,
    val updatedAtMs: Long = 0L
) {
    val isRecordingActive: Boolean
        get() = status == RecordingStatus.STARTING || status == RecordingStatus.RECORDING
    val isTransitioning: Boolean
        get() = status == RecordingStatus.STARTING || status == RecordingStatus.STOPPING
}

sealed class RecordingProtocolMessage {
    data class Ack(
        val command: String,
        val requestId: String,
        val ok: Boolean,
        val status: String,
        val error: String
    ) : RecordingProtocolMessage()

    data class Result(
        val requestId: String,
        val ok: Boolean,
        val status: String,
        val filename: String,
        val videoPath: String,
        val storageLocation: String,
        val durationSec: Double,
        val sizeBytes: Long,
        val error: String,
        val exitCode: Int
    ) : RecordingProtocolMessage()
}

sealed class CaptureProtocolMessage {
    data class Ack(
        val requestId: String,
        val ok: Boolean,
        val status: String,
        val error: String
    ) : CaptureProtocolMessage()

    data class Result(
        val requestId: String,
        val ok: Boolean,
        val status: String,
        val imagePath: String,
        val error: String,
        val exitCode: Int
    ) : CaptureProtocolMessage()

    data class ImageData(
        val requestId: String,
        val ok: Boolean,
        val status: String,
        val imagePath: String,
        val mimeType: String,
        val sizeBytes: Int,
        val imageBytes: ByteArray?,
        val error: String
    ) : CaptureProtocolMessage()
}

data class TelemetrySnapshot(
    val connected: Boolean,
    val backendLabel: String,
    val task: String,
    val state: String,
    val x: Float,
    val y: Float,
    val yawRad: Float,
    val scaleMode: String,
    val batteryPercent: Float,
    val batteryValid: Boolean,
    val stopLatched: Boolean,
    val faultActive: Boolean,
    val faultCode: String,
    val stopSource: String,
    val progressPercent: Float,
    val mappedBoundaries: List<List<Point2D>>,
    val obstacles: List<ObstacleDto>,
    val plannedRoute: List<Point2D>,
    val completedWaypoints: Int,
    val trajectory: List<Point2D> = emptyList(),
    val transitRoute: List<Point2D> = emptyList(),
    val localization: LocalizationTelemetry = LocalizationTelemetry()
)

object ProtocolCodec {
    fun buildStopCommand(timestampMs: Long): String =
        JSONObject()
            .put("protocol_version", PROTOCOL_VERSION)
            .put("command", "STOP")
            .put("timestamp_ms", timestampMs)
            .toString()

    fun buildStartFollowMeCommand(timestampMs: Long): String =
        JSONObject()
            .put("protocol_version", PROTOCOL_VERSION)
            .put("command", "START_FOLLOW_ME")
            .put("timestamp_ms", timestampMs)
            .toString()

    fun buildStartCoverageCommand(task: String, polygon: List<Point2D>, timestampMs: Long): String {
        val polyArr = JSONArray()
        for (p in polygon) {
            polyArr.put(JSONArray().put(p.x.toDouble()).put(p.y.toDouble()))
        }
        return JSONObject()
            .put("protocol_version", PROTOCOL_VERSION)
            .put("command", "START_COVERAGE")
            .put("task", task)
            .put("timestamp_ms", timestampMs)
            .put("work_area", polyArr)
            .toString()
    }

    fun buildSimpleCommand(command: String, timestampMs: Long): String =
        JSONObject()
            .put("protocol_version", PROTOCOL_VERSION)
            .put("command", command)
            .put("timestamp_ms", timestampMs)
            .toString()

    fun buildHeartbeatCommand(timestampMs: Long): String =
        buildSimpleCommand("HEARTBEAT", timestampMs)

    fun buildAuthorizedRestartCommand(authKey: String, timestampMs: Long): String =
        JSONObject()
            .put("protocol_version", PROTOCOL_VERSION)
            .put("command", "AUTHORIZED_RESTART")
            .put("auth_key", authKey)
            .put("timestamp_ms", timestampMs)
            .toString()

    fun buildCaptureImageCommand(requestId: String, timestampMs: Long): String =
        JSONObject()
            .put("protocol_version", PROTOCOL_VERSION)
            .put("command", "CAPTURE_IMAGE")
            .put("request_id", requestId)
            .put("timestamp_ms", timestampMs)
            .toString()

    fun buildFetchImageCommand(requestId: String, timestampMs: Long): String =
        JSONObject()
            .put("protocol_version", PROTOCOL_VERSION)
            .put("command", "FETCH_IMAGE")
            .put("request_id", requestId)
            .put("timestamp_ms", timestampMs)
            .toString()

    fun buildStartRecordingCommand(requestId: String, timestampMs: Long): String =
        JSONObject()
            .put("protocol_version", PROTOCOL_VERSION)
            .put("command", "START_RECORDING")
            .put("request_id", requestId)
            .put("timestamp_ms", timestampMs)
            .toString()

    fun buildStopRecordingCommand(requestId: String, timestampMs: Long): String =
        JSONObject()
            .put("protocol_version", PROTOCOL_VERSION)
            .put("command", "STOP_RECORDING")
            .put("request_id", requestId)
            .put("timestamp_ms", timestampMs)
            .toString()

    fun parseRecordingMessage(jsonLine: String): RecordingProtocolMessage? {
        val obj = try {
            JSONObject(jsonLine)
        } catch (_: Exception) {
            return null
        }
        if (obj.optString("protocol_version", "") != PROTOCOL_VERSION) {
            return null
        }
        val type = obj.optString("type", "")
        val command = obj.optString("command", "")
        return when {
            (type == "ack" || type == "error") &&
                (command == "START_RECORDING" || command == "STOP_RECORDING") -> {
                RecordingProtocolMessage.Ack(
                    command = command,
                    requestId = obj.optString("request_id", ""),
                    ok = obj.optBoolean("ok", false),
                    status = obj.optString("status", if (obj.optBoolean("ok", false)) "ACCEPTED" else "REJECTED"),
                    error = obj.optString("error", "")
                )
            }
            type == "recording_result" -> {
                RecordingProtocolMessage.Result(
                    requestId = obj.optString("request_id", ""),
                    ok = obj.optBoolean("ok", false),
                    status = obj.optString("status", "RECORDING_FAILED"),
                    filename = obj.optString("filename", ""),
                    videoPath = obj.optString("video_path", ""),
                    storageLocation = obj.optString("storage_location", "raspberry_pi"),
                    durationSec = obj.optDouble("duration_s", 0.0),
                    sizeBytes = obj.optLong("size_bytes", 0L),
                    error = obj.optString("error", ""),
                    exitCode = obj.optInt("exit_code", -1)
                )
            }
            else -> null
        }
    }

    fun parseCaptureMessage(jsonLine: String): CaptureProtocolMessage? {
        val obj = try {
            JSONObject(jsonLine)
        } catch (_: Exception) {
            return null
        }
        if (obj.optString("protocol_version", "") != PROTOCOL_VERSION) {
            return null
        }
        val type = obj.optString("type", "")
        val command = obj.optString("command", "")
        return when {
            (type == "ack" || type == "error") && command == "CAPTURE_IMAGE" -> {
                CaptureProtocolMessage.Ack(
                    requestId = obj.optString("request_id", ""),
                    ok = obj.optBoolean("ok", false),
                    status = obj.optString("status", if (obj.optBoolean("ok", false)) "ACCEPTED" else "REJECTED"),
                    error = obj.optString("error", "")
                )
            }
            type == "capture_result" -> {
                CaptureProtocolMessage.Result(
                    requestId = obj.optString("request_id", ""),
                    ok = obj.optBoolean("ok", false),
                    status = obj.optString("status", "FAILED"),
                    imagePath = obj.optString("image_path", ""),
                    error = obj.optString("error", ""),
                    exitCode = obj.optInt("exit_code", -1)
                )
            }
            type == "image_data" -> {
                val ok = obj.optBoolean("ok", false)
                val b64 = obj.optString("image_base64", "")
                val decoded = if (ok && b64.isNotEmpty()) {
                    try {
                        Base64.getDecoder().decode(b64)
                    } catch (_: Exception) {
                        null
                    }
                } else {
                    null
                }
                CaptureProtocolMessage.ImageData(
                    requestId = obj.optString("request_id", ""),
                    ok = ok && decoded != null,
                    status = obj.optString("status", if (ok && decoded != null) "IMAGE_RETRIEVED" else "FAILED"),
                    imagePath = obj.optString("image_path", ""),
                    mimeType = obj.optString("mime_type", "image/jpeg"),
                    sizeBytes = obj.optInt("size_bytes", decoded?.size ?: 0),
                    imageBytes = decoded,
                    error = if (ok && decoded == null) "Failed to decode base64 image payload" else obj.optString("error", "")
                )
            }
            else -> null
        }
    }

    /**
     * Parses a line-delimited JSON telemetry frame emitted by core/src/protocol.cpp.
     * Returns null for ack/error frames or malformed lines.
     */
    fun parseTelemetryJson(jsonLine: String, backendLabel: String = "TCP"): TelemetrySnapshot? {
        val obj = try {
            JSONObject(jsonLine)
        } catch (_: Exception) {
            return null
        }
        if (obj.has("type") && !obj.has("pose")) {
            return null
        }
        val version = obj.optString("protocol_version", "")
        if (version != PROTOCOL_VERSION) {
            return null
        }

        val pose = obj.optJSONObject("pose") ?: return null
        val locObj = obj.optJSONObject("localization")
        val localization = if (locObj != null) {
            LocalizationTelemetry(
                source = locObj.optString("source", "NONE"),
                status = locObj.optString("status", "UNAVAILABLE"),
                valid = locObj.optBoolean("valid", false),
                fresh = locObj.optBoolean("fresh", false),
                ageMs = locObj.optLong("age_ms", 0L),
                calibrated = locObj.optBoolean("calibrated", false),
                hasDistance = locObj.optBoolean("has_distance", false),
                distanceMeters = locObj.optDouble("distance_m", 0.0),
                distanceUncertaintyMeters = locObj.optDouble("distance_uncertainty_m", 0.0),
                hasPose2d = locObj.optBoolean("has_pose_2d", false),
                confidence = locObj.optDouble("confidence", 0.0),
                filteredRssiDbm = locObj.optDouble("filtered_rssi_dbm", 0.0),
                sampleCount = locObj.optInt("sample_count", 0),
                interfaceName = locObj.optString("interface", ""),
                reason = locObj.optString("reason", "")
            )
        } else {
            LocalizationTelemetry(
                source = "NONE",
                status = "UNAVAILABLE",
                reason = "WAITING FOR RSSI MEASUREMENTS"
            )
        }
        val battery = obj.optJSONObject("battery")
        val safety = obj.optJSONObject("safety")
        val progress = obj.optJSONObject("work_progress")

        val obstacles = mutableListOf<ObstacleDto>()
        val obsArr = obj.optJSONArray("obstacles")
        if (obsArr != null) {
            for (i in 0 until obsArr.length()) {
                val o = obsArr.optJSONObject(i) ?: continue
                obstacles.add(
                    ObstacleDto(
                        x = o.optDouble("x", 0.0).toFloat(),
                        y = o.optDouble("y", 0.0).toFloat(),
                        radiusM = o.optDouble("r", 0.3).toFloat()
                    )
                )
            }
        }

        val route = mutableListOf<Point2D>()
        val routeArr = obj.optJSONArray("planned_route")
        if (routeArr != null) {
            for (i in 0 until routeArr.length()) {
                val pt = routeArr.optJSONArray(i) ?: continue
                if (pt.length() >= 2) {
                    route.add(Point2D(pt.optDouble(0, 0.0).toFloat(), pt.optDouble(1, 0.0).toFloat()))
                }
            }
        }

        return TelemetrySnapshot(
            connected = true,
            backendLabel = backendLabel,
            task = obj.optString("task", "NONE"),
            state = obj.optString("state", "IDLE"),
            x = pose.optDouble("x", 0.0).toFloat(),
            y = pose.optDouble("y", 0.0).toFloat(),
            yawRad = pose.optDouble("yaw", 0.0).toFloat(),
            scaleMode = pose.optString("scale_mode", "UNKNOWN"),
            batteryPercent = battery?.optDouble("percent", 0.0)?.toFloat() ?: 0f,
            batteryValid = battery?.optBoolean("valid", false) ?: false,
            stopLatched = safety?.optBoolean("stop_latched", false) ?: false,
            faultActive = safety?.optBoolean("fault_active", false) ?: false,
            faultCode = safety?.optString("fault_code", "NONE") ?: "NONE",
            stopSource = safety?.optString("stop_source", "NONE") ?: "NONE",
            progressPercent = progress?.optDouble("percent", 0.0)?.toFloat() ?: 0f,
            mappedBoundaries = emptyList(),
            obstacles = obstacles,
            plannedRoute = route,
            completedWaypoints = progress?.optInt("completed_waypoints", 0) ?: 0,
            localization = localization
        )
    }
}
