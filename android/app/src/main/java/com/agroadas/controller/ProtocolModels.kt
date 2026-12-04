package com.agroadas.controller

import org.json.JSONArray
import org.json.JSONObject

const val PROTOCOL_VERSION = "1.0"
const val DEFAULT_ROBOT_HOST = "192.168.4.1"
const val DEFAULT_ROBOT_PORT = 8765
const val HEARTBEAT_INTERVAL_MS = 500L
const val STALE_TELEMETRY_TIMEOUT_MS = 2000L

data class Point2D(val x: Float, val y: Float)

data class ObstacleDto(val x: Float, val y: Float, val radiusM: Float)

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
    val completedWaypoints: Int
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
            completedWaypoints = progress?.optInt("completed_waypoints", 0) ?: 0
        )
    }
}
