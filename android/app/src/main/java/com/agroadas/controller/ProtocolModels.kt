package com.agroadas.controller

import org.json.JSONArray
import org.json.JSONObject

const val PROTOCOL_VERSION = "1.0"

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

    fun buildAuthorizedRestartCommand(authKey: String, timestampMs: Long): String =
        JSONObject()
            .put("protocol_version", PROTOCOL_VERSION)
            .put("command", "AUTHORIZED_RESTART")
            .put("auth_key", authKey)
            .put("timestamp_ms", timestampMs)
            .toString()
}
