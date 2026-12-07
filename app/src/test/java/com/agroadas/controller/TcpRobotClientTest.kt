package com.agroadas.controller

import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test
import java.io.BufferedReader
import java.io.BufferedWriter
import java.io.InputStreamReader
import java.io.OutputStreamWriter
import java.net.ServerSocket
import java.nio.charset.StandardCharsets
import java.util.concurrent.CopyOnWriteArrayList
import java.util.concurrent.CountDownLatch
import java.util.concurrent.TimeUnit

class TcpRobotClientTest {

    @Test
    fun parseTelemetryJsonHandlesCorePayloadAndIgnoresAcks() {
        val sample = """
            {"protocol_version":"1.0","timestamp_ms":3750,"task":"MOWING","state":"ACTIVE",
             "pose":{"x":1.25,"y":2.50,"yaw":1.57,"scale_mode":"METRIC","valid":true},
             "velocity":{"linear_mps":0.5,"angular_radps":0.0},
             "tool":{"type":"MOWER","state":"ACTIVE"},
             "battery":{"percent":84.5,"voltage_v":24.4,"valid":true},
             "safety":{"stop_latched":false,"fault_active":false,"stop_source":"NONE","fault_code":"NONE","detail":""},
             "work_progress":{"percent":25.0,"completed_waypoints":5,"total_waypoints":20},
             "obstacles":[{"x":3.0,"y":4.0,"r":0.4}],
             "planned_route":[[0.5,0.5],[4.5,0.5]]}
        """.trimIndent().replace("\n", "")

        val snap = ProtocolCodec.parseTelemetryJson(sample, "TCP 127.0.0.1:8765")
        assertNotNull(snap)
        assertEquals("MOWING", snap!!.task)
        assertEquals("ACTIVE", snap.state)
        assertEquals(1.25f, snap.x, 1e-3f)
        assertEquals(2.50f, snap.y, 1e-3f)
        assertEquals("METRIC", snap.scaleMode)
        assertEquals(84.5f, snap.batteryPercent, 1e-3f)
        assertEquals(25.0f, snap.progressPercent, 1e-3f)
        assertEquals(1, snap.obstacles.size)
        assertEquals(2, snap.plannedRoute.size)

        // Ack/error frames should be ignored (return null)
        val ack = """{"protocol_version":"1.0","type":"ack","command":"HEARTBEAT","ok":true,"error":"","timestamp_ms":10}"""
        assertNull(ProtocolCodec.parseTelemetryJson(ack))

        // Unsupported version rejected
        val wrongVer = sample.replace("\"1.0\"", "\"9.9\"")
        assertNull(ProtocolCodec.parseTelemetryJson(wrongVer))
    }

    @Test
    fun tcpClientConnectsReceivesTelemetryAndSendsCommands() {
        val receivedCommands = CopyOnWriteArrayList<String>()
        val stopReceived = CountDownLatch(1)

        val server = ServerSocket(0)
        val port = server.localPort

        val serverThread = Thread {
            try {
                val sock = server.accept()
                val reader = BufferedReader(InputStreamReader(sock.getInputStream(), StandardCharsets.UTF_8))
                val writer = BufferedWriter(OutputStreamWriter(sock.getOutputStream(), StandardCharsets.UTF_8))

                // Push initial telemetry
                writer.write(
                    """{"protocol_version":"1.0","timestamp_ms":100,"task":"NONE","state":"IDLE","pose":{"x":0.5,"y":0.5,"yaw":0.0,"scale_mode":"METRIC","valid":true},"battery":{"percent":86.0,"voltage_v":24.6,"valid":true},"safety":{"stop_latched":false,"fault_active":false,"stop_source":"NONE","fault_code":"NONE","detail":""},"work_progress":{"percent":0.0,"completed_waypoints":0,"total_waypoints":0},"obstacles":[],"planned_route":[]}"""
                )
                writer.write("\n")
                writer.flush()

                while (true) {
                    val line = reader.readLine() ?: break
                    receivedCommands.add(line)
                    if (line.contains("\"command\":\"STOP\"")) {
                        writer.write(
                            """{"protocol_version":"1.0","timestamp_ms":200,"task":"NONE","state":"STOPPED_LATCHED","pose":{"x":0.5,"y":0.5,"yaw":0.0,"scale_mode":"METRIC","valid":true},"battery":{"percent":86.0,"voltage_v":24.6,"valid":true},"safety":{"stop_latched":true,"fault_active":false,"stop_source":"ANDROID_STOP","fault_code":"NONE","detail":""},"work_progress":{"percent":0.0,"completed_waypoints":0,"total_waypoints":0},"obstacles":[],"planned_route":[]}"""
                        )
                        writer.write("\n")
                        writer.flush()
                        stopReceived.countDown()
                    }
                }
                sock.close()
            } catch (_: Exception) {
            }
        }
        serverThread.isDaemon = true
        serverThread.start()

        val client = TcpRobotClient(
            host = "127.0.0.1",
            port = port,
            heartbeatIntervalMs = 200L,
            staleTelemetryTimeoutMs = 1500L,
            reconnectDelayMs = 200L
        )
        try {
            client.connect()

            // Wait for telemetry
            val deadline = System.currentTimeMillis() + 3000L
            while (!client.currentTelemetry().connected && System.currentTimeMillis() < deadline) {
                Thread.sleep(50)
            }
            val tel = client.currentTelemetry()
            assertTrue("Expected TCP client to be connected", tel.connected)
            assertEquals("IDLE", tel.state)
            assertEquals(86.0f, tel.batteryPercent, 0.1f)

            // Send coverage command & immediate STOP
            client.startCoverage("MOWING", listOf(Point2D(0f, 0f), Point2D(4f, 0f), Point2D(4f, 3f)))
            Thread.sleep(100)
            client.sendImmediateStop()

            assertTrue("Server did not receive STOP", stopReceived.await(3, TimeUnit.SECONDS))
            assertTrue(receivedCommands.any { it.contains("\"command\":\"STOP\"") })
            assertTrue(client.currentTelemetry().stopLatched)
            assertEquals("STOPPED_LATCHED", client.currentTelemetry().state)
        } finally {
            client.disconnect()
            server.close()
            assertFalse(client.currentTelemetry().connected)
        }
    }

    @Test
    fun captureCommandSerializationAndResultParsing() {
        val capCmd = ProtocolCodec.buildCaptureImageCommand("cap_101", 999L)
        assertTrue(capCmd.contains("\"command\":\"CAPTURE_IMAGE\""))
        assertTrue(capCmd.contains("\"request_id\":\"cap_101\""))

        val fetchCmd = ProtocolCodec.buildFetchImageCommand("cap_101", 1000L)
        assertTrue(fetchCmd.contains("\"command\":\"FETCH_IMAGE\""))
        assertTrue(fetchCmd.contains("\"request_id\":\"cap_101\""))

        val ack = ProtocolCodec.parseCaptureMessage(
            """{"protocol_version":"1.0","type":"ack","command":"CAPTURE_IMAGE","request_id":"cap_101","status":"ACCEPTED","ok":true,"error":"","timestamp_ms":1001}"""
        ) as? CaptureProtocolMessage.Ack
        assertNotNull(ack)
        assertEquals("cap_101", ack!!.requestId)
        assertEquals("ACCEPTED", ack.status)
        assertTrue(ack.ok)

        val res = ProtocolCodec.parseCaptureMessage(
            """{"protocol_version":"1.0","type":"capture_result","request_id":"cap_101","status":"SUCCEEDED","ok":true,"image_path":"20260727_140000.jpg","exit_code":0,"error":"","timestamp_ms":1200}"""
        ) as? CaptureProtocolMessage.Result
        assertNotNull(res)
        assertEquals("SUCCEEDED", res!!.status)
        assertEquals("20260727_140000.jpg", res.imagePath)

        val fakePngB64 = java.util.Base64.getEncoder().encodeToString(byteArrayOf(1, 2, 3, 4))
        val img = ProtocolCodec.parseCaptureMessage(
            """{"protocol_version":"1.0","type":"image_data","request_id":"cap_101","status":"IMAGE_RETRIEVED","ok":true,"image_path":"20260727_140000.jpg","mime_type":"image/jpeg","size_bytes":4,"image_base64":"$fakePngB64","error":"","timestamp_ms":1250}"""
        ) as? CaptureProtocolMessage.ImageData
        assertNotNull(img)
        assertTrue(img!!.ok)
        assertEquals(4, img.imageBytes!!.size)
    }

    @Test
    fun tcpCaptureLifecyclePreventsDuplicatesAndRetrievesImageWhileTelemetryRuns() {
        val server = ServerSocket(0)
        val port = server.localPort
        val samplePayload = byteArrayOf(0xFF.toByte(), 0xD8.toByte(), 0x01, 0x02, 0xFF.toByte(), 0xD9.toByte())
        val sampleB64 = java.util.Base64.getEncoder().encodeToString(samplePayload)
        val received = CopyOnWriteArrayList<String>()

        val serverThread = Thread {
            try {
                val sock = server.accept()
                val reader = BufferedReader(InputStreamReader(sock.getInputStream(), StandardCharsets.UTF_8))
                val writer = BufferedWriter(OutputStreamWriter(sock.getOutputStream(), StandardCharsets.UTF_8))

                writer.write(
                    """{"protocol_version":"1.0","timestamp_ms":100,"task":"NONE","state":"IDLE","pose":{"x":0.5,"y":0.5,"yaw":0.0,"scale_mode":"METRIC","valid":true},"battery":{"percent":86.0,"voltage_v":24.6,"valid":true},"safety":{"stop_latched":false,"fault_active":false,"stop_source":"NONE","fault_code":"NONE","detail":""},"work_progress":{"percent":0.0,"completed_waypoints":0,"total_waypoints":0},"obstacles":[],"planned_route":[]}"""
                )
                writer.write("\n")
                writer.flush()

                while (true) {
                    val line = reader.readLine() ?: break
                    received.add(line)
                    if (line.contains("\"command\":\"CAPTURE_IMAGE\"")) {
                        val reqId = Regex("\"request_id\"\\s*:\\s*\"([^\"]+)\"").find(line)!!.groupValues[1]
                        writer.write(
                            """{"protocol_version":"1.0","type":"ack","command":"CAPTURE_IMAGE","request_id":"$reqId","status":"ACCEPTED","ok":true,"error":"","timestamp_ms":110}""" + "\n"
                        )
                        writer.flush()
                        Thread.sleep(120)
                        writer.write(
                            """{"protocol_version":"1.0","type":"capture_result","request_id":"$reqId","status":"SUCCEEDED","ok":true,"image_path":"test_cap.jpg","exit_code":0,"error":"","timestamp_ms":230}""" + "\n"
                        )
                        writer.flush()
                    } else if (line.contains("\"command\":\"FETCH_IMAGE\"")) {
                        val reqId = Regex("\"request_id\"\\s*:\\s*\"([^\"]+)\"").find(line)!!.groupValues[1]
                        writer.write(
                            """{"protocol_version":"1.0","type":"image_data","request_id":"$reqId","status":"IMAGE_RETRIEVED","ok":true,"image_path":"test_cap.jpg","mime_type":"image/jpeg","size_bytes":${samplePayload.size},"image_base64":"$sampleB64","error":"","timestamp_ms":250}""" + "\n"
                        )
                        writer.flush()
                    }
                }
                sock.close()
            } catch (_: Exception) {
            }
        }
        serverThread.isDaemon = true
        serverThread.start()

        val client = TcpRobotClient(
            host = "127.0.0.1",
            port = port,
            heartbeatIntervalMs = 200L,
            staleTelemetryTimeoutMs = 1500L,
            reconnectDelayMs = 200L
        )
        try {
            // Disconnected request must fail cleanly
            val disconnected = client.requestImageCapture()
            assertEquals(CaptureStatus.CAPTURE_FAILED, disconnected.status)

            client.connect()
            val connDeadline = System.currentTimeMillis() + 3000L
            while (!client.currentTelemetry().connected && System.currentTimeMillis() < connDeadline) {
                Thread.sleep(40)
            }
            assertTrue(client.currentTelemetry().connected)

            val first = client.requestImageCapture()
            assertTrue(first.isBusy)

            // Duplicate request while busy must be prevented locally
            val duplicate = client.requestImageCapture()
            assertEquals(first.requestId, duplicate.requestId)

            val deadline = System.currentTimeMillis() + 3000L
            while (client.currentCaptureState().status != CaptureStatus.IMAGE_RETRIEVED &&
                System.currentTimeMillis() < deadline
            ) {
                Thread.sleep(40)
            }
            val finalState = client.currentCaptureState()
            assertEquals(CaptureStatus.IMAGE_RETRIEVED, finalState.status)
            assertEquals("test_cap.jpg", finalState.imagePath)
            assertNotNull(finalState.imageBytes)
            assertEquals(samplePayload.size, finalState.imageBytes!!.size)
            assertEquals(1, received.count { it.contains("\"command\":\"CAPTURE_IMAGE\"") })
            assertEquals(1, received.count { it.contains("\"command\":\"FETCH_IMAGE\"") })
        } finally {
            client.disconnect()
            server.close()
        }
    }

    @Test
    fun videoRecordingStartStopMetadataAndDisconnectHandling() {
        val server = ServerSocket(0)
        val port = server.localPort
        val received = CopyOnWriteArrayList<String>()

        val serverThread = Thread {
            try {
                val sock = server.accept()
                val writer = BufferedWriter(OutputStreamWriter(sock.getOutputStream(), StandardCharsets.UTF_8))
                val reader = BufferedReader(InputStreamReader(sock.getInputStream(), StandardCharsets.UTF_8))
                writer.write(
                    """{"protocol_version":"1.0","timestamp_ms":100,"task":"NONE","state":"IDLE","pose":{"x":0.0,"y":0.0,"yaw":0.0,"scale_mode":"METRIC"},"battery":{"percent":85.0,"valid":true},"safety":{"stop_latched":false,"fault_active":false,"fault_code":"NONE","stop_source":"NONE"},"work_progress":{"percent":0.0,"completed_waypoints":0,"total_waypoints":0},"obstacles":[],"planned_route":[]}"""
                )
                writer.write("\n")
                writer.flush()

                var activeReqId = ""
                var line: String?
                while (reader.readLine().also { line = it } != null) {
                    val cmdLine = line!!
                    received.add(cmdLine)
                    val obj = org.json.JSONObject(cmdLine)
                    val cmd = obj.optString("command", "")
                    val reqId = obj.optString("request_id", "")
                    if (cmd == "START_RECORDING") {
                        activeReqId = reqId
                        writer.write(
                            """{"protocol_version":"1.0","type":"ack","command":"START_RECORDING","request_id":"$reqId","status":"RECORDING_STARTED","ok":true,"error":"","timestamp_ms":110}"""
                        )
                        writer.write("\n")
                        writer.flush()
                    } else if (cmd == "STOP_RECORDING") {
                        writer.write(
                            """{"protocol_version":"1.0","type":"ack","command":"STOP_RECORDING","request_id":"$activeReqId","status":"STOPPING","ok":true,"error":"","timestamp_ms":120}"""
                        )
                        writer.write("\n")
                        writer.write(
                            """{"protocol_version":"1.0","type":"recording_result","command":"RECORDING","request_id":"$activeReqId","status":"RECORDING_SAVED","ok":true,"filename":"recording_20261204_143000.mp4","video_path":"/home/pi/AgroADAS/data/captures/recording_20261204_143000.mp4","storage_location":"raspberry_pi","duration_s":3.4,"size_bytes":524288,"error":"","exit_code":0,"timestamp_ms":130}"""
                        )
                        writer.write("\n")
                        writer.flush()
                    }
                }
                sock.close()
            } catch (_: Exception) {
            }
        }
        serverThread.isDaemon = true
        serverThread.start()

        val client = TcpRobotClient(
            host = "127.0.0.1",
            port = port,
            heartbeatIntervalMs = 200L,
            staleTelemetryTimeoutMs = 1500L,
            reconnectDelayMs = 200L
        )
        try {
            // Disconnected recording request must fail cleanly
            assertEquals(RecordingStatus.FAILED, client.startVideoRecording().status)

            client.connect()
            val connDeadline = System.currentTimeMillis() + 3000L
            while (!client.currentTelemetry().connected && System.currentTimeMillis() < connDeadline) {
                Thread.sleep(40)
            }
            assertTrue(client.currentTelemetry().connected)

            client.startVideoRecording()
            val recDeadline = System.currentTimeMillis() + 2000L
            while (client.currentRecordingState().status != RecordingStatus.RECORDING &&
                System.currentTimeMillis() < recDeadline
            ) {
                Thread.sleep(30)
            }
            assertEquals(RecordingStatus.RECORDING, client.currentRecordingState().status)

            client.stopVideoRecording()
            val saveDeadline = System.currentTimeMillis() + 2000L
            while (client.currentRecordingState().status != RecordingStatus.SAVED &&
                System.currentTimeMillis() < saveDeadline
            ) {
                Thread.sleep(30)
            }
            val saved = client.currentRecordingState()
            assertEquals(RecordingStatus.SAVED, saved.status)
            assertEquals("recording_20261204_143000.mp4", saved.filename)
            assertEquals("raspberry_pi", saved.storageLocation)
            assertEquals(524288L, saved.sizeBytes)
            assertEquals(1, received.count { it.contains("\"command\":\"START_RECORDING\"") })
            assertEquals(1, received.count { it.contains("\"command\":\"STOP_RECORDING\"") })
        } finally {
            client.disconnect()
            server.close()
        }
    }
}
