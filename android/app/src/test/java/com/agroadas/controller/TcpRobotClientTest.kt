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
}
