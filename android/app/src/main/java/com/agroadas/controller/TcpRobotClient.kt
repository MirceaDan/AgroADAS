package com.agroadas.controller

import java.io.BufferedReader
import java.io.BufferedWriter
import java.io.InputStreamReader
import java.io.OutputStreamWriter
import java.net.InetSocketAddress
import java.net.Socket
import java.nio.charset.StandardCharsets
import java.util.concurrent.LinkedBlockingQueue
import java.util.concurrent.atomic.AtomicBoolean
import java.util.concurrent.atomic.AtomicLong
import java.util.concurrent.atomic.AtomicReference

/**
 * Local-network TCP client speaking AgroADAS Protocol v1.0 (line-delimited UTF-8 JSON)
 * to the Raspberry Pi C++ robot server (default port 8765).
 *
 * Operates completely offline over local Wi-Fi / LAN without internet connectivity.
 */
class TcpRobotClient(
    val host: String = DEFAULT_ROBOT_HOST,
    val port: Int = DEFAULT_ROBOT_PORT,
    private val connectTimeoutMs: Int = 2000,
    private val heartbeatIntervalMs: Long = HEARTBEAT_INTERVAL_MS,
    private val staleTelemetryTimeoutMs: Long = STALE_TELEMETRY_TIMEOUT_MS,
    private val reconnectDelayMs: Long = 1500L
) : RobotClient {

    private val running = AtomicBoolean(false)
    private val socketConnected = AtomicBoolean(false)
    private val lastTelemetryRxMs = AtomicLong(0L)
    private val lastHeartbeatTxMs = AtomicLong(0L)
    private val outboundQueue = LinkedBlockingQueue<String>()
    private val socketRef = AtomicReference<Socket?>(null)
    private val writerLock = Any()
    @Volatile
    private var activeWriter: BufferedWriter? = null

    private val latestTelemetry = AtomicReference(
        disconnectedSnapshot("TCP $host:$port")
    )
    private val captureState = AtomicReference(CaptureState())
    private val captureSeq = AtomicLong(0L)
    private val recordingState = AtomicReference(RecordingState())
    private val recordingSeq = AtomicLong(0L)

    private var ioThread: Thread? = null
    private var txThread: Thread? = null

    fun connect() {
        if (!running.compareAndSet(false, true)) return

        ioThread = Thread({ runReaderLoop() }, "AgroADAS-TcpReader").apply {
            isDaemon = true
            start()
        }
        txThread = Thread({ runWriterLoop() }, "AgroADAS-TcpWriter").apply {
            isDaemon = true
            start()
        }
    }

    fun disconnect() {
        if (!running.compareAndSet(true, false)) return
        closeCurrentSocket()
        outboundQueue.clear()
        ioThread?.interrupt()
        txThread?.interrupt()
        ioThread = null
        txThread = null
        latestTelemetry.set(disconnectedSnapshot("TCP $host:$port"))
    }

    override fun currentTelemetry(): TelemetrySnapshot {
        val snap = latestTelemetry.get()
        val lastRx = lastTelemetryRxMs.get()
        val now = System.currentTimeMillis()
        val stale = lastRx == 0L || (now - lastRx) > staleTelemetryTimeoutMs
        val isOnline = socketConnected.get() && !stale
        val label = when {
            isOnline -> "TCP $host:$port"
            socketConnected.get() && stale -> "TCP $host:$port (STALE)"
            else -> "TCP $host:$port"
        }
        return snap.copy(connected = isOnline, backendLabel = label)
    }

    override fun currentCaptureState(): CaptureState = captureState.get()

    override fun requestImageCapture(): CaptureState {
        val current = captureState.get()
        if (current.isBusy) {
            return current
        }
        val now = System.currentTimeMillis()
        if (!socketConnected.get()) {
            val failed = CaptureState(
                status = CaptureStatus.CAPTURE_FAILED,
                errorMessage = "Robot is not connected over TCP ($host:$port).",
                updatedAtMs = now
            )
            captureState.set(failed)
            return failed
        }
        val reqId = "cap_${now}_${captureSeq.incrementAndGet()}"
        val inProgress = CaptureState(
            status = CaptureStatus.IN_PROGRESS,
            requestId = reqId,
            updatedAtMs = now
        )
        captureState.set(inProgress)
        enqueue(ProtocolCodec.buildCaptureImageCommand(reqId, now))
        return inProgress
    }

    override fun currentRecordingState(): RecordingState = recordingState.get()

    override fun startVideoRecording(): RecordingState {
        val current = recordingState.get()
        if (current.isRecordingActive || current.status == RecordingStatus.STOPPING) {
            return current
        }
        val now = System.currentTimeMillis()
        if (!socketConnected.get()) {
            val failed = RecordingState(
                status = RecordingStatus.FAILED,
                errorMessage = "Robot is not connected over TCP ($host:$port).",
                updatedAtMs = now
            )
            recordingState.set(failed)
            return failed
        }
        val reqId = "rec_${now}_${recordingSeq.incrementAndGet()}"
        val starting = RecordingState(
            status = RecordingStatus.STARTING,
            requestId = reqId,
            startedAtMs = now,
            updatedAtMs = now
        )
        recordingState.set(starting)
        enqueue(ProtocolCodec.buildStartRecordingCommand(reqId, now))
        return starting
    }

    override fun stopVideoRecording(): RecordingState {
        val current = recordingState.get()
        val now = System.currentTimeMillis()
        if (!current.isRecordingActive) {
            return current
        }
        if (!socketConnected.get()) {
            val failed = current.copy(
                status = RecordingStatus.FAILED,
                errorMessage = "Disconnected from Raspberry Pi before recording could be stopped cleanly.",
                updatedAtMs = now
            )
            recordingState.set(failed)
            return failed
        }
        val reqId = current.requestId ?: "rec_stop_$now"
        val stopping = current.copy(
            status = RecordingStatus.STOPPING,
            updatedAtMs = now
        )
        recordingState.set(stopping)
        enqueue(ProtocolCodec.buildStopRecordingCommand(reqId, now))
        return stopping
    }

    override fun startFollowMe() {
        enqueue(ProtocolCodec.buildStartFollowMeCommand(System.currentTimeMillis()))
    }

    override fun startCoverage(task: String, workArea: List<Point2D>) {
        val poly = if (workArea.size >= 3) workArea else listOf(
            Point2D(1f, 1f), Point2D(6f, 1f), Point2D(6f, 5f), Point2D(1f, 5f)
        )
        enqueue(ProtocolCodec.buildStartCoverageCommand(task, poly, System.currentTimeMillis()))
    }

    override fun pause() {
        enqueue(ProtocolCodec.buildSimpleCommand("PAUSE", System.currentTimeMillis()))
    }

    override fun cancel() {
        enqueue(ProtocolCodec.buildSimpleCommand("CANCEL", System.currentTimeMillis()))
    }

    override fun sendImmediateStop() {
        val cmd = ProtocolCodec.buildStopCommand(System.currentTimeMillis())
        // High-priority path: clear queued normal commands and attempt immediate flush
        outboundQueue.clear()
        val sentDirect = tryWriteLine(cmd)
        if (!sentDirect) {
            outboundQueue.offer(cmd)
        }
        val prev = latestTelemetry.get()
        latestTelemetry.set(
            prev.copy(
                stopLatched = true,
                stopSource = "ANDROID_STOP",
                state = "STOPPED_LATCHED"
            )
        )
    }

    override fun requestAuthorizedRestart(authKey: String): Boolean {
        if (!socketConnected.get()) return false
        enqueue(ProtocolCodec.buildAuthorizedRestartCommand(authKey, System.currentTimeMillis()))
        return true
    }

    override fun tick(dtSec: Float) {
        if (!running.get() || !socketConnected.get()) return
        val now = System.currentTimeMillis()
        val lastHb = lastHeartbeatTxMs.get()
        if (now - lastHb >= heartbeatIntervalMs) {
            lastHeartbeatTxMs.set(now)
            enqueue(ProtocolCodec.buildHeartbeatCommand(now))
        }
    }

    private fun enqueue(jsonLine: String) {
        outboundQueue.offer(jsonLine)
    }

    private fun tryWriteLine(jsonLine: String): Boolean {
        synchronized(writerLock) {
            val w = activeWriter ?: return false
            return try {
                w.write(jsonLine)
                w.write("\n")
                w.flush()
                true
            } catch (_: Exception) {
                false
            }
        }
    }

    private fun runWriterLoop() {
        while (running.get()) {
            try {
                val line = outboundQueue.take()
                if (!running.get()) break
                if (!tryWriteLine(line)) {
                    closeCurrentSocket()
                }
            } catch (_: InterruptedException) {
                break
            }
        }
    }

    private fun runReaderLoop() {
        while (running.get()) {
            try {
                val socket = Socket()
                socket.tcpNoDelay = true
                socket.soTimeout = staleTelemetryTimeoutMs.toInt()
                socket.connect(InetSocketAddress(host, port), connectTimeoutMs)
                socketRef.set(socket)

                synchronized(writerLock) {
                    activeWriter = BufferedWriter(
                        OutputStreamWriter(socket.getOutputStream(), StandardCharsets.UTF_8)
                    )
                }
                socketConnected.set(true)
                lastHeartbeatTxMs.set(0L)
                enqueue(ProtocolCodec.buildHeartbeatCommand(System.currentTimeMillis()))

                val reader = BufferedReader(
                    InputStreamReader(socket.getInputStream(), StandardCharsets.UTF_8)
                )
                while (running.get()) {
                    val line = reader.readLine() ?: break
                    val recMsg = ProtocolCodec.parseRecordingMessage(line)
                    if (recMsg != null) {
                        handleRecordingMessage(recMsg)
                        continue
                    }
                    val capMsg = ProtocolCodec.parseCaptureMessage(line)
                    if (capMsg != null) {
                        handleCaptureMessage(capMsg)
                        continue
                    }
                    val parsed = ProtocolCodec.parseTelemetryJson(line, "TCP $host:$port")
                    if (parsed != null) {
                        lastTelemetryRxMs.set(System.currentTimeMillis())
                        latestTelemetry.set(parsed)
                    }
                }
            } catch (_: Exception) {
                // Connection failed, timed out, or closed; will retry below
            } finally {
                closeCurrentSocket()
            }

            if (running.get()) {
                try {
                    Thread.sleep(reconnectDelayMs)
                } catch (_: InterruptedException) {
                    break
                }
            }
        }
    }

    private fun handleCaptureMessage(msg: CaptureProtocolMessage) {
        val now = System.currentTimeMillis()
        when (msg) {
            is CaptureProtocolMessage.Ack -> {
                if (msg.ok) {
                    val prev = captureState.get()
                    if (prev.requestId == msg.requestId && prev.status == CaptureStatus.IN_PROGRESS) {
                        captureState.set(prev.copy(status = CaptureStatus.REQUEST_ACCEPTED, updatedAtMs = now))
                    }
                } else {
                    captureState.set(
                        CaptureState(
                            status = CaptureStatus.CAPTURE_FAILED,
                            requestId = msg.requestId.ifEmpty { captureState.get().requestId },
                            errorMessage = msg.error.ifEmpty { "Capture request rejected by server" },
                            updatedAtMs = now
                        )
                    )
                }
            }
            is CaptureProtocolMessage.Result -> {
                if (msg.ok) {
                    captureState.set(
                        CaptureState(
                            status = CaptureStatus.CAPTURE_SUCCEEDED,
                            requestId = msg.requestId,
                            imagePath = msg.imagePath,
                            exitCode = msg.exitCode,
                            updatedAtMs = now
                        )
                    )
                    // Automatically request the captured JPEG bytes over TCP
                    enqueue(ProtocolCodec.buildFetchImageCommand(msg.requestId, now))
                } else {
                    captureState.set(
                        CaptureState(
                            status = CaptureStatus.CAPTURE_FAILED,
                            requestId = msg.requestId,
                            imagePath = msg.imagePath.ifEmpty { null },
                            errorMessage = msg.error.ifEmpty { "Capture failed (${msg.status})" },
                            exitCode = msg.exitCode,
                            updatedAtMs = now
                        )
                    )
                }
            }
            is CaptureProtocolMessage.ImageData -> {
                if (msg.ok && msg.imageBytes != null) {
                    captureState.set(
                        CaptureState(
                            status = CaptureStatus.IMAGE_RETRIEVED,
                            requestId = msg.requestId,
                            imagePath = msg.imagePath.ifEmpty { captureState.get().imagePath },
                            imageBytes = msg.imageBytes,
                            mimeType = msg.mimeType,
                            exitCode = 0,
                            updatedAtMs = now
                        )
                    )
                } else {
                    val prev = captureState.get()
                    if (prev.status == CaptureStatus.CAPTURE_SUCCEEDED && prev.requestId == msg.requestId) {
                        captureState.set(
                            prev.copy(
                                errorMessage = "Captured on Pi (${prev.imagePath}), but image retrieval failed: ${msg.error}",
                                updatedAtMs = now
                            )
                        )
                    } else {
                        captureState.set(
                            CaptureState(
                                status = CaptureStatus.CAPTURE_FAILED,
                                requestId = msg.requestId,
                                errorMessage = msg.error.ifEmpty { "Failed to retrieve captured image" },
                                updatedAtMs = now
                            )
                        )
                    }
                }
            }
        }
    }

    private fun handleRecordingMessage(msg: RecordingProtocolMessage) {
        val now = System.currentTimeMillis()
        when (msg) {
            is RecordingProtocolMessage.Ack -> {
                if (msg.command == "START_RECORDING") {
                    if (msg.ok) {
                        val prev = recordingState.get()
                        recordingState.set(
                            prev.copy(
                                status = RecordingStatus.RECORDING,
                                requestId = msg.requestId.ifEmpty { prev.requestId },
                                startedAtMs = prev.startedAtMs ?: now,
                                errorMessage = null,
                                updatedAtMs = now
                            )
                        )
                    } else {
                        recordingState.set(
                            RecordingState(
                                status = RecordingStatus.FAILED,
                                requestId = msg.requestId.ifEmpty { recordingState.get().requestId },
                                errorMessage = msg.error.ifEmpty { "Recording start rejected by Raspberry Pi" },
                                updatedAtMs = now
                            )
                        )
                    }
                } else if (msg.command == "STOP_RECORDING") {
                    if (msg.ok) {
                        val prev = recordingState.get()
                        recordingState.set(prev.copy(status = RecordingStatus.STOPPING, updatedAtMs = now))
                    } else {
                        recordingState.set(
                            RecordingState(
                                status = RecordingStatus.FAILED,
                                requestId = msg.requestId.ifEmpty { recordingState.get().requestId },
                                errorMessage = msg.error.ifEmpty { "Recording stop rejected by Raspberry Pi" },
                                updatedAtMs = now
                            )
                        )
                    }
                }
            }
            is RecordingProtocolMessage.Result -> {
                if (msg.ok && msg.videoPath.isNotBlank() && msg.sizeBytes > 0L) {
                    recordingState.set(
                        RecordingState(
                            status = RecordingStatus.SAVED,
                            requestId = msg.requestId,
                            filename = msg.filename.ifBlank { msg.videoPath.substringAfterLast('/') },
                            videoPath = msg.videoPath,
                            storageLocation = msg.storageLocation.ifBlank { "raspberry_pi" },
                            durationSec = msg.durationSec,
                            sizeBytes = msg.sizeBytes,
                            exitCode = msg.exitCode,
                            updatedAtMs = now
                        )
                    )
                } else {
                    recordingState.set(
                        RecordingState(
                            status = RecordingStatus.FAILED,
                            requestId = msg.requestId,
                            filename = msg.filename.ifBlank { null },
                            videoPath = msg.videoPath.ifBlank { null },
                            storageLocation = msg.storageLocation.ifBlank { "raspberry_pi" },
                            durationSec = msg.durationSec,
                            sizeBytes = msg.sizeBytes,
                            errorMessage = msg.error.ifBlank { "Recording failed on Raspberry Pi (${msg.status})" },
                            exitCode = msg.exitCode,
                            updatedAtMs = now
                        )
                    )
                }
            }
        }
    }

    private fun closeCurrentSocket() {
        socketConnected.set(false)
        val rec = recordingState.get()
        if (rec.isRecordingActive || rec.status == RecordingStatus.STOPPING) {
            recordingState.set(
                rec.copy(
                    status = RecordingStatus.FAILED,
                    errorMessage = "Network disconnected from Raspberry Pi while recording.",
                    updatedAtMs = System.currentTimeMillis()
                )
            )
        }
        synchronized(writerLock) {
            try {
                activeWriter?.close()
            } catch (_: Exception) {
            }
            activeWriter = null
        }
        val s = socketRef.getAndSet(null)
        try {
            s?.close()
        } catch (_: Exception) {
        }
    }

    companion object {
        private fun disconnectedSnapshot(label: String): TelemetrySnapshot = TelemetrySnapshot(
            connected = false,
            backendLabel = label,
            task = "NONE",
            state = "OFFLINE",
            x = 0f,
            y = 0f,
            yawRad = 0f,
            scaleMode = "UNKNOWN",
            batteryPercent = 0f,
            batteryValid = false,
            stopLatched = false,
            faultActive = false,
            faultCode = "NONE",
            stopSource = "NONE",
            progressPercent = 0f,
            mappedBoundaries = emptyList(),
            obstacles = emptyList(),
            plannedRoute = emptyList(),
            completedWaypoints = 0
        )
    }
}
