package com.agroadas.controller

import android.os.Bundle
import android.os.Handler
import android.os.Looper
import android.widget.ArrayAdapter
import android.widget.Button
import android.widget.EditText
import android.widget.Spinner
import android.widget.TextView
import androidx.appcompat.app.AppCompatActivity
import java.util.Locale

class MainActivity : AppCompatActivity() {

    private val simulatedBackend = SimulatedRobotBackend()
    private var tcpBackend: TcpRobotClient? = null
    private var client: RobotClient = simulatedBackend
    private var usingTcp = false

    private val handler = Handler(Looper.getMainLooper())
    private val tasks = listOf("FOLLOW_ME", "PLOWING", "MOWING", "SNOW_REMOVAL")

    private lateinit var etServerAddress: EditText
    private lateinit var btnToggleBackend: Button
    private lateinit var tvConnBattery: TextView
    private lateinit var tvTaskSafety: TextView
    private lateinit var mapView: RobotMapView
    private lateinit var spinnerTask: Spinner

    private val tickRunnable = object : Runnable {
        override fun run() {
            client.tick(0.1f)
            renderTelemetry(client.currentTelemetry())
            handler.postDelayed(this, 100L)
        }
    }

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        setContentView(R.layout.activity_main)

        etServerAddress = findViewById(R.id.etServerAddress)
        btnToggleBackend = findViewById(R.id.btnToggleBackend)
        tvConnBattery = findViewById(R.id.tvConnectionAndBattery)
        tvTaskSafety = findViewById(R.id.tvTaskAndSafety)
        mapView = findViewById(R.id.robotMapView)
        spinnerTask = findViewById(R.id.spinnerTask)

        spinnerTask.adapter = ArrayAdapter(this, android.R.layout.simple_spinner_dropdown_item, tasks)

        btnToggleBackend.setOnClickListener {
            if (usingTcp) {
                switchToSimulated()
            } else {
                switchToTcp()
            }
        }

        findViewById<Button>(R.id.btnStart).setOnClickListener {
            val selected = tasks[spinnerTask.selectedItemPosition]
            if (selected == "FOLLOW_ME") {
                client.startFollowMe()
            } else {
                client.startCoverage(selected, mapView.getDrawnWorkArea())
            }
        }
        findViewById<Button>(R.id.btnPause).setOnClickListener { client.pause() }
        findViewById<Button>(R.id.btnCancel).setOnClickListener { client.cancel() }
        findViewById<Button>(R.id.btnClearArea).setOnClickListener { mapView.clearDrawnWorkArea() }
        findViewById<Button>(R.id.btnRestart).setOnClickListener {
            client.requestAuthorizedRestart("AGROADAS_AUTHORIZED_RESET")
        }
        findViewById<Button>(R.id.btnStop).setOnClickListener {
            client.sendImmediateStop()
        }
    }

    private fun switchToTcp() {
        val raw = etServerAddress.text.toString().trim()
        val parts = raw.split(":")
        val host = parts.getOrNull(0)?.takeIf { it.isNotBlank() } ?: DEFAULT_ROBOT_HOST
        val port = parts.getOrNull(1)?.toIntOrNull() ?: DEFAULT_ROBOT_PORT
        tcpBackend?.disconnect()
        val tcp = TcpRobotClient(host = host, port = port)
        tcp.connect()
        tcpBackend = tcp
        client = tcp
        usingTcp = true
        btnToggleBackend.text = "Use Sim"
    }

    private fun switchToSimulated() {
        tcpBackend?.disconnect()
        tcpBackend = null
        client = simulatedBackend
        usingTcp = false
        btnToggleBackend.text = "Connect TCP"
    }

    override fun onResume() {
        super.onResume()
        handler.post(tickRunnable)
    }

    override fun onPause() {
        super.onPause()
        handler.removeCallbacks(tickRunnable)
    }

    override fun onDestroy() {
        tcpBackend?.disconnect()
        super.onDestroy()
    }

    private fun renderTelemetry(t: TelemetrySnapshot) {
        val battStr = if (t.batteryValid) String.format(Locale.US, "%.0f%%", t.batteryPercent) else "N/A"
        tvConnBattery.text = "${t.backendLabel} (${if (t.connected) "ONLINE" else "OFFLINE"}) | Battery: $battStr | Scale: ${t.scaleMode}"
        tvTaskSafety.text = String.format(
            Locale.US,
            "Task: %s | State: %s | Fault: %s | Stop: %s | Progress: %.0f%%",
            t.task, t.state, t.faultCode, t.stopSource, t.progressPercent
        )
        mapView.updateTelemetry(t)
    }
}
