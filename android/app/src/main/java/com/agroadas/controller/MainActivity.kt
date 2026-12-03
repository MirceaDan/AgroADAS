package com.agroadas.controller

import android.os.Bundle
import android.os.Handler
import android.os.Looper
import android.widget.ArrayAdapter
import android.widget.Button
import android.widget.Spinner
import android.widget.TextView
import androidx.appcompat.app.AppCompatActivity
import java.util.Locale

class MainActivity : AppCompatActivity() {

    private val client: RobotClient = SimulatedRobotBackend()
    private val handler = Handler(Looper.getMainLooper())
    private val tasks = listOf("FOLLOW_ME", "PLOWING", "MOWING", "SNOW_REMOVAL")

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

        tvConnBattery = findViewById(R.id.tvConnectionAndBattery)
        tvTaskSafety = findViewById(R.id.tvTaskAndSafety)
        mapView = findViewById(R.id.robotMapView)
        spinnerTask = findViewById(R.id.spinnerTask)

        spinnerTask.adapter = ArrayAdapter(this, android.R.layout.simple_spinner_dropdown_item, tasks)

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

    override fun onResume() {
        super.onResume()
        handler.post(tickRunnable)
    }

    override fun onPause() {
        super.onPause()
        handler.removeCallbacks(tickRunnable)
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
