package com.agroadas.controller

import android.Manifest
import android.annotation.SuppressLint
import android.content.Context
import android.content.Intent
import android.content.pm.PackageManager
import android.graphics.Color
import android.graphics.Point
import android.location.Location
import android.location.LocationManager
import android.net.ConnectivityManager
import android.net.NetworkCapabilities
import android.net.Uri
import android.os.SystemClock
import com.agroadas.controller.visualinit.InitialPositionValidity
import com.agroadas.controller.visualinit.VisualInitActivity
import com.agroadas.controller.visualinit.VisualInitHandoff
import com.agroadas.controller.visualinit.VisualInitSession
import android.os.Bundle
import android.os.Handler
import android.os.Looper
import android.provider.Settings
import android.util.Log
import android.view.View
import android.widget.ArrayAdapter
import android.widget.Button
import android.widget.EditText
import android.widget.FrameLayout
import android.widget.LinearLayout
import android.widget.ProgressBar
import android.widget.Spinner
import android.widget.TextView
import androidx.activity.result.contract.ActivityResultContracts
import androidx.appcompat.app.AppCompatActivity
import androidx.core.content.ContextCompat
import com.google.android.gms.common.ConnectionResult
import com.google.android.gms.common.GoogleApiAvailability
import com.google.android.gms.location.FusedLocationProviderClient
import com.google.android.gms.location.LocationCallback
import com.google.android.gms.location.LocationRequest
import com.google.android.gms.location.LocationResult
import com.google.android.gms.location.LocationServices
import com.google.android.gms.location.Priority
import com.google.android.gms.maps.CameraUpdateFactory
import com.google.android.gms.maps.GoogleMap
import com.google.android.gms.maps.MapsInitializer
import com.google.android.gms.maps.OnMapReadyCallback
import com.google.android.gms.maps.SupportMapFragment
import com.google.android.gms.maps.model.BitmapDescriptorFactory
import com.google.android.gms.maps.model.LatLng
import com.google.android.gms.maps.model.Marker
import com.google.android.gms.maps.model.MarkerOptions
import androidx.appcompat.app.AlertDialog
import com.google.android.gms.maps.model.Circle
import com.google.android.gms.maps.model.CircleOptions
import com.google.android.gms.maps.model.Polygon
import com.google.android.gms.maps.model.PolygonOptions
import com.google.android.gms.maps.model.Polyline
import com.google.android.gms.maps.model.PolylineOptions
import java.io.File
import java.security.MessageDigest
import java.util.Locale

class MainActivity : AppCompatActivity(), OnMapReadyCallback {

    private enum class Section { HOME, MAP, CAMERA, TASKS, SETTINGS }

    private val simulatedBackend = SimulatedRobotBackend()
    private var tcpBackend: TcpRobotClient? = null
    private var client: RobotClient = simulatedBackend
    private var usingTcp = false
    private var activeSection = Section.HOME

    private val handler = Handler(Looper.getMainLooper())
    private val tasks = listOf("FOLLOW_ME", "PLOWING", "MOWING", "SNOW_REMOVAL")

    // Top bar
    private lateinit var tvConnectionBadge: TextView
    private lateinit var tvBatteryBadge: TextView

    // Sections
    private lateinit var sectionHome: View
    private lateinit var sectionMap: View
    private lateinit var sectionCamera: View
    private lateinit var sectionTasks: View
    private lateinit var sectionSettings: View

    // Navigation buttons
    private lateinit var navHome: Button
    private lateinit var navMap: Button
    private lateinit var navCamera: Button
    private lateinit var navTasks: Button
    private lateinit var navSettings: Button

    // Home widgets
    private lateinit var tractor3dView: Tractor3DView
    private lateinit var tvHomeModePill: TextView
    private lateinit var tvHomeTask: TextView
    private lateinit var tvHomeState: TextView
    private lateinit var homeProgressRow: LinearLayout
    private lateinit var pbMissionProgress: ProgressBar
    private lateinit var tvHomeProgressPct: TextView

    // Map widgets & state
    private lateinit var tvMapStatusBanner: TextView
    private lateinit var tvMapGpsLegend: TextView
    private lateinit var locationActionRow: LinearLayout
    private lateinit var tvLocationActionMessage: TextView
    private lateinit var btnEnableLocationSettings: Button
    private lateinit var googleMapContainer: FrameLayout
    private lateinit var mapDrawingOverlay: MapDrawingOverlayView
    private lateinit var robotMapView: RobotMapView
    private lateinit var tvWorkAreaSummary: TextView
    private lateinit var btnToggleDrawMode: Button
    private lateinit var btnConfirmArea: Button
    private lateinit var btnToggleMapType: Button
    private lateinit var btnToggleMapFallback: Button

    private lateinit var mapControllerState: MapControllerState
    private val workAreaSession = WorkAreaSession()
    private var geoAnchor: GeoAnchor = GeoAnchor.DEFAULT
    private var googleMap: GoogleMap? = null
    private var workAreaPolygon: Polygon? = null // confirmed area
    private var draftPolygon: Polygon? = null
    private var draftPolyline: Polyline? = null
    private var draftStartCircle: Circle? = null
    private var plannedRoutePolyline: Polyline? = null
    private var transitRoutePolyline: Polyline? = null
    private var trajectoryPolyline: Polyline? = null
    private var robotMarker: Marker? = null
    private var visualInitMarker: Marker? = null
    private val visualInitSession = VisualInitSession()
    private lateinit var tvVisualInitStatus: TextView
    private var lastUserLocation: GeoPoint? = null
    private var hasCenteredOnUserFix = false
    private var mapFragmentAttached = false
    private var locationUpdatesActive = false
    private lateinit var fusedLocationClient: FusedLocationProviderClient
    private lateinit var workAreaStorageFile: File

    private val locationCallback = object : LocationCallback() {
        override fun onLocationResult(result: LocationResult) {
            handleNewLocation(result.lastLocation, recenterIfFirst = true)
        }
    }

    private val tileLoadWatchdogRunnable = Runnable {
        if (mapControllerState.mode == MapRenderMode.GOOGLE_MAPS && !mapControllerState.mapTilesLoaded) {
            val online = isNetworkConnected()
            mapControllerState.onGoogleMapTileLoadTimeout(online)
            Log.w(
                MAP_DIAG_TAG,
                "Google Maps tile-load watchdog fired after ${TILE_WATCHDOG_MS}ms " +
                    "(online=$online, renderer=${mapControllerState.mapsRendererName}, " +
                    "pkg=$packageName, sha1=${mapControllerState.runtimeSigningSha1}). " +
                    "Inspect Logcat tag 'Google Maps Android API' for authorization/billing/restriction errors."
            )
            refreshMapUi()
            refreshSettingsDiagnostics()
        }
    }

    // Camera / Video recording widgets
    private lateinit var tvRecordingStatus: TextView
    private lateinit var tvRecordingTimer: TextView
    private lateinit var pbRecordingBusy: ProgressBar
    private lateinit var btnRecordToggle: Button
    private lateinit var tvRecordingMeta: TextView

    // Tasks & Settings widgets
    private lateinit var spinnerTask: Spinner
    private lateinit var tvDetailedTelemetry: TextView
    private lateinit var etServerAddress: EditText
    private lateinit var btnToggleBackend: Button
    private lateinit var tvSettingsDiagnostics: TextView

    private val locationPermissionLauncher = registerForActivityResult(
        ActivityResultContracts.RequestMultiplePermissions()
    ) { grants ->
        val granted = grants[Manifest.permission.ACCESS_FINE_LOCATION] == true ||
            grants[Manifest.permission.ACCESS_COARSE_LOCATION] == true
        mapControllerState.onLocationPermissionResult(granted)
        syncLocationStateAndAcquire(requestPermissionIfNeeded = false)
        refreshMapUi()
        refreshSettingsDiagnostics()
    }

    private val visualInitLauncher = registerForActivityResult(
        ActivityResultContracts.StartActivityForResult()
    ) { res ->
        val pending = VisualInitHandoff.pending
        VisualInitHandoff.pending = null
        if (res.resultCode == RESULT_OK && pending != null) {
            // Phone-side record only: not sent to the robot, not consulted by PreflightGate.
            if (visualInitSession.confirm(pending, SystemClock.elapsedRealtime(), client.currentTelemetry())) {
                val gp = GeoPoint(pending.latitudeDeg!!, pending.longitudeDeg!!)
                googleMap?.animateCamera(CameraUpdateFactory.newLatLngZoom(LatLng(gp.lat, gp.lng), 20.0f))
            }
        }
        refreshVisualInitUi(client.currentTelemetry())
        renderGoogleMapOverlays(client.currentTelemetry())
    }

    private val tickRunnable = object : Runnable {
        override fun run() {
            client.tick(0.1f)
            renderTelemetry(client.currentTelemetry())
            renderRecordingState(client.currentRecordingState())
            handler.postDelayed(this, 100L)
        }
    }

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        setContentView(R.layout.activity_main)

        fusedLocationClient = LocationServices.getFusedLocationProviderClient(this)
        workAreaStorageFile = File(File(filesDir, "agroadas"), "work_area.json")
        WorkAreaPersistence.loadFromFile(workAreaStorageFile)?.let { saved ->
            if (workAreaSession.restoreConfirmed(saved.vertices)) {
                geoAnchor = saved.anchor
            }
        }
        val playStatus = try {
            GoogleApiAvailability.getInstance().isGooglePlayServicesAvailable(this)
        } catch (_: Exception) {
            ConnectionResult.SERVICE_MISSING
        }
        val playAvailable = playStatus == ConnectionResult.SUCCESS
        mapControllerState = MapControllerState(
            apiKeyConfigured = BuildConfig.MAPS_API_KEY_CONFIGURED,
            playServicesAvailable = playAvailable
        )
        val sha1 = readRuntimeSigningSha1()
        mapControllerState.updateDiagnosticsContext(
            networkAvailable = isNetworkConnected(),
            signingSha1 = sha1
        )
        logRedactedMapDiagnostics(playStatus, sha1)

        if (playAvailable && BuildConfig.MAPS_API_KEY_CONFIGURED) {
            try {
                MapsInitializer.initialize(applicationContext, MapsInitializer.Renderer.LATEST) { renderer ->
                    Log.i(MAP_DIAG_TAG, "MapsInitializer completed: renderer=$renderer")
                    mapControllerState.updateDiagnosticsContext(rendererName = renderer.name)
                    runOnUiThread { refreshSettingsDiagnostics() }
                }
            } catch (e: Exception) {
                Log.e(MAP_DIAG_TAG, "MapsInitializer failed: ${e.message}", e)
                mapControllerState.updateDiagnosticsContext(rendererName = "INIT_ERROR: ${e.message}")
            }
        }

        bindViews()
        setupNavigation()
        setupControls()
        setupMapDrawingOverlay()
        selectSection(Section.HOME)
        refreshMapUi()
        refreshSettingsDiagnostics()
    }

    private fun bindViews() {
        tvConnectionBadge = findViewById(R.id.tvConnectionBadge)
        tvBatteryBadge = findViewById(R.id.tvBatteryBadge)

        sectionHome = findViewById(R.id.sectionHome)
        sectionMap = findViewById(R.id.sectionMap)
        sectionCamera = findViewById(R.id.sectionCamera)
        sectionTasks = findViewById(R.id.sectionTasks)
        sectionSettings = findViewById(R.id.sectionSettings)

        navHome = findViewById(R.id.navHome)
        navMap = findViewById(R.id.navMap)
        navCamera = findViewById(R.id.navCamera)
        navTasks = findViewById(R.id.navTasks)
        navSettings = findViewById(R.id.navSettings)

        tractor3dView = findViewById(R.id.tractor3dView)
        tvHomeModePill = findViewById(R.id.tvHomeModePill)
        tvHomeTask = findViewById(R.id.tvHomeTask)
        tvHomeState = findViewById(R.id.tvHomeState)
        homeProgressRow = findViewById(R.id.homeProgressRow)
        pbMissionProgress = findViewById(R.id.pbMissionProgress)
        tvHomeProgressPct = findViewById(R.id.tvHomeProgressPct)

        tvMapStatusBanner = findViewById(R.id.tvMapStatusBanner)
        tvMapGpsLegend = findViewById(R.id.tvMapGpsLegend)
        locationActionRow = findViewById(R.id.locationActionRow)
        tvLocationActionMessage = findViewById(R.id.tvLocationActionMessage)
        btnEnableLocationSettings = findViewById(R.id.btnEnableLocationSettings)
        googleMapContainer = findViewById(R.id.googleMapContainer)
        mapDrawingOverlay = findViewById(R.id.mapDrawingOverlay)
        robotMapView = findViewById(R.id.robotMapView)
        tvWorkAreaSummary = findViewById(R.id.tvWorkAreaSummary)
        btnToggleDrawMode = findViewById(R.id.btnToggleDrawMode)
        btnConfirmArea = findViewById(R.id.btnConfirmArea)
        btnToggleMapType = findViewById(R.id.btnToggleMapType)
        btnToggleMapFallback = findViewById(R.id.btnToggleMapFallback)

        tvRecordingStatus = findViewById(R.id.tvRecordingStatus)
        tvRecordingTimer = findViewById(R.id.tvRecordingTimer)
        pbRecordingBusy = findViewById(R.id.pbRecordingBusy)
        btnRecordToggle = findViewById(R.id.btnRecordToggle)
        tvRecordingMeta = findViewById(R.id.tvRecordingMeta)

        spinnerTask = findViewById(R.id.spinnerTask)
        tvDetailedTelemetry = findViewById(R.id.tvDetailedTelemetry)
        etServerAddress = findViewById(R.id.etServerAddress)
        btnToggleBackend = findViewById(R.id.btnToggleBackend)
        tvSettingsDiagnostics = findViewById(R.id.tvSettingsDiagnostics)

        spinnerTask.adapter = ArrayAdapter(this, android.R.layout.simple_spinner_dropdown_item, tasks)
    }

    private fun setupNavigation() {
        navHome.setOnClickListener { selectSection(Section.HOME) }
        navMap.setOnClickListener { selectSection(Section.MAP) }
        navCamera.setOnClickListener { selectSection(Section.CAMERA) }
        navTasks.setOnClickListener { selectSection(Section.TASKS) }
        navSettings.setOnClickListener { selectSection(Section.SETTINGS) }

        findViewById<Button>(R.id.btnHomeOpenMap).setOnClickListener {
            selectSection(Section.MAP)
        }
        findViewById<Button>(R.id.btnHomeCaptureShortcut).setOnClickListener {
            selectSection(Section.CAMERA)
        }
    }

    private fun setupControls() {
        btnToggleBackend.setOnClickListener {
            if (usingTcp) switchToSimulated() else switchToTcp()
            refreshSettingsDiagnostics()
        }

        findViewById<Button>(R.id.btnStart).setOnClickListener {
            val selected = tasks[spinnerTask.selectedItemPosition]
            val telemetry = client.currentTelemetry()
            if (selected == "FOLLOW_ME") {
                if (usingTcp && !telemetry.connected) {
                    tvWorkAreaSummary.text = "Preflight Blocked: ROBOT DISCONNECTED"
                    return@setOnClickListener
                }
                client.startFollowMe()
            } else {
                val metricPoly = activeMetricWorkArea()
                if (usingTcp) {
                    val report = evaluateCurrentPreflight(telemetry, metricPoly, selected)
                    if (!report.authorizedToStart) {
                        tvWorkAreaSummary.text = "Preflight Blocked: ${report.statusBanner} — ${report.detail}"
                        return@setOnClickListener
                    }
                } else {
                    val covCheck = PolygonCoveragePlanner.generatePlan(
                        metricPoly, CoveragePlannerConfig.forTask(selected)
                    )
                    if (!covCheck.valid) {
                        tvWorkAreaSummary.text = "Invalid Work Area: ${covCheck.error}"
                        return@setOnClickListener
                    }
                }
                client.startCoverage(selected, metricPoly)
            }
        }
        findViewById<Button>(R.id.btnPause).setOnClickListener { client.pause() }
        findViewById<Button>(R.id.btnCancel).setOnClickListener { client.cancel() }
        findViewById<Button>(R.id.btnRestart).setOnClickListener {
            client.requestAuthorizedRestart("AGROADAS_AUTHORIZED_RESET")
        }
        findViewById<Button>(R.id.btnStop).setOnClickListener {
            client.sendImmediateStop()
        }

        btnRecordToggle.setOnClickListener { toggleVideoRecording() }

        btnToggleDrawMode.setOnClickListener {
            if (mapControllerState.mode == MapRenderMode.GOOGLE_MAPS) {
                val next = !workAreaSession.drawingModeEnabled
                workAreaSession.setDrawingMode(next)
                mapDrawingOverlay.drawingEnabled = next
                refreshMapUi()
            }
        }
        btnConfirmArea.setOnClickListener {
            val validation = workAreaSession.validate()
            if (validation.valid && workAreaSession.confirm()) {
                mapDrawingOverlay.drawingEnabled = false
                if (workAreaSession.confirmedVertices.isNotEmpty()) {
                    val first = workAreaSession.confirmedVertices.first()
                    geoAnchor = GeoAnchor(first.lat, first.lng)
                    try {
                        WorkAreaPersistence.saveToFile(
                            workAreaStorageFile,
                            PersistedWorkArea(
                                vertices = workAreaSession.confirmedVertices,
                                anchor = geoAnchor,
                                areaSqMeters = GeoAreaCalculator.computeAreaSqMeters(workAreaSession.confirmedVertices),
                                savedAtMs = System.currentTimeMillis()
                            )
                        )
                    } catch (_: Exception) {
                    }
                }
                refreshMapUi()
                renderGoogleMapOverlays(client.currentTelemetry())
            } else {
                tvWorkAreaSummary.text = "Invalid Work Area: ${validation.reason}"
            }
        }
        findViewById<Button>(R.id.btnUndoAreaPoint).setOnClickListener {
            if (mapControllerState.mode == MapRenderMode.GOOGLE_MAPS) {
                workAreaSession.undo()
                refreshMapUi()
                renderGoogleMapOverlays(client.currentTelemetry())
            }
        }
        findViewById<Button>(R.id.btnClearArea).setOnClickListener {
            if (workAreaSession.hasDraft || !workAreaSession.hasConfirmedArea) {
                // Draft only: the confirmed/persisted work area is never touched here.
                workAreaSession.clear()
                mapDrawingOverlay.drawingEnabled = workAreaSession.drawingModeEnabled
                removeDraftOverlays()
                refreshMapUi()
                renderGoogleMapOverlays(client.currentTelemetry())
            } else {
                AlertDialog.Builder(this)
                    .setTitle("Delete saved work area?")
                    .setMessage("This removes the confirmed work area from the map and from storage.")
                    .setNegativeButton("Keep", null)
                    .setPositiveButton("Delete") { _, _ -> deleteConfirmedWorkArea() }
                    .show()
            }
        }
        btnToggleMapType.setOnClickListener {
            val style = mapControllerState.toggleLayerStyle()
            googleMap?.mapType = if (style == MapLayerStyle.SATELLITE) {
                GoogleMap.MAP_TYPE_HYBRID
            } else {
                GoogleMap.MAP_TYPE_NORMAL
            }
            refreshMapUi()
            renderGoogleMapOverlays(client.currentTelemetry())
            refreshSettingsDiagnostics()
        }
        tvVisualInitStatus = findViewById(R.id.tvVisualInitStatus)
        findViewById<Button>(R.id.btnVisualInit).setOnClickListener {
            visualInitLauncher.launch(Intent(this, VisualInitActivity::class.java))
        }
        findViewById<Button>(R.id.btnRecenterMap).setOnClickListener {
            recenterGoogleMap()
        }
        btnToggleMapFallback.setOnClickListener {
            val useFallback = mapControllerState.mode == MapRenderMode.GOOGLE_MAPS
            mapControllerState.selectManualFallback(useFallback)
            if (!useFallback) {
                ensureGoogleMapAttached()
            }
            refreshMapUi()
            refreshSettingsDiagnostics()
        }
        btnEnableLocationSettings.setOnClickListener {
            if (mapControllerState.shouldShowEnableLocationAction()) {
                mapControllerState.markLocationSettingsPromptOffered()
                try {
                    startActivity(Intent(Settings.ACTION_LOCATION_SOURCE_SETTINGS))
                } catch (_: Exception) {
                }
            } else if (mapControllerState.shouldShowPermissionSettingsAction()) {
                try {
                    val intent = Intent(
                        Settings.ACTION_APPLICATION_DETAILS_SETTINGS,
                        Uri.fromParts("package", packageName, null)
                    )
                    startActivity(intent)
                } catch (_: Exception) {
                }
            }
        }
    }

    private fun deleteConfirmedWorkArea() {
        workAreaSession.clearConfirmed()
        robotMapView.clearDrawnWorkArea()
        try {
            if (workAreaStorageFile.exists()) workAreaStorageFile.delete()
        } catch (_: Exception) {
        }
        workAreaPolygon?.remove()
        workAreaPolygon = null
        refreshMapUi()
        renderGoogleMapOverlays(client.currentTelemetry())
    }

    private fun removeDraftOverlays() {
        draftPolygon?.remove(); draftPolygon = null
        draftPolyline?.remove(); draftPolyline = null
        draftStartCircle?.remove(); draftStartCircle = null
    }

    private fun setupMapDrawingOverlay() {
        mapDrawingOverlay.listener = object : MapDrawingOverlayView.Listener {
            override fun onDrawStart(screenX: Float, screenY: Float) {
                workAreaSession.beginStroke()
                addPointFromOverlay(screenX, screenY, enforceSpacing = false)
            }

            override fun onDrawMove(screenX: Float, screenY: Float) {
                addPointFromOverlay(screenX, screenY, enforceSpacing = true)
            }

            override fun onDrawEnd() {
                refreshMapUi()
                renderGoogleMapOverlays(client.currentTelemetry())
            }
        }
    }

    private fun addPointFromOverlay(screenX: Float, screenY: Float, enforceSpacing: Boolean) {
        val gMap = googleMap ?: return
        val projector = ScreenToGeoProjector { sx, sy ->
            val latLng = gMap.projection.fromScreenLocation(Point(sx.toInt(), sy.toInt()))
            GeoPoint(latLng.latitude, latLng.longitude)
        }
        if (workAreaSession.addPointFromScreen(screenX, screenY, projector, enforceSpacing)) {
            refreshMapUi()
            renderGoogleMapOverlays(client.currentTelemetry())
        }
    }

    private fun selectSection(section: Section) {
        activeSection = section
        sectionHome.visibility = if (section == Section.HOME) View.VISIBLE else View.GONE
        sectionMap.visibility = if (section == Section.MAP) View.VISIBLE else View.GONE
        sectionCamera.visibility = if (section == Section.CAMERA) View.VISIBLE else View.GONE
        sectionTasks.visibility = if (section == Section.TASKS) View.VISIBLE else View.GONE
        sectionSettings.visibility = if (section == Section.SETTINGS) View.VISIBLE else View.GONE

        val activeTint = Color.parseColor("#2E5E46")
        val inactiveTint = Color.parseColor("#1E2B35")
        navHome.setBackgroundColor(if (section == Section.HOME) activeTint else inactiveTint)
        navMap.setBackgroundColor(if (section == Section.MAP) activeTint else inactiveTint)
        navCamera.setBackgroundColor(if (section == Section.CAMERA) activeTint else inactiveTint)
        navTasks.setBackgroundColor(if (section == Section.TASKS) activeTint else inactiveTint)
        navSettings.setBackgroundColor(if (section == Section.SETTINGS) activeTint else inactiveTint)

        if (section == Section.HOME) {
            tractor3dView.onHostResume()
        } else {
            tractor3dView.onHostPause()
        }

        if (section == Section.MAP) {
            syncLocationStateAndAcquire(requestPermissionIfNeeded = true)
            ensureGoogleMapAttached()
            refreshMapUi()
            refreshSettingsDiagnostics()
        } else {
            stopLocationUpdates()
        }
    }

    private fun hasLocationPermission(): Boolean {
        val fineGranted = ContextCompat.checkSelfPermission(
            this, Manifest.permission.ACCESS_FINE_LOCATION
        ) == PackageManager.PERMISSION_GRANTED
        val coarseGranted = ContextCompat.checkSelfPermission(
            this, Manifest.permission.ACCESS_COARSE_LOCATION
        ) == PackageManager.PERMISSION_GRANTED
        return fineGranted || coarseGranted
    }

    private fun isDeviceLocationEnabled(): Boolean {
        return try {
            val lm = getSystemService(Context.LOCATION_SERVICE) as? LocationManager
            lm?.isLocationEnabled == true
        } catch (_: Exception) {
            false
        }
    }

    private fun isNetworkConnected(): Boolean {
        return try {
            val cm = getSystemService(Context.CONNECTIVITY_SERVICE) as? ConnectivityManager
            val network = cm?.activeNetwork ?: return false
            val caps = cm.getNetworkCapabilities(network) ?: return false
            caps.hasCapability(NetworkCapabilities.NET_CAPABILITY_INTERNET)
        } catch (_: Exception) {
            false
        }
    }

    @Suppress("DEPRECATION")
    private fun readRuntimeSigningSha1(): String? {
        return try {
            val pkgInfo = packageManager.getPackageInfo(
                packageName,
                PackageManager.GET_SIGNING_CERTIFICATES
            )
            val sig = pkgInfo.signingInfo?.apkContentsSigners?.firstOrNull() ?: return null
            val digest = MessageDigest.getInstance("SHA-1").digest(sig.toByteArray())
            digest.joinToString(":") { String.format(Locale.US, "%02X", it) }
        } catch (_: Exception) {
            null
        }
    }

    private fun logRedactedMapDiagnostics(playStatus: Int, sha1: String?) {
        val metaKey = try {
            val ai = packageManager.getApplicationInfo(packageName, PackageManager.GET_META_DATA)
            ai.metaData?.getString("com.google.android.geo.API_KEY").orEmpty()
        } catch (_: Exception) {
            ""
        }
        val redactedKey = if (metaKey.length >= 4) {
            "${metaKey.take(4)}***(len=${metaKey.length})"
        } else if (metaKey.isNotEmpty()) {
            "***(len=${metaKey.length})"
        } else {
            "EMPTY"
        }
        Log.i(
            MAP_DIAG_TAG,
            "MapDiagnostics: pkg=$packageName apiKeyConfigured=${BuildConfig.MAPS_API_KEY_CONFIGURED} " +
                "manifestKey=$redactedKey playServicesStatus=$playStatus " +
                "online=${isNetworkConnected()} sha1=${sha1 ?: "UNKNOWN"}"
        )
    }

    @SuppressLint("MissingPermission")
    private fun syncLocationStateAndAcquire(requestPermissionIfNeeded: Boolean) {
        val permGranted = hasLocationPermission()
        val serviceEnabled = isDeviceLocationEnabled()
        mapControllerState.syncPermissionAndServiceState(permGranted, serviceEnabled)

        if (!permGranted) {
            stopLocationUpdates()
            try {
                googleMap?.isMyLocationEnabled = false
            } catch (_: SecurityException) {
            }
            if (requestPermissionIfNeeded &&
                mapControllerState.locationPermission == LocationPermissionState.NOT_REQUESTED
            ) {
                locationPermissionLauncher.launch(
                    arrayOf(
                        Manifest.permission.ACCESS_FINE_LOCATION,
                        Manifest.permission.ACCESS_COARSE_LOCATION
                    )
                )
            }
            return
        }

        if (!serviceEnabled) {
            stopLocationUpdates()
            try {
                googleMap?.isMyLocationEnabled = false
            } catch (_: SecurityException) {
            }
            return
        }

        enableMyLocationAndCenter()
        if (activeSection == Section.MAP) {
            startLocationUpdates()
        }
    }

    private fun ensureGoogleMapAttached() {
        if (mapControllerState.mode != MapRenderMode.GOOGLE_MAPS || mapFragmentAttached) return
        try {
            val existing = supportFragmentManager.findFragmentByTag("agroadas_gmap") as? SupportMapFragment
            val fragment = existing ?: SupportMapFragment.newInstance().also {
                supportFragmentManager.beginTransaction()
                    .replace(R.id.googleMapContainer, it, "agroadas_gmap")
                    .commitNowAllowingStateLoss()
            }
            mapFragmentAttached = true
            fragment.getMapAsync(this)
        } catch (e: Exception) {
            mapControllerState.onGoogleMapLoadError(e.message ?: "Fragment error")
            refreshMapUi()
        }
    }

    override fun onMapReady(map: GoogleMap) {
        googleMap = map
        try {
            map.mapType = if (mapControllerState.layerStyle == MapLayerStyle.SATELLITE) {
                GoogleMap.MAP_TYPE_HYBRID
            } else {
                GoogleMap.MAP_TYPE_NORMAL
            }
            map.uiSettings.isZoomControlsEnabled = true
            map.uiSettings.isCompassEnabled = true
            map.uiSettings.isZoomGesturesEnabled = true
            map.uiSettings.isScrollGesturesEnabled = true
            map.uiSettings.isRotateGesturesEnabled = true
            map.uiSettings.isMyLocationButtonEnabled = false
            map.moveCamera(
                CameraUpdateFactory.newLatLngZoom(
                    LatLng(geoAnchor.originLat, geoAnchor.originLng), 18.5f
                )
            )
            mapControllerState.onGoogleMapReady()
            handler.removeCallbacks(tileLoadWatchdogRunnable)
            handler.postDelayed(tileLoadWatchdogRunnable, TILE_WATCHDOG_MS)
            map.setOnMapLoadedCallback {
                handler.removeCallbacks(tileLoadWatchdogRunnable)
                Log.i(MAP_DIAG_TAG, "GoogleMap.onMapLoaded fired (layer=${mapControllerState.layerStyle})")
                mapControllerState.onGoogleMapTilesLoaded()
                refreshMapUi()
                refreshSettingsDiagnostics()
            }
            syncLocationStateAndAcquire(requestPermissionIfNeeded = false)
            renderGoogleMapOverlays(client.currentTelemetry())
        } catch (e: Exception) {
            Log.e(MAP_DIAG_TAG, "onMapReady failed: ${e.message}", e)
            mapControllerState.onGoogleMapLoadError(e.message ?: "Map init failed")
        }
        refreshMapUi()
        refreshSettingsDiagnostics()
    }

    @SuppressLint("MissingPermission")
    private fun enableMyLocationAndCenter() {
        val gMap = googleMap
        if (!hasLocationPermission() || !isDeviceLocationEnabled()) return
        try {
            gMap?.isMyLocationEnabled = true
            fusedLocationClient.lastLocation.addOnSuccessListener { loc ->
                if (loc != null) {
                    handleNewLocation(loc, recenterIfFirst = true)
                } else {
                    fusedLocationClient.getCurrentLocation(Priority.PRIORITY_HIGH_ACCURACY, null)
                        .addOnSuccessListener { fresh ->
                            handleNewLocation(fresh, recenterIfFirst = true)
                        }
                }
            }
        } catch (_: SecurityException) {
            syncLocationStateAndAcquire(requestPermissionIfNeeded = false)
        } catch (_: Exception) {
        }
    }

    private fun handleNewLocation(loc: Location?, recenterIfFirst: Boolean) {
        if (loc == null) return
        val acc = if (loc.hasAccuracy()) loc.accuracy else null
        mapControllerState.onGpsFixUpdated(loc.latitude, loc.longitude, acc)
        if (!mapControllerState.hasValidLocationFix) return
        val gp = GeoPoint(loc.latitude, loc.longitude)
        lastUserLocation = gp
        if (!workAreaSession.confirmed && workAreaSession.vertices.isEmpty()) {
            geoAnchor = GeoAnchor(gp.lat, gp.lng)
        }
        if (recenterIfFirst && !hasCenteredOnUserFix) {
            hasCenteredOnUserFix = true
            googleMap?.animateCamera(CameraUpdateFactory.newLatLngZoom(LatLng(gp.lat, gp.lng), 19.0f))
        }
        refreshMapUi()
        refreshSettingsDiagnostics()
    }

    @SuppressLint("MissingPermission")
    private fun startLocationUpdates() {
        if (locationUpdatesActive || !hasLocationPermission() || !isDeviceLocationEnabled()) return
        try {
            val req = LocationRequest.Builder(Priority.PRIORITY_HIGH_ACCURACY, 3000L)
                .setMinUpdateIntervalMillis(1500L)
                .build()
            fusedLocationClient.requestLocationUpdates(req, locationCallback, Looper.getMainLooper())
            locationUpdatesActive = true
        } catch (_: SecurityException) {
            locationUpdatesActive = false
            syncLocationStateAndAcquire(requestPermissionIfNeeded = false)
        } catch (_: Exception) {
            locationUpdatesActive = false
        }
    }

    private fun stopLocationUpdates() {
        if (!locationUpdatesActive) return
        try {
            fusedLocationClient.removeLocationUpdates(locationCallback)
        } catch (_: Exception) {
        }
        locationUpdatesActive = false
    }

    private fun recenterGoogleMap() {
        val gMap = googleMap ?: return
        syncLocationStateAndAcquire(requestPermissionIfNeeded = false)
        if (mapControllerState.locationState == LocationServiceState.FIX_AVAILABLE && lastUserLocation != null) {
            val pos = lastUserLocation!!
            gMap.animateCamera(CameraUpdateFactory.newLatLngZoom(LatLng(pos.lat, pos.lng), 19.0f))
            return
        }
        if (mapControllerState.locationState == LocationServiceState.WAITING_FOR_FIX) {
            hasCenteredOnUserFix = false
            enableMyLocationAndCenter()
            return
        }
        val target = lastUserLocation ?: workAreaSession.localPoseToGeo(
            client.currentTelemetry().x, client.currentTelemetry().y, geoAnchor
        )
        gMap.animateCamera(CameraUpdateFactory.newLatLngZoom(LatLng(target.lat, target.lng), 19.0f))
    }

    private fun activeMetricWorkArea(): List<Point2D> {
        if (mapControllerState.mode == MapRenderMode.GOOGLE_MAPS && workAreaSession.confirmedVertices.size >= 3) {
            return workAreaSession.toLocalMetricPolygon(geoAnchor)
        }
        return robotMapView.getDrawnWorkArea()
    }

    private fun currentRobotPositionSource(t: TelemetrySnapshot): RobotPositionSource = when {
        !usingTcp -> RobotPositionSource.SIMULATED
        t.connected && t.localization.hasPose2d && t.localization.status == "RELATIVE_POSE_2D" ->
            RobotPositionSource.LOCAL_ODOMETRY_ANCHORED
        else -> RobotPositionSource.UNKNOWN
    }

    private fun buildPhoneWorkAreaContext(workAreaMetric: List<Point2D>): PhoneWorkAreaContext {
        val phoneGeo = lastUserLocation
        if (phoneGeo == null || !mapControllerState.hasValidLocationFix || workAreaMetric.size < 3) {
            return PhoneWorkAreaContext(phoneGpsAvailable = false)
        }
        val phoneLocal = geoAnchor.geoToLocal(phoneGeo)
        val minDist = PolygonCoveragePlanner.distancePointToPolygon(phoneLocal, workAreaMetric)
        val maxDist = workAreaMetric.maxOf {
            kotlin.math.hypot((it.x - phoneLocal.x).toDouble(), (it.y - phoneLocal.y).toDouble())
        }
        return PhoneWorkAreaContext(
            phoneGpsAvailable = true,
            phoneToWorkAreaMinM = minDist,
            phoneToWorkAreaMaxM = maxDist,
            phoneGpsUncertaintyM = mapControllerState.gpsAccuracyMeters?.toDouble() ?: 5.0
        )
    }

    private fun evaluateCurrentPreflight(
        t: TelemetrySnapshot,
        workAreaMetric: List<Point2D>,
        task: String
    ): PreflightReport = PreflightGate.evaluate(
        telemetry = t,
        workAreaMetric = workAreaMetric,
        task = task,
        phoneContext = buildPhoneWorkAreaContext(workAreaMetric),
        obstacleMapVerified = false
    )

    private fun refreshMapUi() {
        tvMapStatusBanner.text = mapControllerState.statusBanner
        tvMapGpsLegend.text =
            "${mapControllerState.gpsAccuracyLabel()} | Area: Yellow/Green | Route: Blue | Trajectory: Bright Green"

        when {
            mapControllerState.shouldShowEnableLocationAction() -> {
                locationActionRow.visibility = View.VISIBLE
                tvLocationActionMessage.text =
                    "Device Location Service (GPS) is OFF. Enable GPS to center on your phone, or pan manually."
                btnEnableLocationSettings.text = "Enable GPS"
            }
            mapControllerState.shouldShowPermissionSettingsAction() -> {
                locationActionRow.visibility = View.VISIBLE
                tvLocationActionMessage.text =
                    if (mapControllerState.locationState == LocationServiceState.PERMISSION_REVOKED) {
                        "Location permission was revoked. Re-enable it in App Settings or pan manually."
                    } else {
                        "Location permission denied. Grant access in App Settings or pan manually."
                    }
                btnEnableLocationSettings.text = "App Permissions"
            }
            else -> {
                locationActionRow.visibility = View.GONE
            }
        }

        val showGoogle = mapControllerState.mode == MapRenderMode.GOOGLE_MAPS
        googleMapContainer.visibility = if (showGoogle) View.VISIBLE else View.GONE
        mapDrawingOverlay.visibility = if (showGoogle) View.VISIBLE else View.GONE
        robotMapView.visibility = if (showGoogle) View.GONE else View.VISIBLE

        btnToggleMapType.isEnabled = showGoogle
        btnToggleMapType.text = if (mapControllerState.layerStyle == MapLayerStyle.SATELLITE) {
            "View: Satellite"
        } else {
            "View: Standard"
        }
        btnToggleMapFallback.text = if (showGoogle) "Use Local Grid" else "Use Google Maps"
        btnToggleDrawMode.text = if (workAreaSession.drawingModeEnabled) "Drawing ON" else "Select Area"
        btnToggleDrawMode.setBackgroundColor(
            Color.parseColor(if (workAreaSession.drawingModeEnabled) "#E65100" else "#2E5E46")
        )
        val validation = workAreaSession.validate()
        btnConfirmArea.isEnabled = workAreaSession.canConfirm()
        findViewById<Button>(R.id.btnUndoAreaPoint).isEnabled = workAreaSession.canUndo
        findViewById<Button>(R.id.btnClearArea).isEnabled =
            workAreaSession.hasDraft || workAreaSession.hasConfirmedArea

        val pts = workAreaSession.vertices.size
        val status = when {
            workAreaSession.confirmed -> "Confirmed & saved"
            workAreaSession.hasDraft && pts >= 3 && !validation.valid -> validation.reason
            workAreaSession.drawingModeEnabled -> "Drawing..."
            pts >= 3 && !validation.valid -> validation.reason
            pts >= 3 -> "Ready to confirm"
            else -> "Tap Select Area to draw"
        }
        tvWorkAreaSummary.text = String.format(
            Locale.US,
            "Work Area: %s · %d pts · %s",
            workAreaSession.formattedArea(), pts, status
        )
    }

    private fun renderGoogleMapOverlays(t: TelemetrySnapshot) {
        val gMap = googleMap ?: return
        if (mapControllerState.mode != MapRenderMode.GOOGLE_MAPS) return

        workAreaPolygon?.remove()
        workAreaPolygon = null
        removeDraftOverlays()
        val confirmedPts = workAreaSession.confirmedVertices
        if (confirmedPts.size >= 3) {
            workAreaPolygon = gMap.addPolygon(
                PolygonOptions()
                    .addAll(confirmedPts.map { LatLng(it.lat, it.lng) })
                    .strokeColor(Color.rgb(76, 175, 80))
                    .strokeWidth(5f)
                    .fillColor(Color.argb(65, 76, 175, 80))
            )
        }
        val draftPts = workAreaSession.draftVertices.map { LatLng(it.lat, it.lng) }
        if (draftPts.size >= 3) {
            draftPolygon = gMap.addPolygon(
                PolygonOptions()
                    .addAll(draftPts)
                    .strokeColor(Color.rgb(255, 202, 40))
                    .strokeWidth(5f)
                    .fillColor(Color.argb(55, 255, 202, 40))
            )
        } else if (draftPts.size == 2) {
            draftPolyline = gMap.addPolyline(
                PolylineOptions().addAll(draftPts).color(Color.rgb(255, 202, 40)).width(5f)
            )
        }
        if (draftPts.isNotEmpty()) {
            draftStartCircle = gMap.addCircle(
                CircleOptions().center(draftPts.first()).radius(0.4)
                    .strokeColor(Color.rgb(255, 202, 40)).fillColor(Color.rgb(255, 202, 40))
            )
        }

        plannedRoutePolyline?.remove()
        transitRoutePolyline?.remove()
        trajectoryPolyline?.remove()
        if (t.transitRoute.size >= 2) {
            val geoTransit = workAreaSession.localRouteToGeo(t.transitRoute, geoAnchor)
                .map { LatLng(it.lat, it.lng) }
            transitRoutePolyline = gMap.addPolyline(
                PolylineOptions().addAll(geoTransit).color(Color.rgb(255, 183, 77)).width(6f)
            )
        }
        if (t.plannedRoute.size >= 2) {
            val geoRoute = workAreaSession.localRouteToGeo(t.plannedRoute, geoAnchor)
                .map { LatLng(it.lat, it.lng) }
            plannedRoutePolyline = gMap.addPolyline(
                PolylineOptions().addAll(geoRoute).color(Color.rgb(66, 165, 245)).width(6f)
            )
        }
        if (t.trajectory.size >= 2) {
            val geoTraj = workAreaSession.localRouteToGeo(t.trajectory, geoAnchor)
                .map { LatLng(it.lat, it.lng) }
            trajectoryPolyline = gMap.addPolyline(
                PolylineOptions().addAll(geoTraj).color(Color.rgb(102, 187, 106)).width(8f)
            )
        }

        val posSource = currentRobotPositionSource(t)
        if (posSource == RobotPositionSource.UNKNOWN) {
            robotMarker?.remove()
            robotMarker = null
        } else {
            val robotGeo = workAreaSession.localPoseToGeo(t.x, t.y, geoAnchor)
            val robotLatLng = LatLng(robotGeo.lat, robotGeo.lng)
            val hue = if (posSource == RobotPositionSource.SIMULATED) {
                BitmapDescriptorFactory.HUE_AZURE
            } else {
                BitmapDescriptorFactory.HUE_GREEN
            }
            val marker = robotMarker
            if (marker == null) {
                robotMarker = gMap.addMarker(
                    MarkerOptions()
                        .position(robotLatLng)
                        .title(posSource.displayLabel)
                        .snippet("${t.task} · ${t.state}")
                        .icon(BitmapDescriptorFactory.defaultMarker(hue))
                )
            } else {
                marker.position = robotLatLng
                marker.title = posSource.displayLabel
                marker.snippet = "${t.task} · ${t.state}"
            }
        }
        renderVisualInitMarker(gMap, t)
    }

    /** Separate marker for the one-shot visual initial position; never the robot's telemetry pose. */
    private fun renderVisualInitMarker(gMap: GoogleMap, t: TelemetrySnapshot) {
        val c = visualInitSession.confirmed
        if (c == null) {
            visualInitMarker?.remove()
            visualInitMarker = null
            return
        }
        val validity = visualInitSession.validity(SystemClock.elapsedRealtime(), t)
        val stale = validity == InitialPositionValidity.POTENTIALLY_STALE
        val pos = LatLng(c.latitudeDeg, c.longitudeDeg)
        val title = if (stale) "Visual initial position (POTENTIALLY STALE)" else "Visual initial position (experimental, user-confirmed)"
        val snippet = "Camera ground-contact estimate; not a tracked robot pose"
        val hue = if (stale) BitmapDescriptorFactory.HUE_ORANGE else BitmapDescriptorFactory.HUE_VIOLET
        val m = visualInitMarker
        if (m == null) {
            visualInitMarker = gMap.addMarker(
                MarkerOptions().position(pos).title(title).snippet(snippet).icon(BitmapDescriptorFactory.defaultMarker(hue))
            )
        } else {
            m.position = pos
            m.title = title
            m.snippet = snippet
            m.setIcon(BitmapDescriptorFactory.defaultMarker(hue))
        }
    }

    private fun refreshVisualInitUi(t: TelemetrySnapshot) {
        if (!::tvVisualInitStatus.isInitialized) return
        val c = visualInitSession.confirmed
        tvVisualInitStatus.text = if (c == null) {
            "Visual init: none (does not affect robot pose or autonomous start)"
        } else {
            val v = visualInitSession.validity(SystemClock.elapsedRealtime(), t)
            String.format(
                Locale.US, "Visual init: %s — %.6f, %.6f (range %.1f m, GPS ±%.1f m). Not used for autonomous start.",
                v.label, c.latitudeDeg, c.longitudeDeg, c.result.rangeM ?: 0.0, c.result.gpsAccuracyM ?: 0.0
            )
        }
    }

    private fun toggleVideoRecording() {
        val current = client.currentRecordingState()
        val updated = if (current.isRecordingActive) {
            client.stopVideoRecording()
        } else {
            client.startVideoRecording()
        }
        renderRecordingState(updated)
    }

    private fun renderRecordingState(state: RecordingState) {
        tvRecordingStatus.text = HomeScreenPresenter.formatRecordingBanner(state)
        pbRecordingBusy.visibility = if (state.isTransitioning) View.VISIBLE else View.GONE
        btnRecordToggle.isEnabled = !state.isTransitioning

        if (state.isRecordingActive) {
            val elapsedMs = state.startedAtMs?.let { System.currentTimeMillis() - it } ?: 0L
            tvRecordingTimer.text = "REC · ${HomeScreenPresenter.formatElapsedTime(elapsedMs)}"
            tvRecordingTimer.setTextColor(Color.parseColor("#EF5350"))
            btnRecordToggle.text = "Stop Recording"
            btnRecordToggle.setBackgroundColor(Color.parseColor("#C62828"))
        } else {
            val finalLabel = state.durationSec?.let {
                HomeScreenPresenter.formatElapsedTime((it * 1000.0).toLong())
            } ?: "00:00"
            tvRecordingTimer.text = "${state.status.name} · $finalLabel"
            tvRecordingTimer.setTextColor(
                Color.parseColor(
                    when (state.status) {
                        RecordingStatus.SAVED -> "#66BB6A"
                        RecordingStatus.FAILED -> "#EF5350"
                        else -> "#CFD8DC"
                    }
                )
            )
            btnRecordToggle.text = if (state.status == RecordingStatus.STOPPING) "Stopping..." else "Record"
            btnRecordToggle.setBackgroundColor(Color.parseColor("#2E6F4E"))
        }

        val storageLabel = if (state.storageLocation == "raspberry_pi") {
            "Raspberry Pi (remote — not stored on phone)"
        } else {
            state.storageLocation
        }
        val sizeKb = if (state.sizeBytes > 0L) String.format(Locale.US, "%.1f KB", state.sizeBytes / 1024.0) else "—"
        val durLabel = state.durationSec?.let { String.format(Locale.US, "%.1f s", it) } ?: "—"
        tvRecordingMeta.text = buildString {
            appendLine("Storage: $storageLabel")
            appendLine("Filename: ${state.filename ?: "—"}")
            appendLine("Duration: $durLabel | Size: $sizeKb")
            append("Path on Raspberry Pi: ${state.videoPath ?: "—"}")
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
        btnToggleBackend.text = "Switch to Simulated"
    }

    private fun switchToSimulated() {
        tcpBackend?.disconnect()
        tcpBackend = null
        client = simulatedBackend
        usingTcp = false
        btnToggleBackend.text = "Connect TCP"
    }

    private fun refreshSettingsDiagnostics() {
        val modelInfo = if (tractor3dView.isUsingFallback) {
            "3D Home: 2D Fallback (${tractor3dView.fallbackReason})"
        } else {
            "3D Home: OpenGL ES (${Tractor3DView.DEFAULT_MODEL_ASSET})"
        }
        tvSettingsDiagnostics.text = buildString {
            appendLine("Backend: ${if (usingTcp) "TCP (${etServerAddress.text})" else "Built-in SIMULATED"}")
            appendLine(mapControllerState.diagnosticsSummary())
            appendLine("Work Area Storage: ${workAreaStorageFile.absolutePath}")
            appendLine(modelInfo)
            append("Note: Robot server uses simulated vehicle/tool dynamics unless physical MCU drivers are attached.")
        }
    }

    private fun renderTelemetry(t: TelemetrySnapshot) {
        val summary = HomeScreenPresenter.summarize(t, usingTcp)
        tvConnectionBadge.text = summary.connectionBadge
        tvConnectionBadge.setTextColor(
            Color.parseColor(
                when {
                    summary.emergencyStopActive -> "#EF5350"
                    t.connected -> "#66BB6A"
                    else -> "#FFA726"
                }
            )
        )
        tvBatteryBadge.text = "BAT ${summary.batteryLabel}"

        tvHomeModePill.text = summary.modeBadge
        tvHomeTask.text = "Task: ${summary.taskLabel}"
        tvHomeState.text = "State: ${summary.stateLabel}"
        tvHomeState.setTextColor(
            Color.parseColor(if (summary.emergencyStopActive) "#EF5350" else "#81C784")
        )
        homeProgressRow.visibility = if (summary.showMissionProgress) View.VISIBLE else View.GONE
        pbMissionProgress.progress = summary.missionProgressPercent
        tvHomeProgressPct.text = "${summary.missionProgressPercent}%"

        tractor3dView.updateTelemetryState(
            stopLatched = summary.emergencyStopActive,
            missionActive = t.state == "ACTIVE"
        )

        val activeTaskForPreflight = tasks.getOrElse(spinnerTask.selectedItemPosition) { "PLOWING" }
        val preflightReport = evaluateCurrentPreflight(t, activeMetricWorkArea(), activeTaskForPreflight)
        val preflightDiag = PreflightGate.formatCompactDiagnostics(t, preflightReport)

        tvDetailedTelemetry.text = String.format(
            Locale.US,
            "Backend:   %s (%s)\n" +
                "Task:      %s | State: %s\n" +
                "Pose:      %s\n" +
                "Battery:   %s\n" +
                "Safety:    stopLatched=%s source=%s fault=%s\n" +
                "Progress:  %.1f%% (%d/%d waypoints)\n" +
                "Obstacles: %d\n" +
                "--- Robot Localization & Preflight ---\n%s",
            t.backendLabel, if (t.connected) "ONLINE" else "OFFLINE",
            t.task, t.state,
            if (currentRobotPositionSource(t) == RobotPositionSource.UNKNOWN) {
                "UNKNOWN (no valid 2D pose)"
            } else {
                String.format(Locale.US, "x=%.2fm y=%.2fm yaw=%.2frad (%s)", t.x, t.y, t.yawRad, t.scaleMode)
            },
            summary.batteryLabel,
            t.stopLatched, t.stopSource, t.faultCode,
            t.progressPercent, t.completedWaypoints, t.plannedRoute.size,
            t.obstacles.size,
            preflightDiag
        )

        robotMapView.updateTelemetry(t)
        refreshVisualInitUi(t)
        if (activeSection == Section.MAP && mapControllerState.mode == MapRenderMode.GOOGLE_MAPS) {
            renderGoogleMapOverlays(t)
        }
    }

    override fun onResume() {
        super.onResume()
        if (activeSection == Section.HOME) {
            tractor3dView.onHostResume()
        }
        mapControllerState.updateDiagnosticsContext(networkAvailable = isNetworkConnected())
        if (activeSection == Section.MAP || mapControllerState.locationPermission != LocationPermissionState.NOT_REQUESTED) {
            syncLocationStateAndAcquire(requestPermissionIfNeeded = false)
            refreshMapUi()
            refreshSettingsDiagnostics()
        }
        handler.post(tickRunnable)
    }

    override fun onPause() {
        super.onPause()
        tractor3dView.onHostPause()
        stopLocationUpdates()
        handler.removeCallbacks(tickRunnable)
    }

    override fun onDestroy() {
        handler.removeCallbacks(tileLoadWatchdogRunnable)
        stopLocationUpdates()
        tcpBackend?.disconnect()
        super.onDestroy()
    }

    companion object {
        private const val MAP_DIAG_TAG = "AgroADAS.MapDiag"
        private const val TILE_WATCHDOG_MS = 8000L
    }
}
