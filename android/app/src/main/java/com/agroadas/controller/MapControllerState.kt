package com.agroadas.controller

import java.util.Locale

enum class MapRenderMode {
    GOOGLE_MAPS,
    OFFLINE_GRID_FALLBACK
}

enum class MapLayerStyle {
    SATELLITE,
    STANDARD
}

enum class LocationPermissionState {
    NOT_REQUESTED,
    GRANTED,
    DENIED,
    REVOKED
}

/**
 * Explicit 6-state location lifecycle distinguishing permission, device location service,
 * and an actual usable GPS fix.
 */
enum class LocationServiceState {
    PERMISSION_NOT_REQUESTED,
    PERMISSION_DENIED,
    PERMISSION_REVOKED,
    LOCATION_SERVICE_DISABLED,
    WAITING_FOR_FIX,
    FIX_AVAILABLE
}

/** Explicitly distinguishes the provenance of any displayed robot position marker. */
enum class RobotPositionSource(val displayLabel: String) {
    UNKNOWN("Unknown (No position source)"),
    SIMULATED("Simulated Robot (Not GPS)"),
    LOCAL_ODOMETRY_ANCHORED("Robot Local Odometry (Anchor-Relative, Not GPS)"),
    RSSI_PROXIMITY_ESTIMATE("Coarse Wi-Fi RSSI Proximity Estimate (Not GPS)"),
    CONFIRMED_GNSS("Confirmed Robot GNSS")
}

/**
 * Clean interface for a future/experimental Wi-Fi RSSI proximity estimator.
 * Output is strictly a scalar distance estimate with uncertainty — NEVER a 2D GPS coordinate.
 */
data class RssiProximityEstimate(
    val available: Boolean,
    val estimatedDistanceMeters: Double? = null,
    val uncertaintyMeters: Double? = null,
    val sampleCount: Int = 0,
    val note: String = "Experimental scalar proximity only; Wi-Fi RSSI does not provide GPS coordinates."
)

fun interface RssiProximityProvider {
    fun currentEstimate(): RssiProximityEstimate
}

/**
 * Pure state machine governing Google Maps availability, API key checks, map layer style
 * (Satellite vs Standard), location permissions, GPS accuracy, map-loading errors, and
 * automatic fallback to the offline [RobotMapView].
 */
class MapControllerState(
    val apiKeyConfigured: Boolean,
    val playServicesAvailable: Boolean
) {
    var mode: MapRenderMode = if (apiKeyConfigured && playServicesAvailable) {
        MapRenderMode.GOOGLE_MAPS
    } else {
        MapRenderMode.OFFLINE_GRID_FALLBACK
    }
        private set

    var layerStyle: MapLayerStyle = MapLayerStyle.SATELLITE
        private set

    var locationPermission: LocationPermissionState = LocationPermissionState.NOT_REQUESTED
        private set

    var locationServiceEnabled: Boolean = true
        private set

    var locationState: LocationServiceState = LocationServiceState.PERMISSION_NOT_REQUESTED
        private set

    var locationSettingsPromptOffered: Boolean = false
        private set

    var hasValidLocationFix: Boolean = false
        private set

    var mapInitialized: Boolean = false
        private set

    var mapTilesLoaded: Boolean = false
        private set

    var tileLoadTimedOut: Boolean = false
        private set

    var mapsRendererName: String = "PENDING"
        private set

    var networkConnected: Boolean = true
        private set

    var runtimeSigningSha1: String? = null
        private set

    var lastErrorReason: String? = null
        private set

    var gpsAccuracyMeters: Float? = null
        private set

    val isGpsAccuracySufficient: Boolean
        get() = hasValidLocationFix && (gpsAccuracyMeters?.let { it <= MAX_ACCEPTABLE_GPS_ACCURACY_M } ?: false)

    var statusBanner: String = initialBanner()
        private set

    private fun initialBanner(): String = when {
        !apiKeyConfigured ->
            "OFFLINE LOCAL GRID FALLBACK — Google Maps API key is not configured in this build. " +
                "Set MAPS_API_KEY in android/maps.properties (or AGROADAS_MAPS_API_KEY) and rebuild. Robot TCP control remains operational."
        !playServicesAvailable ->
            "OFFLINE LOCAL GRID FALLBACK — Google Play Services unavailable on this device. Robot TCP control remains operational."
        else ->
            "Google Maps ready (${layerStyle.name}) — loading tiles; tap Select Area to draw a geographic work area."
    }

    fun toggleLayerStyle(): MapLayerStyle {
        layerStyle = if (layerStyle == MapLayerStyle.SATELLITE) {
            MapLayerStyle.STANDARD
        } else {
            MapLayerStyle.SATELLITE
        }
        if (mode == MapRenderMode.GOOGLE_MAPS && mapInitialized && !tileLoadTimedOut) {
            statusBanner = if (mapTilesLoaded) {
                "Google Maps (${layerStyle.name}) — tap Select Area to draw a geographic work area."
            } else {
                "Google Maps (${layerStyle.name}) — loading map tiles..."
            }
        }
        return layerStyle
    }

    fun setLayerStyle(style: MapLayerStyle) {
        layerStyle = style
    }

    fun onLocationPermissionResult(granted: Boolean) {
        if (granted) {
            locationPermission = LocationPermissionState.GRANTED
            recomputeLocationState()
        } else {
            locationPermission = if (locationPermission == LocationPermissionState.GRANTED) {
                LocationPermissionState.REVOKED
            } else {
                LocationPermissionState.DENIED
            }
            clearLocationFix()
            recomputeLocationState()
            if (mode == MapRenderMode.GOOGLE_MAPS && !tileLoadTimedOut) {
                statusBanner = if (locationPermission == LocationPermissionState.REVOKED) {
                    "Location permission was revoked — pan manually or re-enable Location in App Settings."
                } else {
                    "Location permission denied — pan manually to your field or grant location access in Android Settings."
                }
            }
        }
    }

    /**
     * Synchronizes both runtime location permission and the device's Location Service state
     * (e.g., on screen entry or when returning from Android Settings in onResume).
     */
    fun syncPermissionAndServiceState(permissionGranted: Boolean, serviceEnabled: Boolean) {
        locationServiceEnabled = serviceEnabled
        when {
            permissionGranted -> {
                locationPermission = LocationPermissionState.GRANTED
                if (!serviceEnabled) {
                    clearLocationFix()
                } else {
                    locationSettingsPromptOffered = false
                }
            }
            locationPermission == LocationPermissionState.GRANTED -> {
                // Permission was previously granted and has been revoked while running
                locationPermission = LocationPermissionState.REVOKED
                clearLocationFix()
                if (mode == MapRenderMode.GOOGLE_MAPS && !tileLoadTimedOut) {
                    statusBanner = "Location permission was revoked — pan manually or re-enable Location in App Settings."
                }
            }
            else -> {
                clearLocationFix()
            }
        }
        recomputeLocationState()
    }

    fun onLocationServiceStatusChanged(enabled: Boolean) {
        locationServiceEnabled = enabled
        if (!enabled) {
            clearLocationFix()
        } else {
            locationSettingsPromptOffered = false
        }
        recomputeLocationState()
    }

    fun shouldShowEnableLocationAction(): Boolean =
        locationState == LocationServiceState.LOCATION_SERVICE_DISABLED

    fun shouldShowPermissionSettingsAction(): Boolean =
        locationState == LocationServiceState.PERMISSION_DENIED ||
            locationState == LocationServiceState.PERMISSION_REVOKED

    fun markLocationSettingsPromptOffered() {
        locationSettingsPromptOffered = true
    }

    fun onGpsFixUpdated(accuracyMeters: Float?) {
        if (locationPermission != LocationPermissionState.GRANTED || !locationServiceEnabled) {
            clearLocationFix()
            recomputeLocationState()
            return
        }
        if (accuracyMeters != null && (!accuracyMeters.isFinite() || accuracyMeters <= 0f)) {
            return
        }
        gpsAccuracyMeters = accuracyMeters
        hasValidLocationFix = accuracyMeters != null
        recomputeLocationState()
    }

    fun onGpsFixUpdated(lat: Double?, lng: Double?, accuracyMeters: Float?) {
        if (locationPermission != LocationPermissionState.GRANTED || !locationServiceEnabled) {
            clearLocationFix()
            recomputeLocationState()
            return
        }
        val validCoords = lat != null && lng != null &&
            lat.isFinite() && lng.isFinite() &&
            lat in -90.0..90.0 && lng in -180.0..180.0
        val validAcc = accuracyMeters == null || (accuracyMeters.isFinite() && accuracyMeters > 0f)
        if (!validCoords || !validAcc) {
            return
        }
        gpsAccuracyMeters = accuracyMeters
        hasValidLocationFix = true
        recomputeLocationState()
    }

    private fun clearLocationFix() {
        hasValidLocationFix = false
        gpsAccuracyMeters = null
    }

    private fun recomputeLocationState() {
        locationState = when (locationPermission) {
            LocationPermissionState.NOT_REQUESTED -> LocationServiceState.PERMISSION_NOT_REQUESTED
            LocationPermissionState.DENIED -> LocationServiceState.PERMISSION_DENIED
            LocationPermissionState.REVOKED -> LocationServiceState.PERMISSION_REVOKED
            LocationPermissionState.GRANTED -> when {
                !locationServiceEnabled -> LocationServiceState.LOCATION_SERVICE_DISABLED
                hasValidLocationFix -> LocationServiceState.FIX_AVAILABLE
                else -> LocationServiceState.WAITING_FOR_FIX
            }
        }
    }

    fun gpsAccuracyLabel(): String = when (locationState) {
        LocationServiceState.PERMISSION_NOT_REQUESTED -> "Phone GPS: Permission not requested"
        LocationServiceState.PERMISSION_DENIED -> "Phone GPS: Permission denied (manual pan enabled)"
        LocationServiceState.PERMISSION_REVOKED -> "Phone GPS: Permission revoked — re-enable in App Settings"
        LocationServiceState.LOCATION_SERVICE_DISABLED -> "Phone GPS: Location service OFF — tap Enable GPS"
        LocationServiceState.WAITING_FOR_FIX -> "Phone GPS: Enabled — waiting for satellite fix..."
        LocationServiceState.FIX_AVAILABLE -> {
            val acc = gpsAccuracyMeters
            when {
                acc == null -> "Phone GPS: Fix available (accuracy unreported)"
                acc <= MAX_ACCEPTABLE_GPS_ACCURACY_M ->
                    String.format(Locale.US, "Phone GPS: ±%.1fm (Good)", acc)
                else ->
                    String.format(Locale.US, "Phone GPS: ±%.1fm (Low accuracy — move outdoors before confirming)", acc)
            }
        }
    }

    fun updateDiagnosticsContext(
        rendererName: String? = null,
        networkAvailable: Boolean? = null,
        signingSha1: String? = null
    ) {
        if (rendererName != null) mapsRendererName = rendererName
        if (networkAvailable != null) networkConnected = networkAvailable
        if (signingSha1 != null) runtimeSigningSha1 = signingSha1
    }

    fun onGoogleMapReady() {
        if (!apiKeyConfigured || !playServicesAvailable) {
            mode = MapRenderMode.OFFLINE_GRID_FALLBACK
            return
        }
        mapInitialized = true
        mapTilesLoaded = false
        tileLoadTimedOut = false
        lastErrorReason = null
        mode = MapRenderMode.GOOGLE_MAPS
        statusBanner = when (locationState) {
            LocationServiceState.PERMISSION_DENIED ->
                "Google Maps ready (${layerStyle.name}, location denied) — loading tiles; pan manually and tap Select Area."
            LocationServiceState.PERMISSION_REVOKED ->
                "Google Maps ready (${layerStyle.name}, location revoked) — loading tiles; pan manually or re-enable in App Settings."
            LocationServiceState.LOCATION_SERVICE_DISABLED ->
                "Google Maps ready (${layerStyle.name}, GPS OFF) — tap Enable GPS or pan manually."
            else ->
                "Google Maps ready (${layerStyle.name}) — loading tiles; tap Select Area to draw a geographic work area."
        }
    }

    fun onGoogleMapTilesLoaded() {
        if (mode != MapRenderMode.GOOGLE_MAPS) return
        mapTilesLoaded = true
        tileLoadTimedOut = false
        lastErrorReason = null
        statusBanner = when (locationState) {
            LocationServiceState.LOCATION_SERVICE_DISABLED ->
                "Google Maps (${layerStyle.name}, GPS OFF) — tap Enable GPS or pan manually."
            LocationServiceState.PERMISSION_DENIED, LocationServiceState.PERMISSION_REVOKED ->
                "Google Maps (${layerStyle.name}, location off) — pan manually and tap Select Area."
            else ->
                "Google Maps (${layerStyle.name}) — tiles loaded; tap Select Area to draw a geographic work area."
        }
    }

    fun onGoogleMapTileLoadTimeout(networkAvailable: Boolean) {
        networkConnected = networkAvailable
        if (mode != MapRenderMode.GOOGLE_MAPS || mapTilesLoaded) return
        tileLoadTimedOut = true
        lastErrorReason = if (!networkAvailable) {
            "No internet connectivity to download Google Maps tiles"
        } else {
            "Map container initialized but tiles did not load (check Google Cloud: enable 'Maps SDK for Android', Billing, and API key restrictions for com.agroadas.controller)"
        }
        statusBanner = if (!networkAvailable) {
            "MAP TILES UNAVAILABLE (OFFLINE) — No internet connection for Google Maps tiles. Switch to Local Grid; robot TCP control remains operational."
        } else {
            "BLANK MAP TILES DETECTED — Google Maps container loaded but imagery did not render. Verify 'Maps SDK for Android' & Billing in Google Cloud (see Settings Diagnostics / Logcat 'Google Maps Android API')."
        }
    }

    fun onGoogleMapLoadError(reason: String) {
        mapInitialized = false
        mapTilesLoaded = false
        lastErrorReason = reason
        mode = MapRenderMode.OFFLINE_GRID_FALLBACK
        statusBanner = "OFFLINE LOCAL GRID FALLBACK — Google Maps failed ($reason). Check API key, Maps SDK for Android enablement, billing, and network."
    }

    fun selectManualFallback(useFallback: Boolean) {
        if (useFallback) {
            mode = MapRenderMode.OFFLINE_GRID_FALLBACK
            statusBanner = "OFFLINE LOCAL GRID FALLBACK (manual) — robot control & TCP remain independent of Google Maps."
        } else if (apiKeyConfigured && playServicesAvailable) {
            mode = MapRenderMode.GOOGLE_MAPS
            statusBanner = if (tileLoadTimedOut) {
                "BLANK MAP TILES DETECTED — Check Settings Diagnostics for Maps SDK for Android & Billing setup."
            } else {
                "Google Maps (${layerStyle.name}) — tap Select Area to draw a geographic work area."
            }
        } else {
            mode = MapRenderMode.OFFLINE_GRID_FALLBACK
            statusBanner = initialBanner()
        }
    }

    fun diagnosticsSummary(): String = buildString {
        appendLine("[Maps API / Tiles]")
        appendLine("Google Maps API Key: ${if (apiKeyConfigured) "Configured at build time (redacted)" else "Not configured (offline fallback)"}")
        appendLine("Google Play Services: ${if (playServicesAvailable) "Available" else "Unavailable"} (Renderer: $mapsRendererName)")
        appendLine("Map Mode: $mode (Layer: $layerStyle, ContainerReady: $mapInitialized, TilesLoaded: $mapTilesLoaded)")
        appendLine("Network Connectivity: ${if (networkConnected) "Online" else "Offline"}")
        if (runtimeSigningSha1 != null) {
            appendLine("APK Signing SHA-1: $runtimeSigningSha1")
        }
        if (lastErrorReason != null) {
            appendLine("Last Map Error: $lastErrorReason")
        }
        appendLine("[Phone GPS / Location]")
        appendLine("Location Permission: $locationPermission | Service Enabled: $locationServiceEnabled")
        appendLine("Location State: $locationState")
        appendLine(gpsAccuracyLabel())
        append("Cloud Checklist: Enable 'Maps SDK for Android', enable Billing, and if restricting the key to Android apps allow package com.agroadas.controller + APK SHA-1. Logcat: adb logcat -s \"Google Maps Android API\" AgroADAS.MapDiag")
    }

    companion object {
        const val MAX_ACCEPTABLE_GPS_ACCURACY_M = 15.0f
    }
}

