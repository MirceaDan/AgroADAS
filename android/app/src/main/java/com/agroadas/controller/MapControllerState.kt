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
    DENIED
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

    var mapInitialized: Boolean = false
        private set

    var lastErrorReason: String? = null
        private set

    var gpsAccuracyMeters: Float? = null
        private set

    val isGpsAccuracySufficient: Boolean
        get() = gpsAccuracyMeters?.let { it <= MAX_ACCEPTABLE_GPS_ACCURACY_M } ?: false

    var statusBanner: String = initialBanner()
        private set

    private fun initialBanner(): String = when {
        !apiKeyConfigured ->
            "OFFLINE LOCAL GRID FALLBACK — Google Maps API key is not configured in this build. " +
                "Set MAPS_API_KEY in android/maps.properties (or AGROADAS_MAPS_API_KEY) and rebuild. Robot TCP control remains operational."
        !playServicesAvailable ->
            "OFFLINE LOCAL GRID FALLBACK — Google Play Services unavailable on this device. Robot TCP control remains operational."
        else ->
            "Google Maps ready (${layerStyle.name}) — tap Select Area to draw a geographic work area."
    }

    fun toggleLayerStyle(): MapLayerStyle {
        layerStyle = if (layerStyle == MapLayerStyle.SATELLITE) {
            MapLayerStyle.STANDARD
        } else {
            MapLayerStyle.SATELLITE
        }
        if (mode == MapRenderMode.GOOGLE_MAPS && mapInitialized) {
            statusBanner = "Google Maps (${layerStyle.name}) — tap Select Area to draw a geographic work area."
        }
        return layerStyle
    }

    fun setLayerStyle(style: MapLayerStyle) {
        layerStyle = style
    }

    fun onLocationPermissionResult(granted: Boolean) {
        locationPermission = if (granted) {
            LocationPermissionState.GRANTED
        } else {
            LocationPermissionState.DENIED
        }
        if (!granted) {
            gpsAccuracyMeters = null
            if (mode == MapRenderMode.GOOGLE_MAPS) {
                statusBanner = "Location permission denied — pan manually to your field or grant location access in Android Settings."
            }
        }
    }

    fun onGpsFixUpdated(accuracyMeters: Float?) {
        gpsAccuracyMeters = accuracyMeters
    }

    fun gpsAccuracyLabel(): String {
        if (locationPermission == LocationPermissionState.DENIED) {
            return "Phone GPS: Permission denied"
        }
        val acc = gpsAccuracyMeters ?: return "Phone GPS: Waiting for fix..."
        return if (acc <= MAX_ACCEPTABLE_GPS_ACCURACY_M) {
            String.format(Locale.US, "Phone GPS: ±%.1fm (Good)", acc)
        } else {
            String.format(Locale.US, "Phone GPS: ±%.1fm (Low accuracy — move outdoors before confirming)", acc)
        }
    }

    fun onGoogleMapReady() {
        if (!apiKeyConfigured || !playServicesAvailable) {
            mode = MapRenderMode.OFFLINE_GRID_FALLBACK
            return
        }
        mapInitialized = true
        lastErrorReason = null
        mode = MapRenderMode.GOOGLE_MAPS
        statusBanner = if (locationPermission == LocationPermissionState.DENIED) {
            "Google Maps ready (${layerStyle.name}, location denied) — pan manually and tap Select Area."
        } else {
            "Google Maps ready (${layerStyle.name}) — tap Select Area to draw a geographic work area."
        }
    }

    fun onGoogleMapLoadError(reason: String) {
        mapInitialized = false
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
            statusBanner = "Google Maps (${layerStyle.name}) — tap Select Area to draw a geographic work area."
        } else {
            mode = MapRenderMode.OFFLINE_GRID_FALLBACK
            statusBanner = initialBanner()
        }
    }

    fun diagnosticsSummary(): String = buildString {
        appendLine("Google Maps API Key: ${if (apiKeyConfigured) "Configured at build time" else "Not configured (offline fallback)"}")
        appendLine("Google Play Services: ${if (playServicesAvailable) "Available" else "Unavailable"}")
        appendLine("Map Mode: $mode (Layer: $layerStyle, Initialized: $mapInitialized)")
        appendLine("Location Permission: $locationPermission")
        appendLine(gpsAccuracyLabel())
        if (lastErrorReason != null) {
            appendLine("Last Map Error: $lastErrorReason")
        }
        append("Cloud Checklist: Enable 'Maps SDK for Android' (not only Maps JavaScript API), enable Billing, and allow package com.agroadas.controller + APK SHA-1.")
    }

    companion object {
        const val MAX_ACCEPTABLE_GPS_ACCURACY_M = 15.0f
    }
}

