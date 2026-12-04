package com.agroadas.controller

enum class MapRenderMode {
    GOOGLE_MAPS,
    OFFLINE_GRID_FALLBACK
}

enum class LocationPermissionState {
    NOT_REQUESTED,
    GRANTED,
    DENIED
}

/**
 * Pure state machine governing Google Maps availability, API key checks, location permissions,
 * map-loading errors, and automatic fallback to the offline [RobotMapView].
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

    var locationPermission: LocationPermissionState = LocationPermissionState.NOT_REQUESTED
        private set

    var mapInitialized: Boolean = false
        private set

    var statusBanner: String = initialBanner()
        private set

    private fun initialBanner(): String = when {
        !apiKeyConfigured ->
            "Google Maps API key not configured — using offline Local Grid fallback. Robot control remains fully operational."
        !playServicesAvailable ->
            "Google Play Services unavailable — using offline Local Grid fallback. Robot control remains fully operational."
        else ->
            "Google Maps ready — tap Select Work Area to draw a field boundary."
    }

    fun onLocationPermissionResult(granted: Boolean) {
        locationPermission = if (granted) {
            LocationPermissionState.GRANTED
        } else {
            LocationPermissionState.DENIED
        }
        if (!granted && mode == MapRenderMode.GOOGLE_MAPS) {
            statusBanner = "Location permission denied — pan manually to your field or grant location access."
        }
    }

    fun onGoogleMapReady() {
        if (!apiKeyConfigured || !playServicesAvailable) {
            mode = MapRenderMode.OFFLINE_GRID_FALLBACK
            return
        }
        mapInitialized = true
        mode = MapRenderMode.GOOGLE_MAPS
        statusBanner = if (locationPermission == LocationPermissionState.DENIED) {
            "Google Maps ready (location denied) — pan manually and tap Select Work Area."
        } else {
            "Google Maps ready — tap Select Work Area to draw a field boundary."
        }
    }

    fun onGoogleMapLoadError(reason: String) {
        mapInitialized = false
        mode = MapRenderMode.OFFLINE_GRID_FALLBACK
        statusBanner = "Google Maps unavailable ($reason) — switched to offline Local Grid fallback."
    }

    fun selectManualFallback(useFallback: Boolean) {
        if (useFallback) {
            mode = MapRenderMode.OFFLINE_GRID_FALLBACK
            statusBanner = "Offline Local Grid active — robot control & TCP remain independent of Google Maps."
        } else if (apiKeyConfigured && playServicesAvailable) {
            mode = MapRenderMode.GOOGLE_MAPS
            statusBanner = "Google Maps active — tap Select Work Area to draw a field boundary."
        } else {
            mode = MapRenderMode.OFFLINE_GRID_FALLBACK
            statusBanner = initialBanner()
        }
    }
}
