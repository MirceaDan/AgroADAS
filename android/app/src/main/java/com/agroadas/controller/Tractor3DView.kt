package com.agroadas.controller

import android.app.ActivityManager
import android.content.Context
import android.opengl.GLSurfaceView
import android.util.AttributeSet
import android.view.MotionEvent
import android.widget.FrameLayout
import java.time.LocalDate

/**
 * Interactive 3D AgroADAS tractor viewport.
 * Loads `assets/models/agroadas_tractor.glb` and renders it with OpenGL ES.
 * Automatically falls back to [TractorFallbackView] if GL is unsupported or the asset fails to load.
 */
class Tractor3DView @JvmOverloads constructor(
    context: Context,
    attrs: AttributeSet? = null
) : FrameLayout(context, attrs) {

    private var glSurfaceView: GLSurfaceView? = null
    private var renderer: Tractor3DRenderer? = null
    private var fallbackView: TractorFallbackView? = null
    private val localDateProvider: () -> LocalDate = { LocalDate.now() }

    private var lastTouchX = 0f
    private var lastTouchY = 0f

    var isUsingFallback: Boolean = false
        private set

    var fallbackReason: String? = null
        private set

    init {
        initializeScene()
    }

    private fun initializeScene() {
        val am = context.getSystemService(Context.ACTIVITY_SERVICE) as? ActivityManager
        val glVersion = am?.deviceConfigurationInfo?.reqGlEsVersion ?: 0
        if (glVersion < 0x20000) {
            activateFallback("OpenGL ES 2.0+ unavailable")
            return
        }

        val loadResult = try {
            context.assets.open(DEFAULT_MODEL_ASSET).use { GlbModelLoader.load(it) }
        } catch (e: Exception) {
            GlbLoadResult.Failure("Asset missing: ${e.message}")
        }

        when (loadResult) {
            is GlbLoadResult.Failure -> activateFallback(loadResult.reason)
            is GlbLoadResult.Success -> {
                val r = Tractor3DRenderer(
                    model = loadResult.model,
                    onRenderError = { err -> post { activateFallback(err) } },
                    localDateProvider = localDateProvider
                )
                val glView = GLSurfaceView(context).apply {
                    setEGLContextClientVersion(2)
                    setRenderer(r)
                    renderMode = GLSurfaceView.RENDERMODE_CONTINUOUSLY
                }
                renderer = r
                glSurfaceView = glView
                isUsingFallback = false
                fallbackReason = null
                removeAllViews()
                addView(glView, LayoutParams(LayoutParams.MATCH_PARENT, LayoutParams.MATCH_PARENT))
            }
        }
    }

    private fun activateFallback(reason: String) {
        if (isUsingFallback) return
        isUsingFallback = true
        fallbackReason = reason
        glSurfaceView = null
        renderer = null
        val fb = TractorFallbackView(context).apply {
            statusNote = "2D Preview ($reason)"
            christmasThemeEnabled = SeasonalTheme.isChristmasSeason(localDateProvider())
        }
        fallbackView = fb
        removeAllViews()
        addView(fb, LayoutParams(LayoutParams.MATCH_PARENT, LayoutParams.MATCH_PARENT))
    }

    fun updateTelemetryState(stopLatched: Boolean, missionActive: Boolean) {
        renderer?.stopLatched = stopLatched
        renderer?.missionActive = missionActive
    }

    fun refreshSeasonalTheme() {
        renderer?.refreshSeasonalTheme()
        fallbackView?.christmasThemeEnabled = SeasonalTheme.isChristmasSeason(localDateProvider())
    }

    fun onHostResume() {
        refreshSeasonalTheme()
        glSurfaceView?.onResume()
    }

    fun onHostPause() {
        glSurfaceView?.onPause()
    }

    override fun onTouchEvent(event: MotionEvent): Boolean {
        val r = renderer ?: return super.onTouchEvent(event)
        when (event.actionMasked) {
            MotionEvent.ACTION_DOWN -> {
                lastTouchX = event.x
                lastTouchY = event.y
                r.userInteracting = true
                parent?.requestDisallowInterceptTouchEvent(true)
                return true
            }
            MotionEvent.ACTION_MOVE -> {
                val dx = event.x - lastTouchX
                val dy = event.y - lastTouchY
                lastTouchX = event.x
                lastTouchY = event.y
                r.applyTouchDelta(dx, dy)
                return true
            }
            MotionEvent.ACTION_UP, MotionEvent.ACTION_CANCEL -> {
                r.userInteracting = false
                return true
            }
        }
        return super.onTouchEvent(event)
    }

    companion object {
        const val DEFAULT_MODEL_ASSET = "models/agroadas_tractor.glb"
    }
}
