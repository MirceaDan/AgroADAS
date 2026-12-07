package com.agroadas.controller

import android.opengl.GLES20
import android.opengl.GLSurfaceView
import android.opengl.Matrix
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.nio.FloatBuffer
import java.nio.ShortBuffer
import javax.microedition.khronos.egl.EGLConfig
import javax.microedition.khronos.opengles.GL10
import kotlin.math.cos
import kotlin.math.sin

/**
 * OpenGL ES renderer for the AgroADAS 3D tractor GLB model.
 * Renders PBR-inspired key/rim/ambient studio lighting, a soft ground contact shadow disc,
 * smooth touch orbit rotation, and gentle low-power idle turntable motion.
 */
class Tractor3DRenderer(
    private val model: GlbModel,
    private val onRenderError: (String) -> Unit
) : GLSurfaceView.Renderer {

    private class GpuPrimitive(
        val primitive: GlbPrimitive,
        val posBuffer: FloatBuffer,
        val nrmBuffer: FloatBuffer,
        val idxBuffer: ShortBuffer,
        val indexCount: Int
    )

    private var program = 0
    private var aPosition = 0
    private var aNormal = 0
    private var uMvpMatrix = 0
    private var uModelMatrix = 0
    private var uBaseColor = 0
    private var uEmissive = 0
    private var uRoughness = 0
    private var uMetallic = 0
    private var uCameraPos = 0

    private val gpuPrimitives = mutableListOf<GpuPrimitive>()
    private var shadowPosBuf: FloatBuffer? = null
    private var shadowNrmBuf: FloatBuffer? = null
    private var shadowIdxBuf: ShortBuffer? = null
    private var shadowIdxCount = 0

    private val projectionMatrix = FloatArray(16)
    private val viewMatrix = FloatArray(16)
    private val modelMatrix = FloatArray(16)
    private val vpMatrix = FloatArray(16)
    private val mvpMatrix = FloatArray(16)

    @Volatile
    var orbitYawDeg: Float = 36f
    @Volatile
    var orbitPitchDeg: Float = 18f
    @Volatile
    var userInteracting: Boolean = false
    @Volatile
    var stopLatched: Boolean = false
    @Volatile
    var missionActive: Boolean = false

    private var lastFrameMs = 0L

    fun applyTouchDelta(dxPx: Float, dyPx: Float) {
        orbitYawDeg = (orbitYawDeg + dxPx * 0.45f) % 360f
        orbitPitchDeg = (orbitPitchDeg + dyPx * 0.25f).coerceIn(8f, 48f)
    }

    override fun onSurfaceCreated(gl: GL10?, config: EGLConfig?) {
        try {
            GLES20.glClearColor(0.06f, 0.085f, 0.105f, 1.0f)
            GLES20.glEnable(GLES20.GL_DEPTH_TEST)
            GLES20.glEnable(GLES20.GL_CULL_FACE)
            GLES20.glCullFace(GLES20.GL_BACK)

            program = buildProgram(VERTEX_SHADER, FRAGMENT_SHADER)
            if (program == 0) {
                onRenderError("OpenGL shader compilation failed")
                return
            }
            aPosition = GLES20.glGetAttribLocation(program, "aPosition")
            aNormal = GLES20.glGetAttribLocation(program, "aNormal")
            uMvpMatrix = GLES20.glGetUniformLocation(program, "uMvpMatrix")
            uModelMatrix = GLES20.glGetUniformLocation(program, "uModelMatrix")
            uBaseColor = GLES20.glGetUniformLocation(program, "uBaseColor")
            uEmissive = GLES20.glGetUniformLocation(program, "uEmissive")
            uRoughness = GLES20.glGetUniformLocation(program, "uRoughness")
            uMetallic = GLES20.glGetUniformLocation(program, "uMetallic")
            uCameraPos = GLES20.glGetUniformLocation(program, "uCameraPos")

            gpuPrimitives.clear()
            for (p in model.primitives) {
                gpuPrimitives.add(
                    GpuPrimitive(
                        primitive = p,
                        posBuffer = toFloatBuffer(p.positions),
                        nrmBuffer = toFloatBuffer(p.normals),
                        idxBuffer = toShortBuffer(p.indices),
                        indexCount = p.indices.size
                    )
                )
            }
            buildGroundShadowDisc()
            lastFrameMs = System.currentTimeMillis()
        } catch (e: Exception) {
            onRenderError(e.message ?: "OpenGL initialization error")
        }
    }

    override fun onSurfaceChanged(gl: GL10?, width: Int, height: Int) {
        GLES20.glViewport(0, 0, width, height)
        val aspect = width.toFloat() / height.coerceAtLeast(1).toFloat()
        Matrix.perspectiveM(projectionMatrix, 0, 38f, aspect, 0.1f, 25f)
    }

    override fun onDrawFrame(gl: GL10?) {
        if (program == 0) return
        GLES20.glClear(GLES20.GL_COLOR_BUFFER_BIT or GLES20.GL_DEPTH_BUFFER_BIT)

        val now = System.currentTimeMillis()
        val dtSec = ((now - lastFrameMs).coerceIn(0L, 100L)) / 1000f
        lastFrameMs = now
        if (!userInteracting) {
            orbitYawDeg = (orbitYawDeg + 9.0f * dtSec) % 360f
        }

        val yawRad = Math.toRadians(orbitYawDeg.toDouble())
        val pitchRad = Math.toRadians(orbitPitchDeg.toDouble())
        val camDist = (model.radius * 2.55f).coerceAtLeast(1.85f)
        val camX = (camDist * cos(pitchRad) * sin(yawRad)).toFloat()
        val camY = (model.centerY + camDist * sin(pitchRad)).toFloat()
        val camZ = (camDist * cos(pitchRad) * cos(yawRad)).toFloat()

        Matrix.setLookAtM(
            viewMatrix, 0,
            camX, camY, camZ,
            model.centerX, model.centerY * 0.92f, model.centerZ,
            0f, 1f, 0f
        )
        Matrix.multiplyMM(vpMatrix, 0, projectionMatrix, 0, viewMatrix, 0)
        Matrix.setIdentityM(modelMatrix, 0)
        Matrix.multiplyMM(mvpMatrix, 0, vpMatrix, 0, modelMatrix, 0)

        GLES20.glUseProgram(program)
        GLES20.glUniformMatrix4fv(uMvpMatrix, 1, false, mvpMatrix, 0)
        GLES20.glUniformMatrix4fv(uModelMatrix, 1, false, modelMatrix, 0)
        GLES20.glUniform3f(uCameraPos, camX, camY, camZ)

        GLES20.glEnableVertexAttribArray(aPosition)
        GLES20.glEnableVertexAttribArray(aNormal)

        // Subtle dark studio ground shadow disc beneath the tractor
        drawShadowDisc()

        val pulse = (0.55f + 0.45f * sin(now / 180.0).toFloat())

        for (gp in gpuPrimitives) {
            val p = gp.primitive
            GLES20.glVertexAttribPointer(aPosition, 3, GLES20.GL_FLOAT, false, 0, gp.posBuffer)
            GLES20.glVertexAttribPointer(aNormal, 3, GLES20.GL_FLOAT, false, 0, gp.nrmBuffer)
            GLES20.glUniform4f(uBaseColor, p.baseColor[0], p.baseColor[1], p.baseColor[2], p.baseColor[3])

            var emR = p.emissive[0]
            var emG = p.emissive[1]
            var emB = p.emissive[2]
            if (p.materialName == "beacon_red" && stopLatched) {
                emR = 0.95f * pulse
                emG = 0.08f
                emB = 0.08f
            } else if (p.materialName == "led_white" && missionActive) {
                emR = 0.95f
                emG = 1.0f
                emB = 1.0f
            }
            GLES20.glUniform3f(uEmissive, emR, emG, emB)
            GLES20.glUniform1f(uRoughness, p.roughness)
            GLES20.glUniform1f(uMetallic, p.metallic)

            GLES20.glDrawElements(GLES20.GL_TRIANGLES, gp.indexCount, GLES20.GL_UNSIGNED_SHORT, gp.idxBuffer)
        }

        GLES20.glDisableVertexAttribArray(aPosition)
        GLES20.glDisableVertexAttribArray(aNormal)
    }

    private fun buildGroundShadowDisc() {
        val segs = 32
        val rx = 0.68f
        val rz = 0.96f
        val pos = FloatArray((segs + 1) * 3)
        val nrm = FloatArray((segs + 1) * 3)
        val idx = ShortArray(segs * 3)
        pos[0] = 0f; pos[1] = -0.004f; pos[2] = -0.06f
        nrm[0] = 0f; nrm[1] = 1f; nrm[2] = 0f
        for (i in 0 until segs) {
            val ang = 2.0 * Math.PI * i / segs
            val vi = (i + 1) * 3
            pos[vi] = (rx * cos(ang)).toFloat()
            pos[vi + 1] = -0.004f
            pos[vi + 2] = -0.06f + (rz * sin(ang)).toFloat()
            nrm[vi] = 0f; nrm[vi + 1] = 1f; nrm[vi + 2] = 0f

            val next = if (i + 1 == segs) 1 else i + 2
            idx[i * 3] = 0
            idx[i * 3 + 1] = next.toShort()
            idx[i * 3 + 2] = (i + 1).toShort()
        }
        shadowPosBuf = toFloatBuffer(pos)
        shadowNrmBuf = toFloatBuffer(nrm)
        shadowIdxBuf = toShortBuffer(idx)
        shadowIdxCount = idx.size
    }

    private fun drawShadowDisc() {
        val pBuf = shadowPosBuf ?: return
        val nBuf = shadowNrmBuf ?: return
        val iBuf = shadowIdxBuf ?: return
        GLES20.glVertexAttribPointer(aPosition, 3, GLES20.GL_FLOAT, false, 0, pBuf)
        GLES20.glVertexAttribPointer(aNormal, 3, GLES20.GL_FLOAT, false, 0, nBuf)
        GLES20.glUniform4f(uBaseColor, 0.025f, 0.035f, 0.045f, 1.0f)
        GLES20.glUniform3f(uEmissive, 0f, 0f, 0f)
        GLES20.glUniform1f(uRoughness, 0.95f)
        GLES20.glUniform1f(uMetallic, 0.0f)
        GLES20.glDrawElements(GLES20.GL_TRIANGLES, shadowIdxCount, GLES20.GL_UNSIGNED_SHORT, iBuf)
    }

    private fun toFloatBuffer(arr: FloatArray): FloatBuffer =
        ByteBuffer.allocateDirect(arr.size * 4).order(ByteOrder.nativeOrder()).asFloatBuffer().apply {
            put(arr)
            position(0)
        }

    private fun toShortBuffer(arr: ShortArray): ShortBuffer =
        ByteBuffer.allocateDirect(arr.size * 2).order(ByteOrder.nativeOrder()).asShortBuffer().apply {
            put(arr)
            position(0)
        }

    private fun buildProgram(vsSrc: String, fsSrc: String): Int {
        val vs = compileShader(GLES20.GL_VERTEX_SHADER, vsSrc)
        val fs = compileShader(GLES20.GL_FRAGMENT_SHADER, fsSrc)
        if (vs == 0 || fs == 0) return 0
        val prog = GLES20.glCreateProgram()
        GLES20.glAttachShader(prog, vs)
        GLES20.glAttachShader(prog, fs)
        GLES20.glLinkProgram(prog)
        val status = IntArray(1)
        GLES20.glGetProgramiv(prog, GLES20.GL_LINK_STATUS, status, 0)
        if (status[0] == 0) {
            GLES20.glDeleteProgram(prog)
            return 0
        }
        return prog
    }

    private fun compileShader(type: Int, src: String): Int {
        val shader = GLES20.glCreateShader(type)
        GLES20.glShaderSource(shader, src)
        GLES20.glCompileShader(shader)
        val status = IntArray(1)
        GLES20.glGetShaderiv(shader, GLES20.GL_COMPILE_STATUS, status, 0)
        if (status[0] == 0) {
            GLES20.glDeleteShader(shader)
            return 0
        }
        return shader
    }

    companion object {
        private const val VERTEX_SHADER = """
            attribute vec3 aPosition;
            attribute vec3 aNormal;
            uniform mat4 uMvpMatrix;
            uniform mat4 uModelMatrix;
            varying vec3 vNormal;
            varying vec3 vWorldPos;
            void main() {
                vec4 worldPos = uModelMatrix * vec4(aPosition, 1.0);
                vWorldPos = worldPos.xyz;
                vNormal = normalize(mat3(uModelMatrix) * aNormal);
                gl_Position = uMvpMatrix * vec4(aPosition, 1.0);
            }
        """

        private const val FRAGMENT_SHADER = """
            precision mediump float;
            varying vec3 vNormal;
            varying vec3 vWorldPos;
            uniform vec4 uBaseColor;
            uniform vec3 uEmissive;
            uniform float uRoughness;
            uniform float uMetallic;
            uniform vec3 uCameraPos;
            void main() {
                vec3 N = normalize(vNormal);
                vec3 V = normalize(uCameraPos - vWorldPos);

                // Warm overhead studio key light + cool side rim light
                vec3 L1 = normalize(vec3(2.2, 3.8, 2.6));
                vec3 L2 = normalize(vec3(-2.5, 1.8, -2.0));

                float diff1 = max(dot(N, L1), 0.0);
                float diff2 = max(dot(N, L2), 0.0) * 0.35;

                // Hemisphere ambient (sky tint top, dark ground bounce bottom)
                float hemi = N.y * 0.5 + 0.5;
                vec3 ambient = mix(vec3(0.08, 0.10, 0.12), vec3(0.26, 0.31, 0.35), hemi);

                vec3 H1 = normalize(L1 + V);
                float shininess = mix(96.0, 10.0, clamp(uRoughness, 0.05, 1.0));
                float specStrength = mix(0.22, 0.72, uMetallic) * (1.0 - 0.55 * uRoughness);
                float spec = pow(max(dot(N, H1), 0.0), shininess) * specStrength;

                vec3 color = uBaseColor.rgb * (ambient + vec3(0.95, 0.94, 0.90) * diff1 + vec3(0.65, 0.78, 0.92) * diff2)
                           + vec3(spec)
                           + uEmissive;

                gl_FragColor = vec4(clamp(color, 0.0, 1.0), uBaseColor.a);
            }
        """
    }
}
