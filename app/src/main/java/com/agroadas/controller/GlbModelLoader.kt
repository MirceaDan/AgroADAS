package com.agroadas.controller

import org.json.JSONObject
import java.io.InputStream
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.nio.charset.StandardCharsets

data class GlbPrimitive(
    val materialName: String,
    val positions: FloatArray,
    val normals: FloatArray,
    val indices: ShortArray,
    val baseColor: FloatArray,
    val emissive: FloatArray,
    val metallic: Float,
    val roughness: Float
)

data class GlbModel(
    val primitives: List<GlbPrimitive>,
    val centerX: Float,
    val centerY: Float,
    val centerZ: Float,
    val radius: Float
) {
    val totalVertices: Int
        get() = primitives.sumOf { it.positions.size / 3 }

    val totalTriangles: Int
        get() = primitives.sumOf { it.indices.size / 3 }
}

sealed class GlbLoadResult {
    data class Success(val model: GlbModel) : GlbLoadResult()
    data class Failure(val reason: String) : GlbLoadResult()
}

/**
 * Lightweight, standards-compliant glTF 2.0 binary (.glb) loader.
 * Pure Kotlin + java.nio + org.json so it works identically on Android and JVM unit tests.
 */
object GlbModelLoader {
    private const val GLB_MAGIC = 0x46546C67 // "glTF"
    private const val GLB_VERSION = 2
    private const val CHUNK_JSON = 0x4E4F534A // "JSON"
    private const val CHUNK_BIN = 0x004E4942  // "BIN\0"

    fun load(stream: InputStream): GlbLoadResult = try {
        load(stream.readBytes())
    } catch (e: Exception) {
        GlbLoadResult.Failure("Failed to read GLB stream: ${e.message}")
    }

    fun load(bytes: ByteArray): GlbLoadResult {
        if (bytes.size < 20) {
            return GlbLoadResult.Failure("GLB payload too small (${bytes.size} bytes)")
        }
        val buf = ByteBuffer.wrap(bytes).order(ByteOrder.LITTLE_ENDIAN)
        val magic = buf.int
        val version = buf.int
        val totalLen = buf.int
        if (magic != GLB_MAGIC || version != GLB_VERSION) {
            return GlbLoadResult.Failure("Invalid GLB header (magic=0x${magic.toString(16)}, version=$version)")
        }
        if (totalLen > bytes.size) {
            return GlbLoadResult.Failure("Truncated GLB file (declared=$totalLen, actual=${bytes.size})")
        }

        var jsonText: String? = null
        var binBytes: ByteArray? = null
        while (buf.position() + 8 <= totalLen) {
            val chunkLen = buf.int
            val chunkType = buf.int
            if (chunkLen < 0 || buf.position() + chunkLen > totalLen) {
                return GlbLoadResult.Failure("Invalid GLB chunk length: $chunkLen")
            }
            val chunkData = ByteArray(chunkLen)
            buf.get(chunkData)
            when (chunkType) {
                CHUNK_JSON -> jsonText = String(chunkData, StandardCharsets.UTF_8)
                CHUNK_BIN -> binBytes = chunkData
            }
        }

        if (jsonText == null || binBytes == null) {
            return GlbLoadResult.Failure("GLB missing required JSON or BIN chunk")
        }

        return parseGltf(JSONObject(jsonText), binBytes)
    }

    private fun parseGltf(doc: JSONObject, bin: ByteArray): GlbLoadResult {
        val meshes = doc.optJSONArray("meshes")
            ?: return GlbLoadResult.Failure("glTF contains no meshes")
        if (meshes.length() == 0) {
            return GlbLoadResult.Failure("glTF meshes array is empty")
        }
        val accessors = doc.optJSONArray("accessors")
            ?: return GlbLoadResult.Failure("glTF missing accessors")
        val bufferViews = doc.optJSONArray("bufferViews")
            ?: return GlbLoadResult.Failure("glTF missing bufferViews")
        val materials = doc.optJSONArray("materials")

        val binBuf = ByteBuffer.wrap(bin).order(ByteOrder.LITTLE_ENDIAN)
        val primitivesOut = mutableListOf<GlbPrimitive>()

        var minX = Float.POSITIVE_INFINITY
        var minY = Float.POSITIVE_INFINITY
        var minZ = Float.POSITIVE_INFINITY
        var maxX = Float.NEGATIVE_INFINITY
        var maxY = Float.NEGATIVE_INFINITY
        var maxZ = Float.NEGATIVE_INFINITY

        val mesh0 = meshes.getJSONObject(0)
        val prims = mesh0.optJSONArray("primitives")
            ?: return GlbLoadResult.Failure("Mesh 0 has no primitives")

        for (i in 0 until prims.length()) {
            val prim = prims.getJSONObject(i)
            val attrs = prim.optJSONObject("attributes") ?: continue
            val posAccIdx = attrs.optInt("POSITION", -1)
            val nrmAccIdx = attrs.optInt("NORMAL", -1)
            val idxAccIdx = prim.optInt("indices", -1)
            if (posAccIdx < 0 || nrmAccIdx < 0 || idxAccIdx < 0) continue

            val positions = readFloatVec3Accessor(accessors.getJSONObject(posAccIdx), bufferViews, binBuf)
            val normals = readFloatVec3Accessor(accessors.getJSONObject(nrmAccIdx), bufferViews, binBuf)
            val indices = readUShortScalarAccessor(accessors.getJSONObject(idxAccIdx), bufferViews, binBuf)

            var v = 0
            while (v + 2 < positions.size) {
                val px = positions[v]
                val py = positions[v + 1]
                val pz = positions[v + 2]
                if (px < minX) minX = px
                if (py < minY) minY = py
                if (pz < minZ) minZ = pz
                if (px > maxX) maxX = px
                if (py > maxY) maxY = py
                if (pz > maxZ) maxZ = pz
                v += 3
            }

            val matIdx = prim.optInt("material", -1)
            var matName = "default"
            val baseColor = floatArrayOf(0.5f, 0.5f, 0.5f, 1.0f)
            val emissive = floatArrayOf(0f, 0f, 0f)
            var metallic = 0.1f
            var roughness = 0.5f

            if (materials != null && matIdx in 0 until materials.length()) {
                val mat = materials.getJSONObject(matIdx)
                matName = mat.optString("name", "mat_$matIdx")
                val pbr = mat.optJSONObject("pbrMetallicRoughness")
                if (pbr != null) {
                    val bcf = pbr.optJSONArray("baseColorFactor")
                    if (bcf != null && bcf.length() >= 4) {
                        for (c in 0..3) baseColor[c] = bcf.optDouble(c, 1.0).toFloat()
                    }
                    metallic = pbr.optDouble("metallicFactor", 0.1).toFloat()
                    roughness = pbr.optDouble("roughnessFactor", 0.5).toFloat()
                }
                val em = mat.optJSONArray("emissiveFactor")
                if (em != null && em.length() >= 3) {
                    for (c in 0..2) emissive[c] = em.optDouble(c, 0.0).toFloat()
                }
            }

            primitivesOut.add(
                GlbPrimitive(
                    materialName = matName,
                    positions = positions,
                    normals = normals,
                    indices = indices,
                    baseColor = baseColor,
                    emissive = emissive,
                    metallic = metallic,
                    roughness = roughness
                )
            )
        }

        if (primitivesOut.isEmpty()) {
            return GlbLoadResult.Failure("No valid triangle primitives found in GLB")
        }

        val cx = (minX + maxX) * 0.5f
        val cy = (minY + maxY) * 0.5f
        val cz = (minZ + maxZ) * 0.5f
        val dx = maxX - minX
        val dy = maxY - minY
        val dz = maxZ - minZ
        val radius = (kotlin.math.sqrt((dx * dx + dy * dy + dz * dz).toDouble()) * 0.5).toFloat().coerceAtLeast(0.5f)

        return GlbLoadResult.Success(GlbModel(primitivesOut, cx, cy, cz, radius))
    }

    private fun readFloatVec3Accessor(
        accessor: JSONObject,
        bufferViews: org.json.JSONArray,
        binBuf: ByteBuffer
    ): FloatArray {
        val bv = bufferViews.getJSONObject(accessor.getInt("bufferView"))
        val byteOffset = bv.optInt("byteOffset", 0) + accessor.optInt("byteOffset", 0)
        val count = accessor.getInt("count")
        val out = FloatArray(count * 3)
        val dup = binBuf.duplicate().order(ByteOrder.LITTLE_ENDIAN)
        dup.position(byteOffset)
        for (i in out.indices) {
            out[i] = dup.float
        }
        return out
    }

    private fun readUShortScalarAccessor(
        accessor: JSONObject,
        bufferViews: org.json.JSONArray,
        binBuf: ByteBuffer
    ): ShortArray {
        val bv = bufferViews.getJSONObject(accessor.getInt("bufferView"))
        val byteOffset = bv.optInt("byteOffset", 0) + accessor.optInt("byteOffset", 0)
        val count = accessor.getInt("count")
        val out = ShortArray(count)
        val dup = binBuf.duplicate().order(ByteOrder.LITTLE_ENDIAN)
        dup.position(byteOffset)
        for (i in out.indices) {
            out[i] = dup.short
        }
        return out
    }
}
