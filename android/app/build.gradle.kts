import java.util.Properties

plugins {
    id("com.android.application")
    id("org.jetbrains.kotlin.android")
}

val keystoreProps = Properties().apply {
    val propsFile = rootProject.file("keystore.properties")
    if (propsFile.isFile) {
        propsFile.inputStream().use { load(it) }
    }
}

val mapsProps = Properties().apply {
    for (name in listOf("maps.properties", "local.properties")) {
        val propsFile = rootProject.file(name)
        if (propsFile.isFile) {
            propsFile.inputStream().use { load(it) }
        }
    }
}

fun signingProp(envKey: String, propKey: String): String? =
    System.getenv(envKey)?.takeIf { it.isNotBlank() }
        ?: keystoreProps.getProperty(propKey)?.takeIf { it.isNotBlank() }

val mapsApiKey: String = System.getenv("AGROADAS_MAPS_API_KEY")?.takeIf { it.isNotBlank() }
    ?: System.getenv("MAPS_API_KEY")?.takeIf { it.isNotBlank() }
    ?: mapsProps.getProperty("MAPS_API_KEY")?.takeIf { it.isNotBlank() && it != "YOUR_GOOGLE_MAPS_ANDROID_API_KEY" }
    ?: ""
val hasMapsApiKey: Boolean = mapsApiKey.isNotBlank()
if (hasMapsApiKey) {
    logger.lifecycle("AgroADAS Maps API key: configured locally (redacted, length=${mapsApiKey.length}).")
} else {
    logger.warn(
        "AgroADAS Maps API key: NOT configured — APK will fall back to offline local grid. " +
            "Set MAPS_API_KEY in gitignored android/maps.properties or AGROADAS_MAPS_API_KEY env var."
    )
}

val releaseStorePath = signingProp("AGROADAS_KEYSTORE_PATH", "storeFile")
val releaseStorePassword = signingProp("AGROADAS_KEYSTORE_PASSWORD", "storePassword")
val releaseKeyAlias = signingProp("AGROADAS_KEY_ALIAS", "keyAlias")
val releaseKeyPassword = signingProp("AGROADAS_KEY_PASSWORD", "keyPassword")
val hasProductionSigning = releaseStorePath != null &&
    file(releaseStorePath).isFile &&
    releaseStorePassword != null &&
    releaseKeyAlias != null &&
    releaseKeyPassword != null

android {
    namespace = "com.agroadas.controller"
    compileSdk = 34

    defaultConfig {
        applicationId = "com.agroadas.controller"
        minSdk = 29 // Android 10 minimum requirement
        targetSdk = 34
        versionCode = 1
        versionName = "1.0.0"

        manifestPlaceholders["MAPS_API_KEY"] = mapsApiKey
        buildConfigField("boolean", "MAPS_API_KEY_CONFIGURED", hasMapsApiKey.toString())
    }

    buildFeatures {
        buildConfig = true
    }

    signingConfigs {
        if (hasProductionSigning) {
            create("release") {
                storeFile = file(releaseStorePath!!)
                storePassword = releaseStorePassword
                keyAlias = releaseKeyAlias
                keyPassword = releaseKeyPassword
            }
        }
    }

    buildTypes {
        release {
            isMinifyEnabled = false
            signingConfig = if (hasProductionSigning) {
                logger.lifecycle("AgroADAS release APK: using configured production signing keystore.")
                signingConfigs.getByName("release")
            } else {
                logger.lifecycle(
                    "AgroADAS release APK: no production signing keystore configured; " +
                        "falling back to local Android debug keystore for local testing (NOT production-signed)."
                )
                signingConfigs.getByName("debug")
            }
        }
    }

    lint {
        checkReleaseBuilds = false
    }

    compileOptions {
        sourceCompatibility = JavaVersion.VERSION_17
        targetCompatibility = JavaVersion.VERSION_17
    }
    kotlinOptions {
        jvmTarget = "17"
    }
}

dependencies {
    implementation("androidx.core:core-ktx:1.13.1")
    implementation("androidx.appcompat:appcompat:1.7.0")
    implementation("com.google.android.material:material:1.12.0")
    implementation("com.google.android.gms:play-services-maps:18.2.0")
    implementation("com.google.android.gms:play-services-location:21.3.0")

    // Experimental visual tractor initialization (CameraX preview/analysis + ONNX Runtime inference)
    implementation("androidx.camera:camera-core:1.3.4")
    implementation("androidx.camera:camera-camera2:1.3.4")
    implementation("androidx.camera:camera-lifecycle:1.3.4")
    implementation("androidx.camera:camera-view:1.3.4")
    implementation("com.microsoft.onnxruntime:onnxruntime-android:1.18.0")

    testImplementation("junit:junit:4.13.2")
    testImplementation("org.json:json:20240303")
}
