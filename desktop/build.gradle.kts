import org.jetbrains.compose.desktop.application.dsl.TargetFormat

plugins {
    id("org.jetbrains.kotlin.jvm")
    id("org.jetbrains.kotlin.plugin.compose")
    id("org.jetbrains.compose")
}

version = "0.2.0"

kotlin {
    jvmToolchain(17)
}

dependencies {
    implementation(compose.desktop.currentOs)
    implementation(compose.material3)
    implementation("com.microsoft.onnxruntime:onnxruntime:1.20.0")
}

compose.desktop {
    application {
        mainClass = "com.blackkhatttt.codeai.desktop.MainKt"
        nativeDistributions {
            targetFormats(TargetFormat.Deb)
            packageName = "codeai-desktop"
            packageVersion = "0.2.0"
            description = "codeAI Desktop - local coding assistant"
            vendor = "codeAI"
            linux {
                packageName = "codeai-desktop"
                menuGroup = "Development"
            }
        }
    }
}
