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
            packageName = "unicodeai-desktop"
            packageVersion = "0.2.0"
            description = "UniCodeAI Desktop - local coding assistant"
            vendor = "UniCodeAI"
            linux {
                packageName = "unicodeai-desktop"
                menuGroup = "Development"
            }
        }
    }
}
