# UniCodeAI Desktop

Linux desktop target built with Kotlin/JVM and Compose Desktop.

## Build locally

```bash
gradle :desktop:run
gradle :desktop:compileKotlin
gradle :desktop:packageDeb
```

## Ubuntu AppImage

GitHub Actions workflow: `.github/workflows/desktop-appimage.yml`

The workflow compiles the desktop module, packages the Linux application, wraps it as an AppImage, and uploads the result as a workflow artifact.

## Platform architecture

- Android remains in `:app` and continues to use Android APIs.
- Linux desktop lives in `:desktop` and uses JVM/Linux APIs.
- ONNX Runtime uses the JVM artifact on desktop and the Android artifact on Android.
- Model files and datasets are managed as local user files.

## Feature parity plan

The desktop shell exposes Editor, Chat, AI Studio, Training Center, and Settings. The initial commit establishes the independent desktop target and packaging pipeline. The remaining work is to port and validate each Android workflow on Linux, including model inference, project context, dataset training, model version management, and file exchange.
