# Nova GGUF migration plan

## Target architecture

- One shared model family: Qwen3-0.6B GGUF Q4_K_M, branded as Nova.
- Android app: on-device llama.cpp inference; files are only available after the user
  attaches/imports them through Android's document picker or Sharesheet. No unrestricted
  filesystem access.
- Termux: local `llama-server` + UniCodeAI Agent CLI. The user selects the project
  workspace explicitly. The CLI tools are restricted to that workspace.
- Both clients use the same system identity and bilingual Spanish/English programming
  behavior. The small model may need additional prompt tuning and evaluation.

## Migration order

1. Add and test the Termux agent with safe workspace tools.
2. Integrate llama.cpp into Android using the upstream Android binding or a JNI layer.
3. Add GGUF import/download, size/hash checks, model metadata validation, and model
   selection. Keep ONNX support until GGUF inference passes tests.
4. Replace the ONNX runner in the chat screen with streaming llama.cpp inference.
5. Add shared bilingual programming evaluations and only then publish Nova GGUF.

## Important compatibility note

The current Android app still uses ONNX Runtime and its `LocalModelRunner` expects ONNX
files. A GGUF file is a different model format and cannot be loaded by that runner.
Do not rename a GGUF to `.onnx`, and do not remove the old engine until the native
GGUF engine builds and passes device tests.

The upstream llama.cpp Android example documents a Kotlin binding and GGUF metadata
reader. Its current sample has a newer minimum Android SDK than this app, so its
Gradle/NDK settings must be adapted rather than copied blindly:
https://github.com/ggml-org/llama.cpp/tree/master/examples/llama.android

Termux support documentation:
https://github.com/ggml-org/llama.cpp/blob/master/docs/android.md
