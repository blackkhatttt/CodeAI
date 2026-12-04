# codeAI Neural Engine

Prototipo experimental de una IA neuronal propia para codeAI. El núcleo implementa un Transformer causal decoder-only en PyTorch y un tokenizer UTF-8 por bytes.

## Estado y limitaciones

- Arquitectura neuronal propia y tokenizador determinista.
- Entrenamiento supervisado desde JSONL.
- Entrenamiento remoto manual mediante GitHub Actions.
- Script experimental para Termux dentro de Ubuntu/proot en dispositivos ARM64 compatibles.
- Exportación ONNX para importar el modelo en Android.
- El modelo pequeño no es comparable a asistentes comerciales: la calidad depende de los datos, el tamaño y el cómputo disponible.

## Formato del dataset

Crea un archivo .jsonl dentro del repositorio, por ejemplo data/train.jsonl. Una entrada por línea:

    {"prompt":"¿Cómo declaro una variable en Python?","response":"Se usa nombre = valor."}
    {"text":"### Pregunta\n¿Qué es una función?\n### Respuesta\nUn bloque reutilizable de código."}

No incluyas contraseñas, tokens, claves privadas, datos personales ni código que no tengas permiso para usar. En un repositorio público, los datasets y artefactos que publiques pueden ser visibles para otras personas.

## Publicar y descargar el modelo ONNX en GitHub Releases

El workflow **Train and publish codeAI ONNX model** entrena el modelo y publica una GitHub Release con estos archivos:

- `codeai-small.onnx`: modelo para ejecutar en codeAI Android.
- `codeai-small.pt`: checkpoint PyTorch para continuar entrenando.
- `codeai-model.json`: metadatos, configuración y SHA-256.
- `codeai-small.onnx.sha256`: checksum del modelo.

Pasos:

1. Añade un dataset propio y revisado en `data/train.jsonl` (una entrada JSON por línea).
2. Abre **Actions → Train and publish codeAI ONNX model → Run workflow**.
3. Elige dataset, épocas, batch size, learning rate y un tag de release único.
4. Espera a que termine el entrenamiento, la exportación y la prueba de inferencia ONNX Runtime.
5. Abre **Releases** en GitHub y descarga `codeai-small.onnx`.
6. En Android, abre codeAI Chat → AI Studio → Importar modelo ONNX.

El workflow no publica un modelo aleatorio ni usa el pequeño dataset de ejemplo por defecto: exige que exista el dataset indicado. La calidad del modelo dependerá de la cantidad, calidad y permisos de los datos. El runner estándar usa CPU; GitHub no garantiza GPU.

## Entrenar con GitHub Actions

1. Sube el dataset JSONL al repositorio (por ejemplo, data/train.jsonl).
2. Abre Actions del repositorio.
3. Selecciona **Train codeAI Neural Core** y pulsa **Run workflow**.
4. Indica la ruta del dataset y los parámetros.
5. Al terminar, abre la ejecución y descarga el artefacto codeai-trained-models-....
6. Descomprime el ZIP y copia codeai-github.onnx al dispositivo.
7. En codeAI Chat abre AI Studio e importa el ONNX.

El workflow utiliza CPU de GitHub-hosted runners. No ofrece una GPU garantizada ni entrenamiento ilimitado; los límites dependen del plan y de GitHub. El workflow solo lee datasets ya guardados en el repositorio, no archivos privados del teléfono.

## Entrenar desde Termux (experimental)

PyTorch no suele instalarse directamente en el entorno nativo de Termux. La ruta propuesta usa Ubuntu dentro de proot y solo funcionará si existe una distribución/wheel de PyTorch compatible con la arquitectura y versión de Python del dispositivo. Es un entrenamiento diminuto de prueba, lento y limitado por RAM, temperatura y batería.

En Termux:

    pkg update
    pkg install git proot-distro
    proot-distro install ubuntu
    proot-distro login ubuntu

Dentro de Ubuntu:

    apt update
    apt install -y python3 python3-venv python3-pip git
    git clone https://github.com/blackkhatttt/CodeAI.git
    cd CodeAI
    python3 -m venv .venv
    source .venv/bin/activate
    python3 -m pip install --upgrade pip

Instala una versión de PyTorch compatible con tu Ubuntu/ARM64 siguiendo el selector oficial de PyTorch. Después ejecuta:

    bash scripts/train-termux.sh data/train.example.jsonl 2 1

Si no hay wheel compatible, usa GitHub Actions o una PC; no se recomienda compilar PyTorch entero en el teléfono.

## Entrenar en PC

Instala PyTorch apropiado para tu hardware y luego:

    python -m pip install -r requirements-ai.txt
    python -m ai_core.train --data data/train.jsonl --epochs 3

Los parámetros ajustables incluyen --batch-size, --lr, --max-seq-len, --d-model, --layers y --heads.

## Exportar e importar

    python -m ai_core.export_onnx --checkpoint models/codeai-small.pt --out models/codeai-small.onnx

En codeAI Chat abre AI Studio e importa el archivo ONNX.

## Probar chat y guardar correcciones

    python -m ai_core.chat --model models/codeai-small.pt

Las correcciones aprobadas se guardan como datos; no cambian los pesos hasta ejecutar otro entrenamiento.

## Arquitectura híbrida

- GitHub Actions: entrenamiento remoto CPU y entrega de checkpoints como artefactos temporales.
- Termux/Ubuntu: pruebas pequeñas en CPU cuando PyTorch ARM64 sea compatible.
- PC: opción recomendada para entrenamientos más grandes.
- Android: inferencia local ONNX; el entrenamiento de modelos grandes no es realista en la mayoría de teléfonos.

El motor no llama APIs externas.
