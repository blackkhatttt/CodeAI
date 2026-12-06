# UniCodeAI Model System

Sistema experimental de versiones, entrenamiento, evaluación y publicación de las familias oficiales de modelos UniCodeAI.

## Familias oficiales

- **Nova** — primera familia; primer objetivo de entrenamiento: `0.1.0`.
- **Zun** — familia posterior.
- **Moonlet** — familia posterior.
- **Blackhole** — familia posterior.

Los nombres identifican familias, no niveles de calidad garantizados. Cada familia mantiene su propia secuencia de versiones.

## Versionado

Usamos Semantic Versioning: `MAJOR.MINOR.PATCH`.

- `0.1.0`: primera versión experimental.
- `0.2.0`: mejora compatible de entrenamiento, datos o capacidades.
- `0.2.1`: corrección o ajuste pequeño.
- `1.0.0`: primera versión estable de esa familia, solo después de superar los criterios de evaluación.

Prelanzamientos posibles: `0.1.0-alpha.1`, `0.1.0-beta.1`, `0.1.0-rc.1`.

Cada release usa una etiqueta única, por ejemplo `codeai-nova-v0.1.0`. No reutilices una etiqueta publicada: crea una nueva versión.

## Entrenamiento con GitHub Actions

Abre [Train and publish UniCodeAI model](https://github.com/blackkhatttt/UniCodeAI/actions/workflows/publish-model.yml) y selecciona **Run workflow**.

Valores iniciales de prueba para Nova:

| Campo | Valor |
|---|---|
| Model name | Nova |
| Model version | 0.1.0 |
| Dataset | data/train.example.jsonl |
| Epochs | 3 |
| Batch size | 2 |
| Learning rate | 0.0003 |
| Max sequence length | 128 |

El dataset de ejemplo sirve para comprobar el pipeline; no es suficiente para producir un asistente de programación competente. Antes de entrenar un modelo útil, añade un dataset propio, revisado y con permisos de uso.

El workflow valida los datos, entrena en CPU, guarda un checkpoint, exporta ONNX, valida el grafo y ejecuta una prueba de inferencia. Después publica una GitHub Release con cuatro archivos:

- `codeai-nova-0.1.0.onnx`: modelo para inferencia.
- `codeai-nova-0.1.0.pt`: checkpoint PyTorch con configuración y metadatos.
- `codeai-nova-0.1.0.json`: manifiesto de versión y entrenamiento.
- `codeai-nova-0.1.0.onnx.sha256`: checksum SHA-256.

Los nombres cambian automáticamente según familia y versión.

## Registro de entrenamiento

El manifiesto JSON registra:

- Identidad y versión del modelo.
- Fecha de entrenamiento y commit de Git.
- ID y número de ejecución de Actions.
- Archivos del dataset y su SHA-256.
- Número de registros y bloques de entrenamiento.
- Épocas, batch size, learning rate y dispositivo.
- Configuración del Transformer.
- Loss promedio por época.
- Configuración del tokenizer.
- Checksum del archivo ONNX y nombres de los artefactos.

El checkpoint PyTorch incluye el mismo manifiesto junto a `config` y `state_dict`. Esto permite auditar qué se entrenó y con qué configuración. El workflow actual empieza desde pesos inicializados; no continúa automáticamente desde un checkpoint anterior.

## Criterios antes de declarar una versión estable

1. Dataset revisado, legal y sin secretos ni datos personales.
2. Entrenamiento completado sin errores.
3. ONNX válido y prueba de inferencia superada.
4. Pruebas de calidad separadas del loss de entrenamiento.
5. Pruebas de regresión y compatibilidad con el runtime Android.
6. Revisión del tamaño, latencia y memoria en dispositivos objetivo.

Una ejecución verde confirma que el pipeline terminó y el modelo puede ejecutarse; no demuestra por sí sola que sus respuestas sean correctas o útiles.

## Limitaciones actuales

- Runner estándar de GitHub Actions con CPU; no se garantiza GPU.
- El entrenamiento desde cero con el pequeño Transformer actual es experimental.
- El export ONNX requiere una arquitectura/tokenizer compatibles con el runtime Android actual.
- La evaluación de calidad avanzada y el entrenamiento incremental/reanudación todavía no están automatizados.
- Los artefactos publicados en Releases son públicos si el repositorio es público.
