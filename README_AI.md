# codeAI Neural Engine 0.1.0

Primer prototipo experimental de una IA neuronal propia para codeAI. El núcleo implementa un Transformer causal decoder-only en PyTorch y un tokenizer UTF-8 por bytes.

## Estado

- [x] Arquitectura neuronal propia (prototipo pequeño).
- [x] Tokenizer determinista.
- [x] Entrenamiento supervisado desde JSONL.
- [x] Captura de correcciones aprobadas para entrenamientos posteriores.
- [x] Inferencia de consola en PC.
- [ ] Evaluación robusta con conjuntos de validación separados.
- [ ] Exportación optimizada para Android.
- [ ] Integración del chat en la aplicación Android.
- [ ] Entrenamiento incremental con checkpoints y rollback.

Este modelo inicial es una prueba de arquitectura, no un asistente comparable a modelos comerciales. Un modelo pequeño entrenado desde cero necesitará muchos datos y cómputo para desarrollar capacidades útiles.

## Preparar entorno en PC

Python 3.10+ recomendado. Instala PyTorch apropiado para tu CPU/GPU siguiendo el selector oficial de instalación de PyTorch; después instala `requirements-ai.txt`.

```bash
python -m pip install -r requirements-ai.txt
```

## Entrenar

Copia `data/train.example.jsonl` a `data/train.jsonl` y añade ejemplos JSONL. Cada línea puede contener `{"text":"..."}` o `{"prompt":"...","response":"..."}`.

```bash
python -m ai_core.train --data data/train.jsonl data/feedback.jsonl --epochs 3
```

## Exportar para Android

Después de entrenar, instala las dependencias y exporta el checkpoint:

```bash
python -m ai_core.export_onnx --checkpoint models/codeai-small.pt --out models/codeai-small.onnx
```

En codeAI Chat, abre AI Studio e importa el archivo `codeai-small.onnx`.

## Probar chat en PC

```bash
python -m ai_core.chat --model models/codeai-small.pt
```

## Guardar correcciones

```python
from ai_core.feedback import add_feedback
add_feedback("¿Cómo creo una función?", "En Python se usa def nombre(...):")
```

Las correcciones se guardan como datos; no cambian los pesos hasta ejecutar explícitamente un nuevo entrenamiento.

## Hardware híbrido

- PC: entrenamiento inicial y fine-tuning; una GPU compatible puede acelerarlo.
- Android: objetivo de inferencia local con un modelo exportado y optimizado. El entrenamiento de modelos grandes no es realista en la mayoría de móviles; se reservará para pruebas pequeñas y funciones experimentales.

El motor no llama APIs externas. Utiliza datasets con licencias y permisos adecuados, evitando secretos, claves y datos privados.
