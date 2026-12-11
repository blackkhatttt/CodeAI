# UniCodeAI Agent para Termux

Agente local de programación para Android/Termux, usando Nova sobre un servidor
local de `llama.cpp` y un modelo GGUF compatible con Qwen3.

## Estado

- [x] CLI conversacional conectada a `llama-server` por localhost.
- [x] Herramientas de listar, leer y buscar dentro del workspace.
- [x] Escritura con vista previa y confirmación explícita.
- [x] Comprobaciones predefinidas con confirmación.
- [x] Indicador de actividad y cronómetro de generación y herramientas.
- [x] Métricas de tokens y velocidad cuando llama-server devuelve usage.\n- [x] Caché de listados y bloqueo de llamadas repetidas.
- [x] Contexto acotado al prompt de sistema y los 12 mensajes recientes (máximo 10.000 caracteres).
- [x] Presupuesto adaptativo de salida: hasta 256 tokens para charla y 768 para tareas de código.\n- [x] Límite de 5 iteraciones de herramientas por solicitud.
- [x] Instrucciones lingüísticas bilingües mejoradas para español e inglés.
- [x] Restricción de rutas al workspace y bloqueo de carpetas/archivos sensibles.
- [x] Detección automática del workspace desde la carpeta actual.
- [x] Configuración interactiva del límite de tokens y temperatura al iniciar.
- [ ] Integración nativa GGUF en la app Android. La app actual todavía usa ONNX;
      esta migración no está terminada y no se debe importar un GGUF como si fuera ONNX.
- [ ] Empaquetado de llama.cpp para Android y selector/descargador GGUF en la app.

## Preparar Termux

Instala herramientas de compilación:

```sh
pkg update
pkg install git cmake clang make python
```

Compila llama.cpp para tu dispositivo:

```sh
git clone https://github.com/ggml-org/llama.cpp
cd llama.cpp
cmake -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --config Release -j2
```

Coloca estos tres archivos GGUF en `~/models/`:

- `Qwen3-0.6B-Q4_K_M.gguf` (fast)
- `Qwen3-1.7B-Q4_K_M.gguf` (max)
- `qwen2.5-coder-1.5b-instruct-q4_k_m.gguf` (coder)

Nova inicia y administra `llama-server` automáticamente. No abras otro servidor
manual en el puerto 8080. Si ya tienes uno ejecutándose en otra sesión de Termux,
ciérralo con `Ctrl+C` antes de iniciar el agente. El ejecutable esperado es
`~/llama.cpp/build/bin/llama-server`; puedes cambiarlo con `--llama-server`.

En otra sesión de Termux, clona UniCodeAI Agent una sola vez:

```sh
git clone https://github.com/blackkhatttt/UniCodeAI.git ~/UniCodeAI
```

Instala el comando global una sola vez desde el repositorio:

```sh
cd ~/UniCodeAI
bash termux/install.sh
```

Después, desde cualquier proyecto, inicia Nova con:

```sh
cd ~/mi-proyecto
UniCodeAI
```

El comando global apunta a esta instalación de UniCodeAI. Si guardaste el repositorio
en otra ruta o lo moviste, define `UNICODEAI_HOME` con la ruta correcta o vuelve a
ejecutar el instalador. También puedes pasar opciones al agente después del comando.

Nova detecta automáticamente la carpeta actual como workspace. Al iniciar pregunta
el máximo de tokens de salida (predeterminado: 768) y la temperatura (predeterminada:
0.15), carga el modelo `fast` (Qwen3-0.6B) y detecta automáticamente la carpeta actual.
Pulsa Enter para aceptar cada valor. Ya no necesitas escribir `--workspace`,
`--max-tokens` ni `--temperature`.

Un token no equivale exactamente a una palabra: es una unidad de texto que puede ser
una palabra, parte de una palabra o un signo. El límite controla cuánto puede generar
Nova en una respuesta. La temperatura controla la variabilidad de sus respuestas:
valores bajos suelen ser más estables y valores altos más variados.

Nova administra el servidor en segundo plano mientras el agente está abierto. Al salir, lo detiene automáticamente.

## Interfaz y sesiones

La terminal muestra un encabezado tipo chat, separa visualmente los mensajes y presenta métricas y actividad. Las conversaciones se guardan localmente en `~/.unicodeai/sessions/`, fuera de los proyectos. Al volver a abrir Nova desde una carpeta, recupera la sesión más reciente de ese workspace.\n\nComandos disponibles:\n- `/sessions`: ver conversaciones de todas las carpetas.\n- `/new`: iniciar una conversación nueva en el workspace actual.\n- `/switch ID`: cambiar a una sesión guardada; se recupera también su workspace asociado.\n- `/workspace`: mostrar la carpeta de trabajo.\n- `/help` y `/salir`.\n\nLas peticiones claras para listar archivos, como “dame todos los archivos que hay en la carpeta”, se enrutan directamente a la herramienta de listado en vez de depender de que el modelo pequeño produzca JSON correcto.


Comandos de modelo:
- `/model`: mostrar los modelos disponibles.
- `/model fast`: Qwen3-0.6B para respuestas rápidas.
- `/model max`: Qwen3-1.7B para tareas generales más exigentes.
- `/model coder`: Qwen2.5-Coder-1.5B-Instruct para programación.

Solo se carga un GGUF a la vez. El cambio detiene el servidor administrado por Nova,
inicia el modelo elegido y conserva el historial de la conversación. La selección se
guarda por sesión. El contexto inicial es de 2048 tokens para moderar el uso de RAM;
se puede ajustar con `--context`. Los archivos GGUF deben estar descargados previamente.

## Herramientas y seguridad

Nova puede solicitar listar, leer y buscar archivos dentro de la carpeta indicada.
Para escribir un archivo, el agente muestra una diferencia y exige escribir
`APLICAR`. Para ejecutar una comprobación, exige escribir `EJECUTAR`.

La primera versión solo permite estas comprobaciones:
- `compileall`
- `pytest`
- `unittest`
- `git_status`
- `diff_check`

Antes de ejecutar una herramienta, el controlador comprueba que la petición actual solicite explícitamente una acción sobre archivos o el proyecto. Chistes, saludos, preguntas generales y ejemplos de código en el chat no autorizan inspecciones del workspace. Si el modelo intenta usar una herramienta sin esa intención, la llamada se bloquea y se le pide responder directamente.

Durante cada solicitud, la terminal muestra el tiempo de generación, los tokens de salida y la velocidad cuando llama-server informa esos datos; si no los informa, muestra una estimación basada en palabras. También muestra la herramienta, su objetivo, duración y si reutilizó un resultado de caché. El cronómetro mide tiempo real; no revela razonamiento interno ni muestra tokens parciales. Las llamadas idénticas se bloquean y el ciclo se detiene al alcanzar 5 iteraciones. Para reducir el tiempo de evaluación del prompt, cada petición conserva el mensaje de sistema y como máximo los 12 mensajes más recientes, con un límite aproximado de 10.000 caracteres.

No existe ejecución de shell arbitraria. Las rutas fuera del workspace, enlaces que
escapen de él, `.git`, archivos `.env` y carpetas privadas están bloqueados.

## Limitaciones

El modelo 0.6B puede producir llamadas a herramientas mal formadas o no entender
tareas complejas. Si no genera JSON válido, Nova responderá sin ejecutar la acción.
Este agente no instala dependencias ni ejecuta comandos arbitrarios. La app Android
seguirá usando el motor anterior hasta completar la integración nativa de llama.cpp.
