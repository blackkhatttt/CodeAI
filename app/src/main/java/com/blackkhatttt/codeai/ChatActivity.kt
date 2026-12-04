package com.blackkhatttt.codeai

import android.net.Uri
import android.os.Bundle
import android.widget.Toast
import androidx.activity.ComponentActivity
import androidx.activity.compose.rememberLauncherForActivityResult
import androidx.activity.compose.setContent
import androidx.activity.result.contract.ActivityResultContracts
import androidx.compose.foundation.layout.*
import androidx.compose.foundation.lazy.LazyColumn
import androidx.compose.foundation.lazy.items
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.filled.AttachFile
import androidx.compose.material.icons.filled.ArrowBack
import androidx.compose.material.icons.filled.Memory
import androidx.compose.material.icons.filled.Send
import androidx.compose.material.icons.filled.Tune
import androidx.compose.material3.*
import androidx.compose.runtime.*
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.unit.dp
import java.io.File

data class ChatMessage(val text: String, val fromUser: Boolean)

class ChatActivity : ComponentActivity() {
    private var modelPath by mutableStateOf<String?>(null)
    private var attachedText by mutableStateOf("")

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        modelPath = getPreferences(MODE_PRIVATE).getString("onnx_model_path", null)
        setContent {
            val modelPicker = rememberLauncherForActivityResult(ActivityResultContracts.OpenDocument()) { uri ->
                if (uri != null) importModel(uri)
            }
            val attachmentPicker = rememberLauncherForActivityResult(ActivityResultContracts.OpenDocument()) { uri ->
                if (uri != null) importAttachment(uri)
            }
            ChatScreen(
                modelName = modelPath?.let { File(it).name },
                onBack = { finish() },
                onChooseModel = { modelPicker.launch(arrayOf("*/*")) },
                onAttach = { attachmentPicker.launch(arrayOf("text/*", "application/json", "application/octet-stream")) },
                onSend = { prompt, useProjectContext, callback -> sendPrompt(prompt, useProjectContext, callback) }
            )
        }
    }

    private fun importModel(uri: Uri) {
        try {
            val directory = File(filesDir, "models").apply { mkdirs() }
            val destination = File(directory, "codeai-model.onnx")
            contentResolver.openInputStream(uri)?.use { input -> destination.outputStream().use { output -> input.copyTo(output) } }
                ?: throw IllegalStateException("No se pudo abrir el archivo")
            modelPath = destination.absolutePath
            getPreferences(MODE_PRIVATE).edit().putString("onnx_model_path", modelPath).apply()
            Toast.makeText(this, "Modelo importado. Comprueba que sea compatible con codeAI.", Toast.LENGTH_LONG).show()
        } catch (error: Exception) {
            Toast.makeText(this, "Error al importar el modelo: ${error.message}", Toast.LENGTH_LONG).show()
        }
    }

    private fun importAttachment(uri: Uri) {
        try {
            attachedText = contentResolver.openInputStream(uri)?.bufferedReader()?.use { it.readText() }?.take(12000)
                ?: throw IllegalStateException("No se pudo leer el archivo")
            Toast.makeText(this, "Archivo adjuntado al siguiente mensaje", Toast.LENGTH_SHORT).show()
        } catch (error: Exception) {
            Toast.makeText(this, "No se pudo adjuntar: ${error.message}", Toast.LENGTH_LONG).show()
        }
    }

    private fun sendPrompt(prompt: String, useProjectContext: Boolean, callback: (String) -> Unit) {
        val selectedModel = modelPath
        if (selectedModel.isNullOrBlank() || !File(selectedModel).exists()) {
            callback("Todavía no has importado un modelo ONNX. Abre AI Studio e importa un modelo exportado desde el Neural Core de codeAI.")
            return
        }
        val context = if (useProjectContext && attachedText.isNotBlank()) "\n\n### Archivo adjunto / contexto\n$attachedText" else ""
        val fullPrompt = "### Instrucción\nResponde como asistente de programación.\n### Pregunta\n$prompt$context\n### Respuesta\n"
        Thread {
            val answer = try {
                LocalModelRunner(selectedModel).use { it.generate(fullPrompt) }
                    .ifBlank { "El modelo no generó texto. Puede necesitar más entrenamiento." }
            } catch (error: Exception) {
                "No se pudo ejecutar el modelo local: ${error.message}"
            }
            runOnUiThread { callback(answer) }
        }.start()
    }
}

@OptIn(ExperimentalMaterial3Api::class)
@Composable
private fun ChatScreen(
    modelName: String?,
    onBack: () -> Unit,
    onChooseModel: () -> Unit,
    onAttach: () -> Unit,
    onSend: (String, Boolean, (String) -> Unit) -> Unit
) {
    val messages = remember { mutableStateListOf<ChatMessage>() }
    var input by remember { mutableStateOf("") }
    var useProjectContext by remember { mutableStateOf(true) }
    var busy by remember { mutableStateOf(false) }
    var showStudio by remember { mutableStateOf(false) }

    MaterialTheme {
        Scaffold(
            topBar = {
                TopAppBar(
                    title = {
                        Column {
                            Text("codeAI Chat", fontWeight = FontWeight.Bold)
                            Text(modelName ?: "Sin modelo cargado", style = MaterialTheme.typography.labelSmall)
                        }
                    },
                    navigationIcon = {
                        IconButton(onClick = onBack) { Icon(Icons.Default.ArrowBack, contentDescription = "Volver") }
                    },
                    actions = {
                        IconButton(onClick = { showStudio = true }) { Icon(Icons.Default.Tune, contentDescription = "Abrir AI Studio") }
                    }
                )
            },
            bottomBar = {
                Surface(tonalElevation = 3.dp) {
                    Column(Modifier.fillMaxWidth().padding(10.dp)) {
                        Row(verticalAlignment = Alignment.CenterVertically) {
                            Icon(Icons.Default.Memory, contentDescription = null, tint = MaterialTheme.colorScheme.primary)
                            Spacer(Modifier.width(8.dp))
                            Text("Incluir archivo adjunto en el contexto", style = MaterialTheme.typography.labelLarge)
                            Spacer(Modifier.weight(1f))
                            Switch(checked = useProjectContext, onCheckedChange = { useProjectContext = it })
                        }
                        Row(verticalAlignment = Alignment.Bottom, horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                            IconButton(onClick = onAttach) { Icon(Icons.Default.AttachFile, contentDescription = "Adjuntar archivo") }
                            OutlinedTextField(
                                value = input, onValueChange = { input = it },
                                modifier = Modifier.weight(1f), placeholder = { Text("Pregunta a codeAI...") }, maxLines = 5
                            )
                            IconButton(enabled = input.isNotBlank() && !busy, onClick = {
                                val question = input.trim()
                                input = ""
                                messages.add(ChatMessage(question, true))
                                busy = true
                                onSend(question, useProjectContext) { answer ->
                                    messages.add(ChatMessage(answer, false))
                                    busy = false
                                }
                            }) { Icon(Icons.Default.Send, contentDescription = "Enviar") }
                        }
                    }
                }
            }
        ) { padding ->
            Column(Modifier.fillMaxSize().padding(padding).padding(14.dp)) {
                if (messages.isEmpty()) {
                    Card(Modifier.fillMaxWidth()) {
                        Column(Modifier.padding(18.dp), verticalArrangement = Arrangement.spacedBy(8.dp)) {
                            Text("Tu asistente local", style = MaterialTheme.typography.titleLarge, fontWeight = FontWeight.Bold)
                            Text("Las respuestas se generan en el dispositivo con el modelo ONNX que importes. No se consulta una API externa.")
                            Text("Pulsa el icono de ajustes para importar un modelo compatible.", style = MaterialTheme.typography.bodySmall)
                        }
                    }
                }
                LazyColumn(Modifier.weight(1f).fillMaxWidth(), verticalArrangement = Arrangement.spacedBy(10.dp)) {
                    items(messages) { message ->
                        Row(Modifier.fillMaxWidth(), horizontalArrangement = if (message.fromUser) Arrangement.End else Arrangement.Start) {
                            Surface(
                                color = if (message.fromUser) MaterialTheme.colorScheme.primaryContainer else MaterialTheme.colorScheme.surfaceVariant,
                                shape = RoundedCornerShape(16.dp), modifier = Modifier.widthIn(max = 320.dp)
                            ) { Text(message.text, Modifier.padding(12.dp)) }
                        }
                    }
                    if (busy) item { Text("codeAI está generando…", color = MaterialTheme.colorScheme.onSurfaceVariant) }
                }
            }
        }
        if (showStudio) {
            AlertDialog(
                onDismissRequest = { showStudio = false },
                title = { Text("AI Studio") },
                text = {
                    Column(verticalArrangement = Arrangement.spacedBy(8.dp)) {
                        Text("Modelo actual: " + (modelName ?: "Ninguno"))
                        Text("Importa un archivo ONNX exportado desde el Neural Core de codeAI.")
                        Text("El entrenamiento se realiza en PC con PyTorch. Después exporta el checkpoint a ONNX y transfiérelo al dispositivo.")
                    }
                },
                confirmButton = {
                    Button(onClick = {
                        showStudio = false
                        onChooseModel()
                    }) { Text("Importar modelo ONNX") }
                },
                dismissButton = {
                    TextButton(onClick = { showStudio = false }) { Text("Cerrar") }
                }
            )
        }
    }
}
