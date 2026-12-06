package com.blackkhatttt.codeai.desktop

import androidx.compose.foundation.background
import androidx.compose.foundation.layout.*
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.verticalScroll
import androidx.compose.material3.*
import androidx.compose.runtime.*
import androidx.compose.ui.Modifier
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.unit.dp
import androidx.compose.ui.window.Window
import androidx.compose.ui.window.application
import java.awt.FileDialog
import java.awt.Frame
import java.io.File
import javax.swing.JFileChooser
import javax.swing.filechooser.FileNameExtensionFilter

private enum class Page(val label: String) {
    EDITOR("Editor"),
    CHAT("Chat local"),
    AI_STUDIO("AI Studio"),
    TRAINING("Training Center"),
    SETTINGS("Configuración")
}

fun main() = application {
    Window(
        onCloseRequest = ::exitApplication,
        title = "UniCodeAI Desktop",
        resizable = true
    ) {
        MaterialTheme {
            DesktopShell()
        }
    }
}

@Composable
private fun DesktopShell() {
    var page by remember { mutableStateOf(Page.EDITOR) }
    var projectRoot by remember { mutableStateOf<File?>(null) }
    var currentFile by remember { mutableStateOf<File?>(null) }
    var source by remember { mutableStateOf("// UniCodeAI Desktop\n// Abre un archivo o crea un proyecto para comenzar.\n") }
    var status by remember { mutableStateOf("Listo") }
    var chatInput by remember { mutableStateOf("") }
    var chatOutput by remember { mutableStateOf("El chat local estará disponible al importar un modelo ONNX compatible.") }
    var modelFile by remember { mutableStateOf<File?>(null) }
    var datasetFile by remember { mutableStateOf<File?>(null) }

    Row(Modifier.fillMaxSize().background(Color(0xFF101319))) {
        Column(
            Modifier.width(190.dp).fillMaxHeight().background(Color(0xFF171C24)).padding(12.dp),
            verticalArrangement = Arrangement.spacedBy(8.dp)
        ) {
            Text("UniCodeAI", style = MaterialTheme.typography.headlineMedium, color = Color.White)
            Text("DESKTOP 0.2.0", style = MaterialTheme.typography.labelSmall, color = Color(0xFF91A0B5))
            HorizontalDivider(color = Color(0xFF303947))
            Page.entries.forEach { item ->
                Button(
                    onClick = { page = item },
                    modifier = Modifier.fillMaxWidth(),
                    colors = ButtonDefaults.buttonColors(
                        containerColor = if (page == item) Color(0xFF315D9A) else Color(0xFF252D39)
                    )
                ) { Text(item.label) }
            }
            Spacer(Modifier.weight(1f))
            Text(projectRoot?.absolutePath ?: "Sin proyecto abierto", color = Color(0xFF91A0B5), style = MaterialTheme.typography.bodySmall)
            Text(status, color = Color(0xFF7DBD9A), style = MaterialTheme.typography.bodySmall)
        }

        Column(Modifier.weight(1f).fillMaxHeight().padding(18.dp)) {
            when (page) {
                Page.EDITOR -> {
                    Row(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                        Button(onClick = {
                            val selected = chooseDirectory()
                            if (selected != null) {
                                projectRoot = selected
                                status = "Proyecto: ${selected.name}"
                            }
                        }) { Text("Abrir proyecto") }
                        Button(onClick = {
                            val selected = chooseFile()
                            if (selected != null) {
                                currentFile = selected
                                source = runCatching { selected.readText() }.getOrElse { "" }
                                status = "Abierto: ${selected.name}"
                            }
                        }) { Text("Abrir archivo") }
                        Button(onClick = {
                            val target = currentFile
                            if (target != null) {
                                runCatching { target.writeText(source) }
                                    .onSuccess { status = "Guardado: ${target.name}" }
                                    .onFailure { status = "Error al guardar: ${it.message}" }
                            } else status = "Abre un archivo antes de guardar"
                        }) { Text("Guardar") }
                        Button(onClick = {
                            val target = chooseSaveFile()
                            if (target != null) {
                                currentFile = target
                                runCatching { target.writeText(source) }
                                    .onSuccess { status = "Creado: ${target.name}" }
                                    .onFailure { status = "Error: ${it.message}" }
                            }
                        }) { Text("Guardar como") }
                    }
                    Spacer(Modifier.height(12.dp))
                    Text(currentFile?.absolutePath ?: "Editor sin archivo", color = Color(0xFFB8C5D8))
                    Spacer(Modifier.height(8.dp))
                    OutlinedTextField(
                        value = source,
                        onValueChange = { source = it },
                        modifier = Modifier.fillMaxSize(),
                        textStyle = MaterialTheme.typography.bodyMedium,
                        label = { Text("Código") }
                    )
                }
                Page.CHAT -> {
                    Text("Chat local", style = MaterialTheme.typography.headlineMedium, color = Color.White)
                    Spacer(Modifier.height(12.dp))
                    Text(chatOutput, color = Color(0xFFD7DFEA))
                    Spacer(Modifier.height(12.dp))
                    OutlinedTextField(
                        value = chatInput,
                        onValueChange = { chatInput = it },
                        modifier = Modifier.fillMaxWidth(),
                        label = { Text("Escribe una pregunta sobre código") }
                    )
                    Spacer(Modifier.height(8.dp))
                    Button(onClick = {
                        chatOutput = if (modelFile == null) {
                            "Importa primero un modelo ONNX desde AI Studio. El modelo debe ser compatible con el tokenizer y las entradas que espera UniCodeAI."
                        } else {
                            "Modelo detectado: ${modelFile?.name}. La integración de inferencia y el formato del tokenizer se validarán en la siguiente etapa."
                        }
                        chatInput = ""
                    }) { Text("Enviar") }
                }
                Page.AI_STUDIO -> {
                    Text("AI Studio", style = MaterialTheme.typography.headlineMedium, color = Color.White)
                    Spacer(Modifier.height(8.dp))
                    Text("Gestiona los modelos locales de UniCodeAI.", color = Color(0xFFD7DFEA))
                    Spacer(Modifier.height(12.dp))
                    Button(onClick = {
                        val selected = chooseFile()
                        if (selected != null) {
                            modelFile = selected
                            status = "Modelo seleccionado: ${selected.name}"
                        }
                    }) { Text("Importar modelo ONNX") }
                    Spacer(Modifier.height(8.dp))
                    Text(modelFile?.absolutePath ?: "No hay un modelo seleccionado", color = Color(0xFFB8C5D8))
                    Text("Familias: Nova · Zun · Moonlet · Blackhole", color = Color(0xFF91A0B5))
                }
                Page.TRAINING -> {
                    Text("Training Center", style = MaterialTheme.typography.headlineMedium, color = Color.White)
                    Spacer(Modifier.height(8.dp))
                    Text("Selecciona y administra un dataset JSONL para los entrenamientos de UniCodeAI.", color = Color(0xFFD7DFEA))
                    Spacer(Modifier.height(12.dp))
                    Button(onClick = {
                        val selected = chooseFile()
                        if (selected != null) {
                            datasetFile = selected
                            status = "Dataset: ${selected.name}"
                        }
                    }) { Text("Abrir dataset JSONL") }
                    Spacer(Modifier.height(8.dp))
                    Text(datasetFile?.absolutePath ?: "Ningún dataset seleccionado", color = Color(0xFFB8C5D8))
                    Text("El entrenamiento local y la publicación de checkpoints se conectarán con ai_core y GitHub Actions en la siguiente etapa.", color = Color(0xFF91A0B5))
                }
                Page.SETTINGS -> {
                    Text("Configuración", style = MaterialTheme.typography.headlineMedium, color = Color.White)
                    Spacer(Modifier.height(8.dp))
                    Text("UniCodeAI Desktop 0.2.0 · Linux x64 · Kotlin/JVM", color = Color(0xFFD7DFEA))
                    Text("Los datos locales se guardarán en el directorio personal del usuario.", color = Color(0xFF91A0B5))
                }
            }
        }
    }
}

private fun chooseDirectory(): File? {
    val chooser = JFileChooser().apply { fileSelectionMode = JFileChooser.DIRECTORIES_ONLY }
    return if (chooser.showOpenDialog(null) == JFileChooser.APPROVE_OPTION) chooser.selectedFile else null
}

private fun chooseFile(): File? {
    val chooser = JFileChooser()
    return if (chooser.showOpenDialog(null) == JFileChooser.APPROVE_OPTION) chooser.selectedFile else null
}

private fun chooseSaveFile(): File? {
    val chooser = JFileChooser()
    return if (chooser.showSaveDialog(null) == JFileChooser.APPROVE_OPTION) chooser.selectedFile else null
}
