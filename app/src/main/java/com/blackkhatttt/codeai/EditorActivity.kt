package com.blackkhatttt.codeai

import android.os.Bundle
import android.widget.Toast
import androidx.activity.ComponentActivity
import androidx.activity.compose.setContent
import androidx.compose.foundation.horizontalScroll
import androidx.compose.foundation.layout.*
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.verticalScroll
import androidx.compose.foundation.text.BasicTextField
import androidx.compose.material3.*
import androidx.compose.runtime.*
import androidx.compose.runtime.saveable.rememberSaveable
import androidx.compose.ui.Modifier
import androidx.compose.ui.text.font.FontFamily
import androidx.compose.ui.unit.dp
import java.io.File

class EditorActivity : ComponentActivity() {
    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        val file = intent.getStringExtra("file_path")?.let { File(it) }
        if (file == null || !file.exists() || !file.isFile) {
            Toast.makeText(this, "No se pudo abrir el archivo", Toast.LENGTH_SHORT).show()
            finish()
            return
        }
        val initialText = runCatching { file.readText() }.getOrElse {
            Toast.makeText(this, "No se pudo leer el archivo", Toast.LENGTH_SHORT).show()
            finish()
            return
        }
        setContent {
            MaterialTheme {
                EditorScreen(file.name, initialText) { text ->
                    runCatching { file.writeText(text) }
                        .onSuccess { Toast.makeText(this, "Archivo guardado", Toast.LENGTH_SHORT).show() }
                        .onFailure { Toast.makeText(this, "Error al guardar", Toast.LENGTH_SHORT).show() }
                }
            }
        }
    }
}

@OptIn(ExperimentalMaterial3Api::class)
@Composable
private fun EditorScreen(fileName: String, initialText: String, onSave: (String) -> Unit) {
    var code by rememberSaveable { mutableStateOf(initialText) }
    var mode by rememberSaveable { mutableStateOf("simple") }
    var analysis by remember { mutableStateOf<List<String>>(emptyList()) }
    Scaffold(topBar = {
        TopAppBar(title = { Text(fileName, maxLines = 1) }, actions = {
            TextButton(onClick = { onSave(code) }) { Text("Guardar") }
        })
    }) { padding ->
        Column(Modifier.fillMaxSize().padding(padding).padding(12.dp), verticalArrangement = Arrangement.spacedBy(10.dp)) {
            Row(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                FilterChip(selected = mode == "simple", onClick = { mode = "simple" }, label = { Text("Simple") })
                FilterChip(selected = mode == "ide", onClick = { mode = "ide" }, label = { Text("IDE") })
                Spacer(Modifier.weight(1f))
                Button(onClick = { analysis = CodeAnalyzer.analyze(fileName, code) }) { Text("Analizar") }
            }
            if (mode == "ide") Text("EDITOR · " + code.lines().size + " líneas", style = MaterialTheme.typography.labelSmall)
            Surface(Modifier.weight(1f).fillMaxWidth(), color = MaterialTheme.colorScheme.surfaceVariant, shape = MaterialTheme.shapes.medium) {
                Row(Modifier.fillMaxSize().padding(10.dp), horizontalArrangement = Arrangement.spacedBy(10.dp)) {
                    if (mode == "ide") {
                        Text((1..code.lines().size).joinToString("\n"), fontFamily = FontFamily.Monospace,
                            color = MaterialTheme.colorScheme.onSurfaceVariant, style = MaterialTheme.typography.bodySmall)
                    }
                    BasicTextField(
                        value = code,
                        onValueChange = { code = it },
                        modifier = Modifier.fillMaxSize().verticalScroll(rememberScrollState()).horizontalScroll(rememberScrollState()),
                        textStyle = MaterialTheme.typography.bodyMedium.copy(fontFamily = FontFamily.Monospace, color = MaterialTheme.colorScheme.onSurface),
                        decorationBox = { inner ->
                            Box {
                                if (code.isEmpty()) Text("Escribe tu código aquí…", color = MaterialTheme.colorScheme.onSurfaceVariant)
                                inner()
                            }
                        }
                    )
                }
            }
            if (analysis.isNotEmpty()) {
                Card(Modifier.fillMaxWidth()) {
                    Column(Modifier.fillMaxWidth().heightIn(max = 180.dp).verticalScroll(rememberScrollState()).padding(12.dp),
                        verticalArrangement = Arrangement.spacedBy(6.dp)) {
                        Text("Resultado del análisis", style = MaterialTheme.typography.titleSmall)
                        analysis.forEach { Text("• $it", style = MaterialTheme.typography.bodySmall) }
                    }
                }
            }
        }
    }
}
