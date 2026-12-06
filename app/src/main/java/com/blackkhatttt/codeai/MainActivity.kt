package com.blackkhatttt.codeai

import android.content.Intent
import android.net.Uri
import android.os.Bundle
import android.widget.Toast
import androidx.activity.ComponentActivity
import androidx.activity.compose.setContent
import androidx.activity.compose.rememberLauncherForActivityResult
import androidx.activity.result.contract.ActivityResultContracts
import androidx.compose.foundation.layout.*
import androidx.compose.foundation.lazy.LazyColumn
import androidx.compose.foundation.lazy.items
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.filled.Add
import androidx.compose.material.icons.filled.Code
import androidx.compose.material.icons.filled.ContentCopy
import androidx.compose.material.icons.filled.FileOpen
import androidx.compose.material.icons.filled.Share
import androidx.compose.material3.*
import androidx.compose.runtime.Composable
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.unit.dp
import androidx.core.content.FileProvider
import java.io.File
import java.text.SimpleDateFormat
import java.util.Date
import java.util.Locale

data class ImportedFile(val name: String, val path: String, val size: Long, val receivedAt: Long = System.currentTimeMillis())

class MainActivity : ComponentActivity() {
    private val inbox = androidx.compose.runtime.mutableStateListOf<ImportedFile>()

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        loadInbox()
        handleIncomingIntent(intent)
        setContent {
            UniUniCodeAIApp(
                files = inbox,
                onImport = { importUris(it) },
                onShare = { shareFile(it) },
                onCopy = { copyFile(it) },
                onOpen = { openEditor(it) },
                onChat = { startActivity(Intent(this, ChatActivity::class.java)) }
            )
        }
    }

    override fun onNewIntent(intent: Intent) {
        super.onNewIntent(intent)
        setIntent(intent)
        handleIncomingIntent(intent)
    }

    private fun loadInbox() {
        val directory = File(filesDir, "inbox")
        if (!directory.exists()) directory.mkdirs()
        inbox.clear()
        directory.listFiles()?.filter { it.isFile }?.sortedByDescending { it.lastModified() }?.forEach {
            inbox.add(ImportedFile(it.name, it.absolutePath, it.length(), it.lastModified()))
        }
    }

    private fun handleIncomingIntent(intent: Intent?) {
        if (intent == null) return
        when (intent.action) {
            Intent.ACTION_SEND -> {
                val uri = intent.getParcelableExtra<Uri>(Intent.EXTRA_STREAM)
                if (uri != null) importUris(listOf(uri))
                else intent.getCharSequenceExtra(Intent.EXTRA_TEXT)?.toString()?.takeIf { it.isNotBlank() }?.let {
                    saveText(it, "shared_code.txt")
                }
            }
            Intent.ACTION_SEND_MULTIPLE -> {
                val uris = intent.getParcelableArrayListExtra<Uri>(Intent.EXTRA_STREAM)
                if (!uris.isNullOrEmpty()) importUris(uris)
            }
            Intent.ACTION_VIEW -> intent.data?.let { importUris(listOf(it)) }
        }
    }

    private fun importUris(uris: List<Uri>) {
        val directory = File(filesDir, "inbox")
        if (!directory.exists()) directory.mkdirs()
        var imported = 0
        uris.forEach { uri ->
            try {
                val displayName = queryDisplayName(uri) ?: "imported_file_${System.currentTimeMillis()}"
                val safeName = displayName.replace(Regex("[^A-Za-z0-9._ -]"), "_")
                val destination = uniqueFile(directory, safeName)
                contentResolver.openInputStream(uri)?.use { input -> destination.outputStream().use { output -> input.copyTo(output) } }
                if (destination.exists()) imported++
            } catch (_: Exception) { }
        }
        loadInbox()
        val message = if (imported > 0) "Se importaron $imported archivo(s)" else "No se pudo importar el archivo"
        Toast.makeText(this, message, Toast.LENGTH_SHORT).show()
    }

    private fun saveText(text: String, name: String) {
        val directory = File(filesDir, "inbox")
        if (!directory.exists()) directory.mkdirs()
        uniqueFile(directory, name).writeText(text)
        loadInbox()
        Toast.makeText(this, "Código recibido en UniCodeAI", Toast.LENGTH_SHORT).show()
    }

    private fun queryDisplayName(uri: Uri): String? {
        contentResolver.query(uri, arrayOf(android.provider.OpenableColumns.DISPLAY_NAME), null, null, null)?.use { cursor ->
            if (cursor.moveToFirst()) {
                val index = cursor.getColumnIndex(android.provider.OpenableColumns.DISPLAY_NAME)
                if (index >= 0) return cursor.getString(index)
            }
        }
        return uri.lastPathSegment
    }

    private fun uniqueFile(directory: File, name: String): File {
        val clean = name.ifBlank { "imported_file" }
        var candidate = File(directory, clean)
        var counter = 1
        val dot = clean.lastIndexOf('.')
        val base = if (dot > 0) clean.substring(0, dot) else clean
        val extension = if (dot > 0) clean.substring(dot) else ""
        while (candidate.exists()) {
            candidate = File(directory, "${base}_$counter$extension")
            counter++
        }
        return candidate
    }

    private fun shareFile(file: ImportedFile) {
        try {
            val source = File(file.path)
            val sharedDirectory = File(filesDir, "shared")
            if (!sharedDirectory.exists()) sharedDirectory.mkdirs()
            val copy = File(sharedDirectory, source.name)
            source.copyTo(copy, overwrite = true)
            val uri = FileProvider.getUriForFile(this, "${packageName}.fileprovider", copy)
            val sendIntent = Intent(Intent.ACTION_SEND).apply {
                type = mimeTypeFor(source.name)
                putExtra(Intent.EXTRA_STREAM, uri)
                addFlags(Intent.FLAG_GRANT_READ_URI_PERMISSION)
            }
            startActivity(Intent.createChooser(sendIntent, "Compartir ${source.name}"))
        } catch (_: Exception) {
            Toast.makeText(this, "No se pudo compartir el archivo", Toast.LENGTH_SHORT).show()
        }
    }

    private fun openEditor(file: ImportedFile) {
        startActivity(Intent(this, EditorActivity::class.java).putExtra("file_path", file.path))
    }

    private fun copyFile(file: ImportedFile) {
        val text = runCatching { File(file.path).readText() }.getOrNull()
        if (text == null) {
            Toast.makeText(this, "No se pudo leer el archivo como texto", Toast.LENGTH_SHORT).show()
            return
        }
        val clipboard = getSystemService(CLIPBOARD_SERVICE) as android.content.ClipboardManager
        clipboard.setPrimaryClip(android.content.ClipData.newPlainText(file.name, text))
        Toast.makeText(this, "Código copiado", Toast.LENGTH_SHORT).show()
    }

    private fun mimeTypeFor(name: String): String = when (name.substringAfterLast('.', "").lowercase()) {
        "kt", "java", "cpp", "h", "c", "py", "js", "ts", "gd", "cs", "html", "css", "xml", "json", "md", "txt", "gradle" -> "text/plain"
        "zip" -> "application/zip"
        "pdf" -> "application/pdf"
        else -> "application/octet-stream"
    }
}

@OptIn(ExperimentalMaterial3Api::class)
@Composable
fun UniUniCodeAIApp(
    files: List<ImportedFile>,
    onImport: (List<Uri>) -> Unit,
    onShare: (ImportedFile) -> Unit,
    onCopy: (ImportedFile) -> Unit,
    onOpen: (ImportedFile) -> Unit,
    onChat: () -> Unit
) {
    val picker = androidx.activity.compose.rememberLauncherForActivityResult(ActivityResultContracts.OpenMultipleDocuments()) { uris ->
        if (uris.isNotEmpty()) onImport(uris)
    }
    MaterialTheme {
        Scaffold(topBar = {
            TopAppBar(title = {
                Row(verticalAlignment = Alignment.CenterVertically) {
                    Icon(Icons.Default.Code, contentDescription = null)
                    Spacer(Modifier.width(8.dp))
                    Text("UniCodeAI", fontWeight = FontWeight.Bold)
                }
            })
        }) { padding ->
            Column(
                modifier = Modifier.fillMaxSize().padding(padding).padding(18.dp),
                verticalArrangement = Arrangement.spacedBy(14.dp)
            ) {
                Card(colors = CardDefaults.cardColors(containerColor = MaterialTheme.colorScheme.primaryContainer), modifier = Modifier.fillMaxWidth()) {
                    Column(Modifier.padding(18.dp), verticalArrangement = Arrangement.spacedBy(8.dp)) {
                        Text("UniCodeAI Neural Assistant", style = MaterialTheme.typography.titleLarge, fontWeight = FontWeight.Bold)
                        Text("Abre tu chat local, importa un modelo ONNX y consulta código sin enviar tus archivos a una API externa.")
                        Button(onClick = onChat, modifier = Modifier.fillMaxWidth()) {
                            Text("Abrir UniCodeAI Chat")
                        }
                    }
                }
                Card(colors = CardDefaults.cardColors(containerColor = MaterialTheme.colorScheme.surfaceVariant), modifier = Modifier.fillMaxWidth()) {
                    Column(Modifier.padding(18.dp), verticalArrangement = Arrangement.spacedBy(8.dp)) {
                        Text("Intercambio de archivos", style = MaterialTheme.typography.titleLarge, fontWeight = FontWeight.Bold)
                        Text("Envía código desde ChatGPT, Claude, Gemini o tu administrador de archivos usando Compartir → UniCodeAI.")
                        Button(onClick = { picker.launch(arrayOf("*/*")) }, modifier = Modifier.fillMaxWidth()) {
                            Icon(Icons.Default.Add, contentDescription = null)
                            Text("  Importar archivos")
                        }
                    }
                }
                Row(Modifier.fillMaxWidth(), horizontalArrangement = Arrangement.SpaceBetween, verticalAlignment = Alignment.CenterVertically) {
                    Text("Bandeja de entrada", style = MaterialTheme.typography.titleMedium, fontWeight = FontWeight.Bold)
                    Text("${files.size} archivo(s)", style = MaterialTheme.typography.labelMedium)
                }
                if (files.isEmpty()) {
                    Surface(modifier = Modifier.fillMaxWidth(), color = MaterialTheme.colorScheme.surfaceVariant, shape = MaterialTheme.shapes.large) {
                        Column(Modifier.padding(22.dp), horizontalAlignment = Alignment.CenterHorizontally) {
                            Icon(Icons.Default.FileOpen, contentDescription = null)
                            Spacer(Modifier.height(8.dp))
                            Text("Todavía no hay archivos")
                            Text("Comparte un archivo desde otra aplicación para empezar.", style = MaterialTheme.typography.bodySmall)
                        }
                    }
                } else {
                    LazyColumn(verticalArrangement = Arrangement.spacedBy(10.dp)) {
                        items(files, key = { it.path }) { file ->
                            Card(Modifier.fillMaxWidth()) {
                                Column(Modifier.padding(14.dp), verticalArrangement = Arrangement.spacedBy(8.dp)) {
                                    Row(verticalAlignment = Alignment.CenterVertically) {
                                        Icon(Icons.Default.FileOpen, contentDescription = null)
                                        Column(Modifier.weight(1f).padding(start = 10.dp)) {
                                            Text(file.name, fontWeight = FontWeight.SemiBold)
                                            Text(formatFileInfo(file), style = MaterialTheme.typography.bodySmall, color = MaterialTheme.colorScheme.onSurfaceVariant)
                                        }
                                        TextButton(onClick = { onOpen(file) }) { Text("Abrir") }
                                    }
                                    HorizontalDivider()
                                    Row(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                                        OutlinedButton(onClick = { onCopy(file) }, modifier = Modifier.weight(1f)) {
                                            Icon(Icons.Default.ContentCopy, contentDescription = null)
                                            Text("  Copiar")
                                        }
                                        Button(onClick = { onShare(file) }, modifier = Modifier.weight(1f)) {
                                            Icon(Icons.Default.Share, contentDescription = null)
                                            Text("  Compartir")
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
    }
}

private fun formatFileInfo(file: ImportedFile): String {
    val size = if (file.size < 1024) "${file.size} B" else "${file.size / 1024} KB"
    val date = SimpleDateFormat("dd/MM/yyyy HH:mm", Locale.getDefault()).format(Date(file.receivedAt))
    return "$size · $date"
}
