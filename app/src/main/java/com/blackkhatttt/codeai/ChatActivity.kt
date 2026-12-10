package com.blackkhatttt.codeai

import android.net.Uri
import android.content.ContentValues
import android.os.Build
import android.os.Environment
import android.provider.MediaStore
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
import org.json.JSONObject
import java.io.File
import java.security.DigestInputStream
import java.security.MessageDigest
import java.net.HttpURLConnection
import java.net.URL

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
                onDownloadLatest = { downloadLatestModel() },
                onAttach = { attachmentPicker.launch(arrayOf("text/*", "application/json", "application/octet-stream")) },
                onSend = { prompt, useProjectContext, callback -> sendPrompt(prompt, useProjectContext, callback) }
            )
        }
    }

    private fun saveImportedModel(source: File) {
        val directory = File(filesDir, "models").apply { mkdirs() }
        val destination = File(directory, "codeai-model.onnx")
        val temporary = File(directory, "codeai-model.onnx.tmp")
        source.copyTo(temporary, overwrite = true)
        if (!temporary.renameTo(destination)) {
            temporary.delete()
            throw IllegalStateException("No se pudo guardar el modelo")
        }
        // A manually imported ONNX file has no guaranteed matching BPE sidecar.
        File(directory, "codeai-model.onnx.tokenizer.json").delete()
        modelPath = destination.absolutePath
        getPreferences(MODE_PRIVATE).edit().putString("onnx_model_path", modelPath).apply()
    }

    private fun importModel(uri: Uri) {
        try {
            val directory = File(filesDir, "models").apply { mkdirs() }
            val temporary = File(directory, "imported-model.tmp")
            contentResolver.openInputStream(uri)?.use { input ->
                temporary.outputStream().use { output -> input.copyTo(output) }
            } ?: throw IllegalStateException("No se pudo abrir el archivo")
            saveImportedModel(temporary)
            temporary.delete()
            Toast.makeText(this, "Modelo ONNX importado.", Toast.LENGTH_LONG).show()
        } catch (error: Exception) {
            Toast.makeText(this, "Error al importar el modelo: ${error.message}", Toast.LENGTH_LONG).show()
        }
    }

    private fun downloadLatestModel() {
        Toast.makeText(this, "Buscando el último modelo de UniCodeAI…", Toast.LENGTH_SHORT).show()
        Thread {
            try {
                val apiConnection = (URL("https://api.github.com/repos/blackkhatttt/UniCodeAI/releases/latest")
                    .openConnection() as HttpURLConnection).apply {
                    requestMethod = "GET"
                    connectTimeout = 15000
                    readTimeout = 20000
                    setRequestProperty("Accept", "application/vnd.github+json")
                    setRequestProperty("User-Agent", "codeAI-Android")
                }
                val releaseJson = try {
                    if (apiConnection.responseCode !in 200..299) {
                        throw IllegalStateException("GitHub respondió HTTP \${apiConnection.responseCode}.")
                    }
                    apiConnection.inputStream.bufferedReader().use { it.readText() }
                } finally {
                    apiConnection.disconnect()
                }

                val release = JSONObject(releaseJson)
                val assets = release.getJSONArray("assets")
                val releaseTag = release.optString("tag_name")
                val modelAssets = (0 until assets.length())
                    .map { assets.getJSONObject(it) }
                    .filter { asset ->
                        val name = asset.optString("name")
                        name.startsWith("codeai-") &&
                            name.endsWith(".onnx", ignoreCase = true) &&
                            !name.endsWith(".onnx.sha256", ignoreCase = true)
                    }
                val matchingAsset = modelAssets.firstOrNull { asset ->
                    val name = asset.optString("name")
                    releaseTag.removePrefix("codeai-").let { tag ->
                        tag.isNotBlank() && name.contains(tag.replace("-v", "-"), ignoreCase = true)
                    }
                } ?: modelAssets.firstOrNull()
                    ?: throw IllegalStateException("La Release \${releaseTag} no contiene ningún modelo ONNX.")

                val assetName = matchingAsset.optString("name")
                val tokenizerAssetName = assetName.removeSuffix(".onnx") + ".tokenizer.json"
                val tokenizerAsset = (0 until assets.length())
                    .map { assets.getJSONObject(it) }
                    .firstOrNull { it.optString("name").equals(tokenizerAssetName, ignoreCase = true) }
                // Nova 0.4+ releases require their paired BPE tokenizer. Never silently
                // fall back to the legacy 259-token tokenizer for a newer ONNX model.
                val requiresBpeTokenizer = releaseTag.contains("0.4", ignoreCase = true) ||
                    releaseTag.contains("0.5", ignoreCase = true) ||
                    releaseTag.contains("1.", ignoreCase = true)
                val assetUrl = matchingAsset.optString("browser_download_url")
                    .takeIf { it.startsWith("https://github.com/blackkhatttt/UniCodeAI/releases/download/") }
                    ?: throw IllegalStateException("GitHub no proporcionó una URL oficial válida.")
                val expectedSize = matchingAsset.optLong("size", -1L)
                val expectedDigest = matchingAsset.optString("digest").removePrefix("sha256:")
                if (expectedSize <= 0L) throw IllegalStateException("GitHub no informó el tamaño del modelo.")
                if (expectedSize > 1024L * 1024L * 1024L) {
                    throw IllegalStateException("El modelo supera el límite de descarga de 1 GB.")
                }

                val directory = File(filesDir, "models").apply { mkdirs() }
                val temporary = File(directory, "codeai-model.onnx.download")
                val destination = File(directory, "codeai-model.onnx")
                val backup = File(directory, "codeai-model.onnx.backup")
                val connection = (URL(assetUrl).openConnection() as HttpURLConnection).apply {
                    instanceFollowRedirects = true
                    connectTimeout = 30000
                    readTimeout = 120000
                    setRequestProperty("User-Agent", "codeAI-Android")
                    setRequestProperty("Accept", "application/octet-stream")
                }
                val tokenizerTemporary = File(directory, "codeai-model.onnx.tokenizer.tmp")

                var hasEmbeddedTokenizer = false
                try {
                    if (connection.responseCode !in 200..299) {
                        throw IllegalStateException("GitHub no entregó el archivo: HTTP \${connection.responseCode}.")
                    }
                    val digest = MessageDigest.getInstance("SHA-256")
                    connection.inputStream.use { raw ->
                        DigestInputStream(raw, digest).use { input ->
                            temporary.outputStream().buffered().use { output -> input.copyTo(output) }
                        }
                    }

                    if (!temporary.exists() || temporary.length() != expectedSize) {
                        throw IllegalStateException(
                            "Descarga incompleta: \${temporary.length()} de \${expectedSize} bytes."
                        )
                    }
                    val actualDigest = digest.digest().joinToString("") { "%02x".format(it) }
                    if (expectedDigest.isNotBlank() && !actualDigest.equals(expectedDigest, ignoreCase = true)) {
                        throw IllegalStateException("La verificación SHA-256 falló. El modelo no se instaló.")
                    }

                    val testEnvironment = ai.onnxruntime.OrtEnvironment.getEnvironment()
                    var onnxOutputVocabSize = -1
                    val embeddedTokenizerJson = testEnvironment.createSession(temporary.absolutePath).use { testSession ->
                        val outputInfo = testSession.outputInfo.values.firstOrNull()?.info
                            as? ai.onnxruntime.TensorInfo
                        onnxOutputVocabSize = outputInfo?.shape?.lastOrNull()?.toInt() ?: -1
                        testSession.metadata.customMetadata["unicodeai.tokenizer.json"]
                    }
                    hasEmbeddedTokenizer = !embeddedTokenizerJson.isNullOrBlank()
                    if (onnxOutputVocabSize < 259) {
                        throw IllegalStateException(
                            "No se pudo validar la dimensión de vocabulario de la salida ONNX."
                        )
                    }
                    if (hasEmbeddedTokenizer) {
                        val embedded = JSONObject(embeddedTokenizerJson!!)
                        val embeddedVocab = embedded.optInt("vocab_size", -1)
                        if (embedded.optString("type") != "byte_bpe" ||
                            embeddedVocab != onnxOutputVocabSize) {
                            throw IllegalStateException(
                                "Tokenizer/model incompatibles: tokenizer=$embeddedVocab, salida ONNX=$onnxOutputVocabSize."
                            )
                        }
                    }
                    if (requiresBpeTokenizer && tokenizerAsset == null && !hasEmbeddedTokenizer) {
                        throw IllegalStateException(
                            "El ONNX $assetName no contiene tokenizer integrado y la Release no incluye su archivo BPE."
                        )
                    }

                    val tokenizerDestination = File(directory, "codeai-model.onnx.tokenizer.json")
                    val tokenizerBackup = File(directory, "codeai-model.onnx.tokenizer.backup")
                    if (tokenizerAsset != null && !hasEmbeddedTokenizer) {
                        val tokenizerUrl = tokenizerAsset.optString("browser_download_url")
                            .takeIf { it.startsWith("https://github.com/blackkhatttt/UniCodeAI/releases/download/") }
                            ?: throw IllegalStateException("GitHub no proporcionó la URL oficial del tokenizer.")
                        val tokenizerSize = tokenizerAsset.optLong("size", -1L)
                        if (tokenizerSize <= 0L || tokenizerSize > 10L * 1024L * 1024L) {
                            throw IllegalStateException("Tamaño del tokenizer BPE no válido.")
                        }
                        val tokenizerConnection = (URL(tokenizerUrl).openConnection() as HttpURLConnection).apply {
                            instanceFollowRedirects = true
                            connectTimeout = 20000
                            readTimeout = 30000
                            setRequestProperty("User-Agent", "UniCodeAI-Android")
                        }
                        try {
                            if (tokenizerConnection.responseCode !in 200..299) {
                                throw IllegalStateException("No se pudo descargar el tokenizer BPE.")
                            }
                            tokenizerConnection.inputStream.use { input ->
                                tokenizerTemporary.outputStream().buffered().use { output -> input.copyTo(output) }
                            }
                        } finally {
                            tokenizerConnection.disconnect()
                        }
                        if (!tokenizerTemporary.exists() || tokenizerTemporary.length() != tokenizerSize) {
                            throw IllegalStateException("Descarga incompleta del tokenizer BPE.")
                        }
                        val tokenizerDigest = MessageDigest.getInstance("SHA-256")
                            .digest(tokenizerTemporary.readBytes())
                            .joinToString("") { "%02x".format(it) }
                        val expectedTokenizerDigest = tokenizerAsset.optString("digest").removePrefix("sha256:")
                        if (expectedTokenizerDigest.isNotBlank() &&
                            !tokenizerDigest.equals(expectedTokenizerDigest, ignoreCase = true)) {
                            throw IllegalStateException("La verificación SHA-256 del tokenizer falló.")
                        }
                        val tokenizerJson = JSONObject(tokenizerTemporary.readText(Charsets.UTF_8))
                        val sidecarVocab = tokenizerJson.optInt("vocab_size", -1)
                        if (tokenizerJson.optString("type") != "byte_bpe" ||
                            sidecarVocab != onnxOutputVocabSize) {
                            throw IllegalStateException(
                                "Tokenizer/model incompatibles: tokenizer=$sidecarVocab, salida ONNX=$onnxOutputVocabSize."
                            )
                        }
                    } else {
                        // Older 259-token releases use the built-in byte-level tokenizer.
                    }

                    tokenizerBackup.delete()
                    if (tokenizerDestination.exists() && !tokenizerDestination.renameTo(tokenizerBackup)) {
                        throw IllegalStateException("No se pudo respaldar el tokenizer anterior.")
                    }
                    if (tokenizerAsset != null && !hasEmbeddedTokenizer && !tokenizerTemporary.renameTo(tokenizerDestination)) {
                        if (tokenizerBackup.exists()) tokenizerBackup.renameTo(tokenizerDestination)
                        throw IllegalStateException("No se pudo instalar el tokenizer BPE.")
                    }

                    backup.delete()
                    if (destination.exists() && !destination.renameTo(backup)) {
                        tokenizerDestination.delete()
                        if (tokenizerBackup.exists()) tokenizerBackup.renameTo(tokenizerDestination)
                        throw IllegalStateException("No se pudo respaldar el modelo anterior.")
                    }
                    if (!temporary.renameTo(destination)) {
                        if (backup.exists()) backup.renameTo(destination)
                        tokenizerDestination.delete()
                        if (tokenizerBackup.exists()) tokenizerBackup.renameTo(tokenizerDestination)
                        throw IllegalStateException("No se pudo mover el modelo descargado a su ubicación final.")
                    }
                    backup.delete()
                    tokenizerBackup.delete()
                } finally {
                    connection.disconnect()
                    temporary.delete()
                    tokenizerTemporary.delete()
                }

                var publicCopyMessage = ""
                if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.Q) {
                    var downloadUri: Uri? = null
                    try {
                        val values = ContentValues().apply {
                            put(MediaStore.Downloads.DISPLAY_NAME, assetName)
                            put(MediaStore.Downloads.MIME_TYPE, "application/octet-stream")
                            put(MediaStore.Downloads.RELATIVE_PATH, Environment.DIRECTORY_DOWNLOADS + "/codeAI")
                            put(MediaStore.Downloads.IS_PENDING, 1)
                        }
                        downloadUri = contentResolver.insert(MediaStore.Downloads.EXTERNAL_CONTENT_URI, values)
                            ?: throw IllegalStateException("Android no permitió crear el archivo en Descargas.")
                        contentResolver.openOutputStream(downloadUri, "w")?.use { output ->
                            destination.inputStream().use { input -> input.copyTo(output) }
                        } ?: throw IllegalStateException("No se pudo escribir la copia en Descargas.")
                        val completed = ContentValues().apply {
                            put(MediaStore.Downloads.IS_PENDING, 0)
                        }
                        contentResolver.update(downloadUri, completed, null, null)

                        // Keep the paired tokenizer beside the ONNX in the user's Downloads folder too.
                        if (tokenizerAsset != null && !hasEmbeddedTokenizer) {
                            var tokenizerUri: Uri? = null
                            try {
                                val tokenizerValues = ContentValues().apply {
                                    put(MediaStore.Downloads.DISPLAY_NAME, tokenizerAssetName)
                                    put(MediaStore.Downloads.MIME_TYPE, "application/json")
                                    put(MediaStore.Downloads.RELATIVE_PATH, Environment.DIRECTORY_DOWNLOADS + "/codeAI")
                                    put(MediaStore.Downloads.IS_PENDING, 1)
                                }
                                tokenizerUri = contentResolver.insert(
                                    MediaStore.Downloads.EXTERNAL_CONTENT_URI, tokenizerValues
                                ) ?: throw IllegalStateException("No se pudo crear la copia del tokenizer.")
                                contentResolver.openOutputStream(tokenizerUri, "w")?.use { output ->
                                    File(filesDir, "models/codeai-model.onnx.tokenizer.json")
                                        .inputStream().use { input -> input.copyTo(output) }
                                } ?: throw IllegalStateException("No se pudo copiar el tokenizer a Descargas.")
                                contentResolver.update(tokenizerUri, ContentValues().apply {
                                    put(MediaStore.Downloads.IS_PENDING, 0)
                                }, null, null)
                            } catch (tokenizerCopyError: Exception) {
                                tokenizerUri?.let { contentResolver.delete(it, null, null) }
                                throw tokenizerCopyError
                            }
                        }
                        publicCopyMessage = if (hasEmbeddedTokenizer) {
                            "\nTokenizer BPE integrado dentro del ONNX."
                        } else if (tokenizerAsset != null) {
                            "\nModelo y tokenizer guardados en Descargas/codeAI/"
                        } else {
                            "\nModelo guardado en Descargas/codeAI/"
                        }
                    } catch (exportError: Exception) {
                        downloadUri?.let { contentResolver.delete(it, null, null) }
                        publicCopyMessage = "\nEl modelo quedó instalado en UniCodeAI, pero no se pudo copiar a Descargas: \${exportError.message}"
                    }
                } else {
                    publicCopyMessage = "\nGuardado en el almacenamiento interno de UniCodeAI (Android anterior a 10)."
                }

                runOnUiThread {
                    modelPath = destination.absolutePath
                    getPreferences(MODE_PRIVATE).edit().putString("onnx_model_path", modelPath).apply()
                    Toast.makeText(
                        this,
                        "Modelo \${releaseTag} descargado, verificado e instalado.\${publicCopyMessage}",
                        Toast.LENGTH_LONG
                    ).show()
                }
            } catch (error: Exception) {
                runOnUiThread {
                    Toast.makeText(this, "Descarga no completada: \${error.message}", Toast.LENGTH_LONG).show()
                }
            }
        }.start()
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
            callback("Todavía no has importado un modelo ONNX. Abre AI Studio y descarga el último modelo de GitHub o importa uno propio.")
            return
        }
        // Keep the exact prompt markers used by ai_core.train.InstructionDataset.
        // The previous extra instruction header was never present in training data.
        val context = if (useProjectContext && attachedText.isNotBlank()) "\n\n### Archivo adjunto / contexto\n$attachedText" else ""
        val fullPrompt = "### Pregunta\n$prompt$context\n### Respuesta\n"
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
    onDownloadLatest: () -> Unit,
    onAttach: () -> Unit,
    onSend: (String, Boolean, (String) -> Unit) -> Unit
) {
    val messages = remember { mutableStateListOf<ChatMessage>() }
    var input by remember { mutableStateOf("") }
    var useProjectContext by remember { mutableStateOf(true) }
    var busy by remember { mutableStateOf(false) }
    var showStudio by remember { mutableStateOf(false) }

    val appColors = darkColorScheme(
        primary = androidx.compose.ui.graphics.Color(0xFF8B9CFF),
        onPrimary = androidx.compose.ui.graphics.Color(0xFF10142A),
        primaryContainer = androidx.compose.ui.graphics.Color(0xFF27345F),
        onPrimaryContainer = androidx.compose.ui.graphics.Color(0xFFE0E5FF),
        secondary = androidx.compose.ui.graphics.Color(0xFF75D6C5),
        background = androidx.compose.ui.graphics.Color(0xFF0B0D14),
        surface = androidx.compose.ui.graphics.Color(0xFF121622),
        surfaceVariant = androidx.compose.ui.graphics.Color(0xFF202638),
        onSurface = androidx.compose.ui.graphics.Color(0xFFE9ECF5),
        onSurfaceVariant = androidx.compose.ui.graphics.Color(0xFFB5BED2),
        outline = androidx.compose.ui.graphics.Color(0xFF39445B)
    )

    MaterialTheme(colorScheme = appColors) {
        Scaffold(
            containerColor = appColors.background,
            topBar = {
                TopAppBar(
                    title = {
                        Column(verticalArrangement = Arrangement.spacedBy(2.dp)) {
                            Text("UniCodeAI", fontWeight = FontWeight.Bold)
                            Row(verticalAlignment = Alignment.CenterVertically) {
                                Surface(
                                    shape = RoundedCornerShape(50),
                                    color = if (modelName != null) appColors.secondary.copy(alpha = 0.16f)
                                            else appColors.surfaceVariant
                                ) {
                                    Text(
                                        if (modelName != null) "NOVA · " + modelName else "SIN MODELO",
                                        modifier = Modifier.padding(horizontal = 8.dp, vertical = 3.dp),
                                        style = MaterialTheme.typography.labelSmall,
                                        color = if (modelName != null) appColors.secondary else appColors.onSurfaceVariant
                                    )
                                }
                            }
                        }
                    },
                    navigationIcon = {
                        IconButton(onClick = onBack) {
                            Icon(Icons.Default.ArrowBack, contentDescription = "Volver")
                        }
                    },
                    actions = {
                        IconButton(onClick = { showStudio = true }) {
                            Icon(Icons.Default.Tune, contentDescription = "AI Studio")
                        }
                    },
                    colors = TopAppBarDefaults.topAppBarColors(
                        containerColor = appColors.background,
                        titleContentColor = appColors.onSurface,
                        navigationIconContentColor = appColors.onSurface,
                        actionIconContentColor = appColors.onSurfaceVariant
                    )
                )
            },
            bottomBar = {
                Surface(
                    modifier = Modifier.fillMaxWidth().navigationBarsPadding().imePadding(),
                    color = appColors.surface,
                    tonalElevation = 8.dp,
                    shadowElevation = 12.dp
                ) {
                    Column(
                        modifier = Modifier.fillMaxWidth().padding(start = 12.dp, end = 12.dp, top = 10.dp, bottom = 10.dp),
                        verticalArrangement = Arrangement.spacedBy(8.dp)
                    ) {
                        Row(
                            modifier = Modifier.fillMaxWidth(),
                            verticalAlignment = Alignment.CenterVertically
                        ) {
                            Icon(Icons.Default.Memory, contentDescription = null, tint = appColors.secondary)
                            Spacer(Modifier.width(8.dp))
                            Text("Contexto del proyecto", style = MaterialTheme.typography.labelMedium, color = appColors.onSurfaceVariant)
                            Spacer(Modifier.weight(1f))
                            Switch(checked = useProjectContext, onCheckedChange = { useProjectContext = it })
                        }
                        Row(
                            modifier = Modifier.fillMaxWidth(),
                            verticalAlignment = Alignment.Bottom,
                            horizontalArrangement = Arrangement.spacedBy(8.dp)
                        ) {
                            IconButton(onClick = onAttach, modifier = Modifier.size(48.dp)) {
                                Icon(Icons.Default.AttachFile, contentDescription = "Adjuntar archivo")
                            }
                            OutlinedTextField(
                                value = input,
                                onValueChange = { input = it },
                                modifier = Modifier.weight(1f),
                                placeholder = { Text("Escribe un mensaje…") },
                                maxLines = 4,
                                shape = RoundedCornerShape(20.dp),
                                colors = OutlinedTextFieldDefaults.colors(
                                    focusedBorderColor = appColors.primary,
                                    unfocusedBorderColor = appColors.outline,
                                    focusedContainerColor = appColors.background,
                                    unfocusedContainerColor = appColors.background,
                                    cursorColor = appColors.primary
                                )
                            )
                            FilledIconButton(
                                enabled = input.isNotBlank() && !busy,
                                onClick = {
                                    val question = input.trim()
                                    input = ""
                                    messages.add(ChatMessage(question, true))
                                    busy = true
                                    onSend(question, useProjectContext) { answer ->
                                        messages.add(ChatMessage(answer, false))
                                        busy = false
                                    }
                                },
                                modifier = Modifier.size(48.dp),
                                shape = RoundedCornerShape(16.dp)
                            ) {
                                Icon(Icons.Default.Send, contentDescription = "Enviar")
                            }
                        }
                    }
                }
            }
        ) { padding ->
            Column(
                modifier = Modifier.fillMaxSize().padding(padding).padding(horizontal = 14.dp, vertical = 12.dp),
                verticalArrangement = Arrangement.spacedBy(12.dp)
            ) {
                if (messages.isEmpty()) {
                    Card(
                        modifier = Modifier.fillMaxWidth(),
                        shape = RoundedCornerShape(24.dp),
                        colors = CardDefaults.cardColors(containerColor = appColors.surface),
                        border = androidx.compose.foundation.BorderStroke(1.dp, appColors.outline.copy(alpha = 0.45f))
                    ) {
                        Column(modifier = Modifier.padding(20.dp), verticalArrangement = Arrangement.spacedBy(10.dp)) {
                            Surface(shape = RoundedCornerShape(14.dp), color = appColors.primary.copy(alpha = 0.15f)) {
                                Icon(Icons.Default.Memory, contentDescription = null, tint = appColors.primary, modifier = Modifier.padding(11.dp).size(25.dp))
                            }
                            Text("Tu espacio de desarrollo", style = MaterialTheme.typography.headlineSmall, fontWeight = FontWeight.Bold, color = appColors.onSurface)
                            Text(
                                "Habla con Nova directamente en tu dispositivo. Adjunta archivos para dar contexto a tus preguntas.",
                                style = MaterialTheme.typography.bodyMedium,
                                color = appColors.onSurfaceVariant
                            )
                            Text("La inferencia se ejecuta localmente con ONNX.", style = MaterialTheme.typography.labelMedium, color = appColors.secondary)
                        }
                    }
                }
                LazyColumn(
                    modifier = Modifier.weight(1f).fillMaxWidth(),
                    verticalArrangement = Arrangement.spacedBy(10.dp)
                ) {
                    items(messages) { message ->
                        Row(
                            modifier = Modifier.fillMaxWidth(),
                            horizontalArrangement = if (message.fromUser) Arrangement.End else Arrangement.Start
                        ) {
                            Surface(
                                color = if (message.fromUser) appColors.primaryContainer else appColors.surfaceVariant,
                                shape = RoundedCornerShape(
                                    topStart = 18.dp, topEnd = 18.dp,
                                    bottomStart = if (message.fromUser) 18.dp else 5.dp,
                                    bottomEnd = if (message.fromUser) 5.dp else 18.dp
                                ),
                                modifier = Modifier.widthIn(max = 340.dp)
                            ) {
                                Text(
                                    message.text,
                                    modifier = Modifier.padding(horizontal = 14.dp, vertical = 11.dp),
                                    color = if (message.fromUser) appColors.onPrimaryContainer else appColors.onSurface
                                )
                            }
                        }
                    }
                    if (busy) {
                        item {
                            Text("Nova está generando…", color = appColors.secondary, style = MaterialTheme.typography.labelMedium, modifier = Modifier.padding(start = 4.dp))
                        }
                    }
                }
            }
        }

        if (showStudio) {
            AlertDialog(
                onDismissRequest = { showStudio = false },
                containerColor = appColors.surface,
                title = { Text("AI Studio", color = appColors.onSurface) },
                text = {
                    Column(verticalArrangement = Arrangement.spacedBy(8.dp)) {
                        Text("Modelo actual: " + (modelName ?: "Ninguno"))
                        Text("Descarga la última versión de Nova o importa un modelo ONNX propio.")
                        Text("Los modelos se ejecutan localmente en este dispositivo.")
                    }
                },
                confirmButton = {
                    Column(horizontalAlignment = Alignment.End) {
                        Button(onClick = {
                            showStudio = false
                            onDownloadLatest()
                        }) { Text("Descargar último modelo") }
                        TextButton(onClick = {
                            showStudio = false
                            onChooseModel()
                        }) { Text("Importar modelo ONNX") }
                    }
                },
                dismissButton = {
                    TextButton(onClick = { showStudio = false }) { Text("Cerrar") }
                }
            )
        }
    }
}
