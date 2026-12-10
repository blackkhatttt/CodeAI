package com.blackkhatttt.codeai

import ai.onnxruntime.OnnxTensor
import ai.onnxruntime.OrtEnvironment
import ai.onnxruntime.OrtSession
import org.json.JSONObject
import java.io.Closeable
import java.io.File
import java.nio.LongBuffer

/**
 * ONNX inference runner. New Nova 0.4+ models use the paired byte-BPE file;
 * older 259-token models keep their original UTF-8 byte tokenizer.
 */
class LocalModelRunner(modelPath: String) : Closeable {
    private val environment = OrtEnvironment.getEnvironment()
    private val session: OrtSession = environment.createSession(modelPath, OrtSession.SessionOptions())
    private val tokenizer: ByteBpeTokenizer? = loadTokenizer(\n        session.metadata.customMetadata["unicodeai.tokenizer.json"],\n        File("$modelPath.tokenizer.json")\n    )

    companion object {
        private const val MAX_CONTEXT_TOKENS = 256
        private const val REPETITION_WINDOW = 48
        private const val REPETITION_PENALTY = 1.08f
        private const val MAX_NEW_TOKENS = 128

        private fun loadTokenizer(embeddedJson: String?, sidecarFile: File): ByteBpeTokenizer? {
            // Prefer the tokenizer embedded in ONNX. Keep sidecar support for older Nova releases.
            val tokenizerJson = embeddedJson?.takeIf { it.isNotBlank() }
                ?: sidecarFile.takeIf { it.isFile }?.readText(Charsets.UTF_8)
                ?: return null
            val json = JSONObject(tokenizerJson)
            require(json.optString("type") == "byte_bpe") { "Formato de tokenizer no compatible." }
            val mergesJson = json.getJSONArray("merges")
            val merges = ArrayList<Pair<Int, Int>>(mergesJson.length())
            for (i in 0 until mergesJson.length()) {
                val pair = mergesJson.getJSONArray(i)
                require(pair.length() == 2) { "Merge BPE inválido en índice $i." }
                merges.add(pair.getInt(0) to pair.getInt(1))
            }
            val tokenizer = ByteBpeTokenizer(merges)
            require(tokenizer.vocabSize == json.getInt("vocab_size")) {
                "El vocabulario BPE no coincide con el manifiesto."
            }
            return tokenizer
        }
    }

    fun generate(prompt: String, maxNewTokens: Int = MAX_NEW_TOKENS): String {
        require(maxNewTokens in 1..256) { "maxNewTokens debe estar entre 1 y 256." }
        val encodedPrompt = tokenizer?.encode(prompt) ?: prompt.toByteArray(Charsets.UTF_8)
            .map { (it.toInt() and 0xff).toLong() + 3L }
        val tokens = mutableListOf(1L).apply { addAll(encodedPrompt) }
        val generated = mutableListOf<Long>()
        val expectedVocab = tokenizer?.vocabSize ?: 259

        for (generationStep in 0 until maxNewTokens) {
            val context = tokens.takeLast(MAX_CONTEXT_TOKENS).toLongArray()
            val tensor = OnnxTensor.createTensor(
                environment,
                LongBuffer.wrap(context),
                longArrayOf(1L, context.size.toLong())
            )
            val logits = try {
                session.run(mapOf(session.inputNames.first() to tensor)).use { result ->
                    @Suppress("UNCHECKED_CAST")
                    val output = result[0].value as Array<Array<FloatArray>>
                    output[0][output[0].lastIndex].copyOf()
                }
            } finally {
                tensor.close()
            }
            require(logits.size == expectedVocab) {
                "Tokenizer/model incompatibles: vocabulario=$expectedVocab, salida ONNX=${logits.size}."
            }
            val nextToken = chooseNextToken(logits, generated)
            if (nextToken == 2L) break
            generated.add(nextToken)
            tokens.add(nextToken)
        }
        return tokenizer?.decode(generated) ?: decodeBytes(generated)
    }

    private fun chooseNextToken(sourceLogits: FloatArray, history: List<Long>): Long {
        val logits = sourceLogits.copyOf()
        if (logits.size <= 3) return 2L
        logits[0] = Float.NEGATIVE_INFINITY
        logits[1] = Float.NEGATIVE_INFINITY

        val recent = history.takeLast(REPETITION_WINDOW).toSet()
        for (token in recent) {
            val index = token.toInt()
            if (index in 3 until logits.size && logits[index].isFinite()) {
                logits[index] = if (logits[index] > 0f) {
                    logits[index] / REPETITION_PENALTY
                } else {
                    logits[index] * REPETITION_PENALTY
                }
            }
        }
        var bestIndex = 3
        var bestValue = Float.NEGATIVE_INFINITY
        for (index in 3 until logits.size) {
            val value = logits[index]
            if (value.isFinite() && value > bestValue) {
                bestValue = value
                bestIndex = index
            }
        }
        return bestIndex.toLong()
    }

    private fun decodeBytes(tokens: List<Long>): String {
        val bytes = tokens.filter { it in 3L..258L }
            .map { (it - 3L).toByte() }.toByteArray()
        return bytes.toString(Charsets.UTF_8).replace("\u0000", "").trim()
    }

    override fun close() {
        session.close()
    }

    private class ByteBpeTokenizer(merges: List<Pair<Int, Int>>) {
        private val rules = merges
        private val tokenBytes = ArrayList<ByteArray>()
        val vocabSize: Int

        init {
            tokenBytes.add(byteArrayOf())
            tokenBytes.add(byteArrayOf())
            tokenBytes.add(byteArrayOf())
            for (value in 0..255) tokenBytes.add(byteArrayOf(value.toByte()))
            for ((left, right) in rules) {
                require(left in tokenBytes.indices && right in tokenBytes.indices) {
                    "Merge BPE referencia un token inexistente."
                }
                tokenBytes.add(tokenBytes[left] + tokenBytes[right])
            }
            vocabSize = tokenBytes.size
        }

        fun encode(text: String): List<Long> {
            var tokens = text.toByteArray(Charsets.UTF_8).map { (it.toInt() and 0xff) + 3 }
            for (index in rules.indices) {
                val (left, right) = rules[index]
                val mergedId = 259 + index
                val output = ArrayList<Int>(tokens.size)
                var cursor = 0
                while (cursor < tokens.size) {
                    if (cursor + 1 < tokens.size &&
                        tokens[cursor] == left && tokens[cursor + 1] == right) {
                        output.add(mergedId)
                        cursor += 2
                    } else {
                        output.add(tokens[cursor])
                        cursor++
                    }
                }
                tokens = output
            }
            return tokens.map { it.toLong() }
        }

        fun decode(tokens: List<Long>): String {
            val output = java.io.ByteArrayOutputStream()
            for (token in tokens) {
                val index = token.toInt()
                if (index in 3 until tokenBytes.size) output.write(tokenBytes[index])
            }
            return output.toByteArray().toString(Charsets.UTF_8).replace("\u0000", "").trim()
        }
    }
}
