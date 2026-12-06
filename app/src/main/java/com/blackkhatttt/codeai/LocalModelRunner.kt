package com.blackkhatttt.codeai

import ai.onnxruntime.OnnxTensor
import ai.onnxruntime.OrtEnvironment
import ai.onnxruntime.OrtSession
import java.io.Closeable
import java.nio.LongBuffer
import kotlin.random.Random

class LocalModelRunner(modelPath: String) : Closeable {
    private val environment = OrtEnvironment.getEnvironment()
    private val session: OrtSession = environment.createSession(modelPath, OrtSession.SessionOptions())

    companion object {
        // Nova 0.1.0 was trained with max_seq_len = 128.
        // Keep the BOS token inside this limit to avoid invalid ONNX tensor shapes.
        private const val MAX_CONTEXT_TOKENS = 128
    }

    fun generate(prompt: String, maxNewTokens: Int = 120): String {
        val tokens = mutableListOf(1L)
        prompt.toByteArray(Charsets.UTF_8).forEach {
            tokens.add((it.toInt() and 0xff).toLong() + 3L)
        }
        val generated = mutableListOf<Long>()

        repeat(maxNewTokens) {
            // The model's positional embeddings support at most 128 tokens.
            // The previous 256-token window could pass 129+ tokens to this model.
            val context = tokens.takeLast(MAX_CONTEXT_TOKENS).toLongArray()
            val tensor = OnnxTensor.createTensor(
                environment,
                LongBuffer.wrap(context),
                longArrayOf(1L, context.size.toLong())
            )

            val nextToken = try {
                session.run(mapOf(session.inputNames.first() to tensor)).use { result ->
                    @Suppress("UNCHECKED_CAST")
                    val output = result[0].value as Array<Array<FloatArray>>
                    sampleTopK(output[0][output[0].lastIndex], 24)
                }
            } finally {
                tensor.close()
            }

            if (nextToken == 2L) return decode(generated)
            generated.add(nextToken)
            tokens.add(nextToken)
        }
        return decode(generated)
    }

    private fun sampleTopK(logits: FloatArray, topK: Int): Long {
        val candidates = logits.indices
            .filter { it >= 3 }
            .sortedByDescending { logits[it] }
            .take(topK.coerceAtLeast(1))
        val maxLogit = candidates.maxOf { logits[it] }
        val weights = candidates.map {
            kotlin.math.exp((logits[it] - maxLogit).toDouble() / 0.85)
        }
        var pick = Random.nextDouble() * weights.sum()
        for (index in candidates.indices) {
            pick -= weights[index]
            if (pick <= 0.0) return candidates[index].toLong()
        }
        return candidates.first().toLong()
    }

    private fun decode(tokens: List<Long>): String {
        val bytes = tokens
            .filter { it in 3L..258L }
            .map { (it - 3L).toByte() }
            .toByteArray()
        return bytes.toString(Charsets.UTF_8).trim()
    }

    override fun close() {
        session.close()
    }
}
