package com.blackkhatttt.codeai

import ai.onnxruntime.OnnxTensor
import ai.onnxruntime.OrtEnvironment
import ai.onnxruntime.OrtSession
import java.io.Closeable
import java.nio.LongBuffer
import kotlin.math.abs

/**
 * Byte-level inference runner for UniCodeAI's experimental Nova ONNX models.
 *
 * Uses deterministic decoding with repetition control. Sampling arbitrary UTF-8
 * bytes from a tiny model tends to produce noisy text and broken byte sequences.
 */
class LocalModelRunner(modelPath: String) : Closeable {
    private val environment = OrtEnvironment.getEnvironment()
    private val session: OrtSession = environment.createSession(modelPath, OrtSession.SessionOptions())

    companion object {
        // Current Nova checkpoints use a 128-token positional context.
        // Keep this conservative until the ONNX manifest exposes the model config.
        private const val MAX_CONTEXT_TOKENS = 128
        private const val MIN_NEW_TOKENS = 8
        private const val REPETITION_WINDOW = 48
        private const val REPETITION_PENALTY = 1.12f
        private const val MAX_NEW_TOKENS = 96
    }

    fun generate(prompt: String, maxNewTokens: Int = MAX_NEW_TOKENS): String {
        require(maxNewTokens in 1..256) { "maxNewTokens debe estar entre 1 y 256." }

        val tokens = mutableListOf(1L)
        prompt.toByteArray(Charsets.UTF_8).forEach {
            tokens.add((it.toInt() and 0xff).toLong() + 3L)
        }
        val generated = mutableListOf<Long>()

        repeat(maxNewTokens) {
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

            val nextToken = chooseNextToken(logits, tokens, generated.size)
            if (nextToken == 2L) break
            generated.add(nextToken)
            tokens.add(nextToken)
        }
        return decode(generated)
    }

    /**
     * Greedy decoding is more stable than random top-k sampling for the current
     * small byte-level checkpoints. Penalize recently repeated tokens to reduce
     * character loops without changing the model weights.
     */
    private fun chooseNextToken(
        sourceLogits: FloatArray,
        history: List<Long>,
        generatedCount: Int
    ): Long {
        val logits = sourceLogits.copyOf()
        if (logits.size <= 3) return 2L

        // PAD and BOS are never valid generated text tokens.
        logits[0] = Float.NEGATIVE_INFINITY
        logits[1] = Float.NEGATIVE_INFINITY

        if (generatedCount < MIN_NEW_TOKENS) {
            logits[2] = Float.NEGATIVE_INFINITY
        }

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

    private fun decode(tokens: List<Long>): String {
        val bytes = tokens
            .filter { it in 3L..258L }
            .map { (it - 3L).toByte() }
            .toByteArray()
        return bytes.toString(Charsets.UTF_8)
            .replace("\u0000", "")
            .trim()
    }

    override fun close() {
        session.close()
    }
}
