package com.blackkhatttt.codeai

object CodeAnalyzer {
    fun analyze(fileName: String, source: String): List<String> {
        val ext = fileName.substringAfterLast('.', "").lowercase()
        val findings = mutableListOf<String>()
        if (source.isBlank()) return listOf("El archivo está vacío.")
        if (source.contains("TODO")) findings += "Hay comentarios TODO pendientes."
        if (source.contains("FIXME")) findings += "Hay comentarios FIXME que conviene revisar."
        when (ext) {
            "gd" -> {
                if (!source.contains("extends ") && !source.contains("class_name ")) findings += "No se encontró 'extends' ni 'class_name'. Comprueba si el script necesita una declaración."
                if (Regex("(?m)^\\s*var\\s+\\w+\\s*:=\\s*").containsMatchIn(source)) findings += "Se encontró inferencia con ':='. Comprueba que Godot pueda deducir el tipo."
            }
            "cpp", "cc", "cxx", "h", "hpp", "c" -> {
                if (!source.contains("main(") && ext == "cpp") findings += "No se encontró main(). Puede ser correcto si es parte de una biblioteca."
                if (source.contains("using namespace std;")) findings += "Considera evitar 'using namespace std;' en archivos de cabecera."
                if (source.contains("= =")) findings += "Se encontró '= =' separado; quizá querías escribir '=='."
            }
            "py" -> if (Regex("(?m)^\\s*print\\s*\\(\\s*\\)").containsMatchIn(source)) findings += "Hay una llamada print() sin contenido."
            else -> findings += "Extensión no especializada: se realizaron comprobaciones generales."
        }
        val opens = source.count { it == '{' }
        val closes = source.count { it == '}' }
        if (opens != closes) findings += "Las llaves no parecen estar equilibradas: { = $opens, } = $closes."
        val po = source.count { it == '(' }
        val pc = source.count { it == ')' }
        if (po != pc) findings += "Los paréntesis no parecen estar equilibrados: ( = $po, ) = $pc."
        if (findings.isEmpty()) findings += "No se detectaron problemas en las comprobaciones básicas."
        findings += "Nota: análisis estático básico; no sustituye al compilador ni al editor de Godot."
        return findings
    }
}
