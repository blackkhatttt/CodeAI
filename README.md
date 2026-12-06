# UniCodeAI

Android-first coding assistant. Version 0.1.0 begins with native Android file exchange between independent apps.

## Features
- Receive files through Android Share (single and multiple files).
- Receive shared text and code snippets.
- Import files with Android's document picker.
- Store imported files in a private inbox.
- Copy text files to the clipboard.
- Share files back to other apps through Android Sharesheet and FileProvider.
- Build a debug APK with GitHub Actions.

## Workflow
1. Open ChatGPT, Claude, Gemini, an editor, or a file manager.
2. Choose Share and select UniCodeAI, or import the file from inside UniCodeAI.
3. UniCodeAI stores a private copy in its inbox.
4. Use Copy or Share to send it to another app.

The sending app must expose a compatible Android share intent. Some apps share text rather than an actual file; UniCodeAI accepts both.

## Build
GitHub Actions builds the debug APK on pushes, pull requests, and manual dispatch.

## Roadmap
- Multi-file project workspace and context.
- Code preview and syntax highlighting.
- Safe project patching with change review.
- Optional official API connections for AI providers.
- PC and Web clients using a shared core.
