# PyInstaller spec for the Jarvis desktop app.
#
#   pip install -e ".[all]" pyinstaller pillow
#   (cd web && npm ci && npm run build)
#   pyinstaller packaging/jarvis.spec --noconfirm
#
# The result is dist/Jarvis.app on macOS and dist/Jarvis/ on Windows and Linux.
# Nothing here signs the app. Set JARVIS_BUNDLE_ID and sign in your own release
# process; no identity belongs in this repository.

import os
from pathlib import Path

from PyInstaller.utils.hooks import collect_dynamic_libs, collect_submodules

root = Path(SPECPATH).parent
version = {}
exec((root / "jarvis" / "__init__.py").read_text(encoding="utf-8"), version)

# The built-in voice: sherpa-onnx keeps its native libraries inside its package, where PyInstaller does not look.
voice_libraries = collect_dynamic_libs("sherpa_onnx")

a = Analysis(
    [str(root / "packaging" / "desktop_main.py")],
    pathex=[str(root)],
    binaries=voice_libraries,
    datas=[(str(root / "web" / "dist"), "jarvis/web_dist"), (str(root / "config" / "personas"), "jarvis/personas"),
           (str(root / "jarvis" / "llm" / "providers.json"), "jarvis/llm")],
    # miniaudio loads _cffi_backend from compiled code, so PyInstaller does not see that import.
    hiddenimports=collect_submodules("jarvis") + collect_submodules("uvicorn") + ["_cffi_backend"],
    # The Claude Agent SDK carries a 300 MB copy of Claude Code. The app uses the one the user installed.
    excludes=["claude_agent_sdk._bundled", "textual", "tkinter"],
)
pyz = PYZ(a.pure)
exe = EXE(pyz, a.scripts, [], exclude_binaries=True, name="Jarvis", console=False,
          icon=str(root / "packaging" / "icon.png"))
bundle = COLLECT(exe, a.binaries, a.datas, name="Jarvis")
app = BUNDLE(
    bundle,
    name="Jarvis.app",
    icon=str(root / "packaging" / "icon.png"),
    bundle_identifier=os.environ.get("JARVIS_BUNDLE_ID", "local.jarvis.desktop"),
    version=version["__version__"],
    # macOS ends the app when it asks for a protected resource without a usage description,
    # so every permission the app can request needs its key here.
    info_plist={
        "NSHighResolutionCapable": True,
        "LSMinimumSystemVersion": "11.0",
        "CFBundleShortVersionString": version["__version__"],
        "NSMicrophoneUsageDescription": "Jarvis uses the microphone for voice input.",
        "NSCameraUsageDescription": "Jarvis uses the camera when you take a photo to send in a chat.",
        "NSSpeechRecognitionUsageDescription": "Jarvis uses speech recognition for voice input.",
        "NSAppleEventsUsageDescription": "Jarvis controls other apps when you turn on computer use and ask it to.",
        "NSScreenCaptureUsageDescription": "Jarvis takes screenshots when you turn on computer use.",
    },
)
