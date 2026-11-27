# PyInstaller spec for the Jarvis desktop app.
#
#   pip install -e ".[anthropic,connectors,desktop,pdf,search]" pyinstaller pillow
#   (cd web && npm ci && npm run build)
#   pyinstaller packaging/jarvis.spec --noconfirm
#
# The result is dist/Jarvis.app on macOS and dist/Jarvis/ on Windows and Linux.
# Nothing here signs the app. Set JARVIS_BUNDLE_ID and sign in your own release
# process; no identity belongs in this repository.

import os
from pathlib import Path

from PyInstaller.utils.hooks import collect_submodules

root = Path(SPECPATH).parent
version = {}
exec((root / "jarvis" / "__init__.py").read_text(encoding="utf-8"), version)

a = Analysis(
    [str(root / "packaging" / "desktop_main.py")],
    pathex=[str(root)],
    datas=[(str(root / "web" / "dist"), "jarvis/web_dist"), (str(root / "config" / "personas"), "jarvis/personas")],
    hiddenimports=collect_submodules("jarvis") + collect_submodules("uvicorn"),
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
    info_plist={"NSHighResolutionCapable": True, "NSMicrophoneUsageDescription": "Jarvis uses the microphone for voice input.",
                "LSMinimumSystemVersion": "11.0", "CFBundleShortVersionString": version["__version__"]},
)
