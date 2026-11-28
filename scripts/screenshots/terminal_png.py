"""Draw the terminal SVG in headless Chrome at twice the pixel density and save it as PNG.

    python scripts/screenshots/terminal_png.py terminal.svg assets/terminal.png

Some SVG viewers drop the leading non-breaking space of a text run in Textual's SVG, so words run
together. A browser engine draws it right, and a PNG looks the same in every viewer.
"""
import re
import subprocess
import sys
import tempfile
from pathlib import Path

CHROME = "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"


def main(svg: str, out: str) -> None:
    source = Path(svg).resolve()
    width, height = (round(float(n)) for n in re.search(r'viewBox="0 0 ([\d.]+) ([\d.]+)"', source.read_text()).groups())
    with tempfile.TemporaryDirectory() as folder:
        page = Path(folder, "page.html")
        page.write_text(f'<html><body style="margin:0;background:transparent">'
                        f'<img src="{source.as_uri()}" width="{width}" height="{height}" style="display:block">'
                        f'</body></html>')
        subprocess.run([CHROME, "--headless=new", "--hide-scrollbars", "--force-device-scale-factor=2",
                        "--default-background-color=00000000", "--allow-file-access-from-files",
                        f"--user-data-dir={folder}/profile", f"--window-size={width},{height}",
                        f"--screenshot={Path(out).resolve()}", page.as_uri()],
                       check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
