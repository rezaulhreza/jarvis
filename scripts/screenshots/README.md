# README screenshots

These scripts make the three pictures in `assets/`. Run them on macOS from the repository root, with a fresh data folder so none of your own chats or memory appear.

```bash
export JARVIS_DATA_DIR=$(mktemp -d)
.venv/bin/python scripts/screenshots/scene.py /Users/Shared/atlas-notes
.venv/bin/jarvis config set claude lean true
.venv/bin/jarvis use claude/haiku
.venv/bin/python scripts/screenshots/generate.py /Users/Shared/atlas-notes
HOME=/Users/Shared .venv/bin/python scripts/screenshots/terminal.py <date chat id> /Users/Shared/atlas-notes terminal.svg 30
.venv/bin/python scripts/screenshots/terminal_png.py terminal.svg assets/terminal.png
.venv/bin/jarvis -C /Users/Shared web --port 7795 --no-open &
.venv/bin/python scripts/screenshots/web.py http://127.0.0.1:7795 "Read the meeting" assets/web.png \
  "(() => { const t = document.querySelector('table'); t.scrollIntoView({block:'start'}); let s = t.parentElement; while (s && s.scrollHeight <= s.clientHeight + 1) s = s.parentElement; s.scrollBy(0, -150); setTimeout(() => [...document.querySelectorAll('button')].filter(b => b.textContent.includes('Back to the end')).forEach(b => b.style.visibility = 'hidden'), 300); })()"
.venv/bin/python scripts/screenshots/desktop.py /Users/Shared assets/desktop.png
```

`generate.py` prints the id of each chat. The terminal picture is kept as PNG, drawn by Chrome, because some SVG viewers drop spaces in Textual's SVG. The web picture is scrolled below the Read rows, because those rows show full file paths, and the "Back to the end" button is hidden so it does not cover the answer. The web and desktop apps run from the folder above the project, because the folder Jarvis runs in counts as "This computer" in the chat list. The terminal is 30 rows high, so a search row with a full path stays out of view. Open every picture before you commit it.
