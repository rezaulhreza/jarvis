"""Read sign-in cookies from the user's own browsers, for the desktop app's Browser pane.

Only the desktop window uses this module, and only after the user picks a browser and the sites. The cookies go
straight into the Browser pane's own cookie store (see ``browser_view.py``). Nothing here logs them, writes them to
a file or returns them to the web page, the server or the model.

Chromium browsers (Chrome, Brave, Edge, Arc and others) encrypt cookie values. On macOS the key is in the Keychain,
under "<Browser> Safe Storage", so macOS asks the user to allow access. Firefox keeps the values as plain text.
Safari's file is readable only when the app has Full Disk Access.
"""

from __future__ import annotations

import configparser
import hashlib
import json
import shutil
import sqlite3
import struct
import subprocess
import sys
import tempfile
import time
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from pathlib import Path

# The Chromium browsers on macOS: name, folder under ~/Library/Application Support, Keychain service.
CHROMIUM_MAC = (
    ("Chrome", "Google/Chrome", "Chrome Safe Storage"),
    ("Chrome Beta", "Google/Chrome Beta", "Chrome Safe Storage"),
    ("Brave", "BraveSoftware/Brave-Browser", "Brave Safe Storage"),
    ("Edge", "Microsoft Edge", "Microsoft Edge Safe Storage"),
    ("Arc", "Arc/User Data", "Arc Safe Storage"),
    ("Vivaldi", "Vivaldi", "Vivaldi Safe Storage"),
    ("Opera", "com.operasoftware.Opera", "Opera Safe Storage"),
    ("Chromium", "Chromium", "Chromium Safe Storage"),
)
_CHROMIUM_EPOCH = 11644473600  # seconds from 1601-01-01 to 1970-01-01
_MAC_EPOCH = 978307200  # seconds from 1970-01-01 to 2001-01-01
_SAME_SITE = {0: "none", 1: "lax", 2: "strict"}
_SECOND_LEVEL = {"co", "com", "org", "net", "ac", "gov", "edu", "ltd", "plc", "me", "ne", "or"}


class CookieError(Exception):
    """A problem the user can act on, in plain words."""


@dataclass(frozen=True)
class Source:
    """One browser profile that has a cookie file."""

    id: str
    name: str
    kind: str  # chromium, firefox or safari
    path: Path
    keychain: str = ""  # the Keychain service that holds a Chromium key

    def public(self) -> dict[str, str]:
        return {"id": self.id, "name": self.name, "kind": self.kind}


@dataclass(frozen=True)
class Cookie:
    domain: str  # with a leading dot when the cookie is for the subdomains too
    name: str
    value: str
    path: str
    expires: float | None  # Unix time, None for a session cookie
    secure: bool
    http_only: bool
    same_site: str | None  # none, lax, strict or None


# --- finding browsers --------------------------------------------------------------


def find_sources(home: Path | None = None) -> list[Source]:
    """The browser profiles on this Mac that have cookies. Other systems have none yet."""
    if home is None:
        if sys.platform != "darwin":
            return []
        home = Path.home()
    support = home / "Library" / "Application Support"
    sources: list[Source] = []
    for name, folder, service in CHROMIUM_MAC:
        sources += _chromium_profiles(support / folder, name, service)
    sources += _firefox_profiles(support / "Firefox")
    safari = home / "Library" / "Containers" / "com.apple.Safari" / "Data" / "Library" / "Cookies" / "Cookies.binarycookies"
    legacy = home / "Library" / "Cookies" / "Cookies.binarycookies"
    for path in (safari, legacy):
        if _exists(path):
            sources.append(Source("safari", "Safari", "safari", path))
            break
    return sources


def _exists(path: Path) -> bool:
    try:
        return path.is_file()
    except OSError:  # a folder macOS protects
        return False


def _chromium_profiles(root: Path, browser: str, service: str) -> list[Source]:
    names: dict[str, str] = {}
    try:
        state = json.loads((root / "Local State").read_text(encoding="utf-8"))
        for folder, info in (state.get("profile", {}).get("info_cache", {}) or {}).items():
            names[folder] = str(info.get("name") or folder)
    except (OSError, ValueError, AttributeError):
        pass
    try:
        folders = sorted(path for path in root.iterdir() if path.is_dir())
    except OSError:
        return []
    found = []
    for folder in [root, *folders]:
        cookies = next((path for path in (folder / "Network" / "Cookies", folder / "Cookies") if _exists(path)), None)
        if cookies is not None:
            label = "Default" if folder == root else names.get(folder.name, folder.name)
            found.append(Source(f"{browser}:{folder.name}", f"{browser} · {label}", "chromium", cookies, service))
    if len(found) == 1:
        found[0] = Source(found[0].id, browser, "chromium", found[0].path, service)
    return found


def _firefox_profiles(root: Path) -> list[Source]:
    ini = configparser.ConfigParser()
    try:
        ini.read_string((root / "profiles.ini").read_text(encoding="utf-8"))
    except (OSError, configparser.Error):
        return []
    found = []
    for section in ini.sections():
        if not section.startswith("Profile") or "Path" not in ini[section]:
            continue
        entry = ini[section]
        folder = root / entry["Path"] if entry.get("IsRelative", "1") == "1" else Path(entry["Path"])
        if _exists(folder / "cookies.sqlite"):
            name = entry.get("Name") or folder.name
            found.append(Source(f"Firefox:{folder.name}", f"Firefox · {name}", "firefox", folder / "cookies.sqlite"))
    if len(found) == 1:
        found[0] = Source(found[0].id, "Firefox", "firefox", found[0].path)
    return found


# --- sites ---------------------------------------------------------------------------


def site_of(host: str) -> str:
    """The site a cookie host belongs to: ``.mail.example.co.uk`` -> ``example.co.uk``. A rough rule, no suffix list."""
    labels = host.strip(".").lower().split(".")
    if len(labels) <= 2 or all(label.isdigit() for label in labels):
        return ".".join(labels)
    keep = 3 if len(labels[-1]) == 2 and labels[-2] in _SECOND_LEVEL else 2
    return ".".join(labels[-keep:])


def _in_sites(host: str, sites: set[str]) -> bool:
    return site_of(host) in sites


def list_sites(source: Source) -> list[dict[str, object]]:
    """The sites that have cookies in a browser, with how many each has. Reads no cookie values."""
    counts: dict[str, int] = {}
    for host in _hosts(source):
        if host:
            site = site_of(host)
            counts[site] = counts.get(site, 0) + 1
    return [{"site": site, "count": counts[site]} for site in sorted(counts)]


def _hosts(source: Source) -> list[str]:
    if source.kind == "safari":
        return [cookie.domain for cookie in _read_safari(source.path)]
    column, table = ("host_key", "cookies") if source.kind == "chromium" else ("host", "moz_cookies")
    with _open_copy(source.path) as db:
        return [str(row[0]) for row in db.execute(f"SELECT {column} FROM {table}")]  # noqa: S608 - fixed names


# --- reading cookies -----------------------------------------------------------------


def read_cookies(source: Source, sites: Iterable[str], key: Callable[[Source], bytes] | None = None,
                 now: float | None = None) -> tuple[list[Cookie], int]:
    """The cookies of the chosen sites that have not expired, and how many could not be read.

    ``key`` gives the Chromium key. By default it asks the macOS Keychain, which shows its own prompt.
    """
    chosen = {site.strip().lower() for site in sites if site.strip()}
    if not chosen:
        return [], 0
    now = time.time() if now is None else now
    if source.kind == "chromium":
        cookies, skipped = _read_chromium(source, chosen, key or keychain_key)
    elif source.kind == "firefox":
        cookies, skipped = _read_firefox(source.path, chosen), 0
    else:
        cookies, skipped = [cookie for cookie in _read_safari(source.path) if _in_sites(cookie.domain, chosen)], 0
    return [cookie for cookie in cookies if cookie.expires is None or cookie.expires > now], skipped


class _open_copy:
    """Open a copy of a browser's cookie file, because the browser locks the file while it runs.

    The copy is in a private temporary folder that is deleted as soon as the reading ends.
    """

    def __init__(self, path: Path):
        self.path = path

    def __enter__(self) -> sqlite3.Connection:
        self.folder = tempfile.TemporaryDirectory(prefix="jarvis-cookies-")
        target = Path(self.folder.name) / "cookies.db"
        try:
            shutil.copyfile(self.path, target)
            for suffix in ("-wal", "-shm"):
                extra = self.path.with_name(self.path.name + suffix)
                if _exists(extra):
                    shutil.copyfile(extra, target.with_name(target.name + suffix))
        except OSError as exc:
            self.folder.cleanup()
            raise CookieError(f"Jarvis cannot read {self.path.name}: {exc.strerror or exc}. "
                              "On macOS, the app may need Full Disk Access.") from exc
        self.db = sqlite3.connect(target)
        return self.db

    def __exit__(self, *exc: object) -> None:
        self.db.close()
        self.folder.cleanup()


def _read_chromium(source: Source, sites: set[str], key: Callable[[Source], bytes]) -> tuple[list[Cookie], int]:
    with _open_copy(source.path) as db:
        try:
            version = int(db.execute("SELECT value FROM meta WHERE key = 'version'").fetchone()[0])
        except (sqlite3.Error, TypeError, ValueError):
            version = 0
        rows = [row for row in db.execute(
            "SELECT host_key, name, value, encrypted_value, path, expires_utc, is_secure, is_httponly, samesite "
            "FROM cookies") if _in_sites(str(row[0]), sites)]
    aes = None
    cookies, skipped = [], 0
    for host, name, plain, encrypted, path, expires, secure, http_only, same_site in rows:
        value = plain or ""
        if not value and encrypted:
            if aes is None:
                aes = chromium_cipher(key(source))
            value = _decrypt(aes, bytes(encrypted), str(host), version)
            if value is None:
                skipped += 1
                continue
        cookies.append(Cookie(str(host), str(name), value, str(path or "/"),
                              expires / 1_000_000 - _CHROMIUM_EPOCH if expires else None,
                              bool(secure), bool(http_only), _SAME_SITE.get(same_site)))
    return cookies, skipped


def chromium_cipher(password: bytes) -> bytes:
    """The AES key Chromium on macOS makes from the Keychain password."""
    return hashlib.pbkdf2_hmac("sha1", password, b"saltysalt", 1003, 16)


def _decrypt(key: bytes, data: bytes, host: str, version: int) -> str | None:
    """One Chromium cookie value, or None when it is in a format Jarvis cannot read."""
    from cryptography.hazmat.primitives.ciphers import Cipher, algorithms, modes

    if data[:3] != b"v10":
        return None
    decryptor = Cipher(algorithms.AES(key), modes.CBC(b" " * 16)).decryptor()
    padded = decryptor.update(data[3:]) + decryptor.finalize()
    if not padded or not 1 <= padded[-1] <= 16:
        return None
    plain = padded[: -padded[-1]]
    if version >= 24:  # newer Chromium puts the SHA-256 of the host in front of the value
        if plain[:32] != hashlib.sha256(host.encode()).digest():
            return None
        plain = plain[32:]
    try:
        return plain.decode("utf-8")
    except UnicodeDecodeError:
        return None


def keychain_key(source: Source) -> bytes:
    """Ask the macOS Keychain for a Chromium browser's key. macOS shows a prompt, and the user decides."""
    try:
        result = subprocess.run(["security", "find-generic-password", "-w", "-s", source.keychain],
                                capture_output=True, timeout=180)
    except (OSError, subprocess.SubprocessError) as exc:
        raise CookieError(f"Jarvis could not ask the Keychain for the {source.keychain} key.") from exc
    if result.returncode != 0:
        raise CookieError(f"The Keychain did not give the {source.keychain} key. "
                          "Choose Allow or Always Allow when macOS asks.")
    return result.stdout.strip()


def _read_firefox(path: Path, sites: set[str]) -> list[Cookie]:
    with _open_copy(path) as db:
        rows = db.execute("SELECT host, name, value, path, expiry, isSecure, isHttpOnly, sameSite FROM moz_cookies").fetchall()
    cookies = []
    for host, name, value, cookie_path, expiry, secure, http_only, same_site in rows:
        if not _in_sites(str(host), sites):
            continue
        expires = float(expiry) if expiry else None
        if expires and expires > 1e11:  # newer Firefox counts milliseconds
            expires /= 1000
        cookies.append(Cookie(str(host), str(name), str(value or ""), str(cookie_path or "/"), expires,
                              bool(secure), bool(http_only), _SAME_SITE.get(same_site)))
    return cookies


def _read_safari(path: Path) -> list[Cookie]:
    """Parse Safari's Cookies.binarycookies file."""
    try:
        data = path.read_bytes()
    except OSError as exc:
        raise CookieError("Jarvis cannot read Safari's cookies. Give the app Full Disk Access in System Settings, "
                          "Privacy & Security.") from exc
    if data[:4] != b"cook":
        raise CookieError("Safari's cookie file is in a format Jarvis does not know.")
    pages = struct.unpack(">I", data[4:8])[0]
    sizes = struct.unpack(f">{pages}I", data[8:8 + 4 * pages])
    cookies, offset = [], 8 + 4 * pages
    for size in sizes:
        page = data[offset:offset + size]
        offset += size
        count = struct.unpack("<I", page[4:8])[0]
        for start in struct.unpack(f"<{count}I", page[8:8 + 4 * count]):
            length = struct.unpack("<I", page[start:start + 4])[0]
            record = page[start:start + length]
            flags = struct.unpack("<I", record[8:12])[0]
            domain, name, cookie_path, value = (_c_string(record, struct.unpack("<I", record[at:at + 4])[0])
                                                for at in (16, 20, 24, 28))
            expires = struct.unpack("<d", record[40:48])[0] + _MAC_EPOCH
            cookies.append(Cookie(domain, name, value, cookie_path or "/", expires, bool(flags & 1), bool(flags & 4), None))
    return cookies


def _c_string(record: bytes, start: int) -> str:
    end = record.find(b"\0", start)
    return record[start:end if end >= 0 else len(record)].decode("utf-8", "replace")
