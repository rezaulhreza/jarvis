"""Cookie import for the desktop Browser pane, with fake browser profiles: no Keychain, no real profile."""

import hashlib
import json
import sqlite3
import struct

import pytest
from cryptography.hazmat.primitives import padding
from cryptography.hazmat.primitives.ciphers import Cipher, algorithms, modes

from jarvis import cookie_import as ci

NOW = 1_800_000_000.0
LATER = NOW + 86400
PASSWORD = b"fake-safe-storage-password"


def chromium_time(unix: float) -> int:
    return int((unix + 11644473600) * 1_000_000)


def encrypt(value: str, host: str, version: int) -> bytes:
    plain = (hashlib.sha256(host.encode()).digest() if version >= 24 else b"") + value.encode()
    padder = padding.PKCS7(128).padder()
    data = padder.update(plain) + padder.finalize()
    encryptor = Cipher(algorithms.AES(ci.chromium_cipher(PASSWORD)), modes.CBC(b" " * 16)).encryptor()
    return b"v10" + encryptor.update(data) + encryptor.finalize()


def make_chromium(path, rows, version=24):
    path.parent.mkdir(parents=True, exist_ok=True)
    db = sqlite3.connect(path)
    db.execute("CREATE TABLE meta (key TEXT, value TEXT)")
    db.execute("INSERT INTO meta VALUES ('version', ?)", (str(version),))
    db.execute("CREATE TABLE cookies (host_key TEXT, name TEXT, value TEXT, encrypted_value BLOB, path TEXT, "
               "expires_utc INTEGER, is_secure INTEGER, is_httponly INTEGER, samesite INTEGER)")
    for host, name, value, expires in rows:
        db.execute("INSERT INTO cookies VALUES (?, ?, '', ?, '/', ?, 1, 1, 1)",
                   (host, name, encrypt(value, host, version), chromium_time(expires) if expires else 0))
    db.commit()
    db.close()


def make_firefox(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    db = sqlite3.connect(path)
    db.execute("CREATE TABLE moz_cookies (host TEXT, name TEXT, value TEXT, path TEXT, expiry INTEGER, "
               "isSecure INTEGER, isHttpOnly INTEGER, sameSite INTEGER)")
    db.executemany("INSERT INTO moz_cookies VALUES (?, ?, ?, '/', ?, 0, 0, 2)", rows)
    db.commit()
    db.close()


def make_safari(path, rows):
    records = []
    for domain, name, value, expires in rows:
        strings = b""
        offsets = []
        for text in (domain, name, "/", value):
            offsets.append(56 + len(strings))
            strings += text.encode() + b"\0"
        body = struct.pack("<4I", 0, 0, 1, 0) + struct.pack("<4I", *offsets) + b"\0" * 8
        body += struct.pack("<dd", expires - 978307200, 0.0) + strings
        records.append(struct.pack("<I", len(body)) + body[4:])
    header = struct.pack(">I", 0x100) + struct.pack("<I", len(records))
    start = len(header) + 4 * len(records) + 4
    offsets, at = [], start
    for record in records:
        offsets.append(at)
        at += len(record)
    page = header + struct.pack(f"<{len(records)}I", *offsets) + b"\0" * 4 + b"".join(records)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"cook" + struct.pack(">I", 1) + struct.pack(">I", len(page)) + page)


@pytest.fixture
def home(tmp_path):
    support = tmp_path / "Library" / "Application Support"
    chrome = support / "Google" / "Chrome"
    make_chromium(chrome / "Default" / "Cookies", [
        (".github.com", "user_session", "secret-1", LATER),
        ("github.com", "_gh_sess", "secret-2", None),
        (".api.github.com", "tok", "secret-3", LATER),
        (".example.co.uk", "id", "secret-4", LATER),
        (".old.com", "gone", "secret-5", NOW - 10),
    ])
    make_chromium(chrome / "Profile 1" / "Network" / "Cookies", [(".work.dev", "w", "secret-6", LATER)], version=20)
    (chrome / "Local State").write_text(json.dumps({"profile": {"info_cache": {
        "Default": {"name": "Personal"}, "Profile 1": {"name": "Work"}}}}))
    firefox = support / "Firefox"
    make_firefox(firefox / "Profiles" / "abc.default" / "cookies.sqlite", [
        (".mozilla.org", "moz", "plain-1", int(LATER)), ("bugzilla.mozilla.org", "bz", "plain-2", int(LATER * 1000)),
        ("other.net", "o", "plain-3", int(LATER))])
    (firefox / "profiles.ini").write_text("[Profile0]\nName=default\nIsRelative=1\nPath=Profiles/abc.default\n")
    make_safari(tmp_path / "Library" / "Containers" / "com.apple.Safari" / "Data" / "Library" / "Cookies"
                / "Cookies.binarycookies", [(".apple.com", "a", "safari-1", LATER), ("news.ycombinator.com", "h", "safari-2", LATER)])
    return tmp_path


def by_id(home):
    return {source.id: source for source in ci.find_sources(home)}


def test_finds_each_browser_profile_by_its_own_name(home):
    sources = ci.find_sources(home)
    assert [source.name for source in sources] == ["Chrome · Personal", "Chrome · Work", "Firefox", "Safari"]
    assert sources[0].keychain == "Chrome Safe Storage" and sources[0].kind == "chromium"
    assert set(sources[0].public()) == {"id", "name", "kind"}  # no path or Keychain name goes to the page


def test_listing_sites_reads_no_values_and_needs_no_key(home):
    sources = by_id(home)
    assert ci.list_sites(sources["Chrome:Default"]) == [
        {"site": "example.co.uk", "count": 1}, {"site": "github.com", "count": 3}, {"site": "old.com", "count": 1}]
    assert [item["site"] for item in ci.list_sites(sources["Firefox:abc.default"])] == ["mozilla.org", "other.net"]
    assert [item["site"] for item in ci.list_sites(sources["safari"])] == ["apple.com", "ycombinator.com"]


def test_reads_only_the_chosen_sites_and_decrypts_them(home):
    asked = []
    def key(source):
        asked.append(source.keychain)
        return PASSWORD
    cookies, skipped = ci.read_cookies(by_id(home)["Chrome:Default"], ["github.com"], key, now=NOW)
    assert skipped == 0 and asked == ["Chrome Safe Storage"]
    assert {(cookie.domain, cookie.name, cookie.value) for cookie in cookies} == {
        (".github.com", "user_session", "secret-1"), ("github.com", "_gh_sess", "secret-2"), (".api.github.com", "tok", "secret-3")}
    session = next(cookie for cookie in cookies if cookie.name == "_gh_sess")
    assert session.expires is None and session.secure and session.http_only and session.same_site == "lax"
    assert abs(next(c for c in cookies if c.name == "tok").expires - LATER) < 1


def test_an_older_chromium_without_the_host_hash_also_decrypts(home):
    cookies, _ = ci.read_cookies(by_id(home)["Chrome:Profile 1"], ["work.dev"], lambda source: PASSWORD, now=NOW)
    assert [cookie.value for cookie in cookies] == ["secret-6"]


def test_nothing_chosen_reads_nothing_and_asks_no_key(home):
    def key(source):
        raise AssertionError("the Keychain must not be asked")
    assert ci.read_cookies(by_id(home)["Chrome:Default"], [], key) == ([], 0)
    assert ci.read_cookies(by_id(home)["Chrome:Default"], ["old.com"], lambda s: PASSWORD, now=NOW) == ([], 0)


def test_a_wrong_key_skips_the_cookies_instead_of_importing_rubbish(home):
    cookies, skipped = ci.read_cookies(by_id(home)["Chrome:Default"], ["github.com"], lambda source: b"wrong", now=NOW)
    assert cookies == [] and skipped == 3


def test_reads_firefox_and_safari_without_a_key(home):
    sources = by_id(home)
    cookies, _ = ci.read_cookies(sources["Firefox:abc.default"], ["mozilla.org"], now=NOW)
    assert sorted(cookie.value for cookie in cookies) == ["plain-1", "plain-2"]
    assert all(abs(cookie.expires - LATER) < 1 and cookie.same_site == "strict" for cookie in cookies)
    cookies, _ = ci.read_cookies(sources["safari"], ["ycombinator.com"], now=NOW)
    assert [(cookie.domain, cookie.value, cookie.secure) for cookie in cookies] == [("news.ycombinator.com", "safari-2", True)]


def test_the_copy_of_the_cookie_file_is_deleted_after_reading(home, monkeypatch, tmp_path):
    scratch = tmp_path / "scratch"
    scratch.mkdir()
    monkeypatch.setattr(ci.tempfile, "tempdir", str(scratch))
    ci.list_sites(by_id(home)["Chrome:Default"])
    ci.read_cookies(by_id(home)["Firefox:abc.default"], ["mozilla.org"], now=NOW)
    assert list(scratch.iterdir()) == []


def test_a_keychain_refusal_is_a_plain_message(monkeypatch, home):
    monkeypatch.setattr(ci.subprocess, "run", lambda *a, **k: type("R", (), {"returncode": 128, "stdout": b""})())
    with pytest.raises(ci.CookieError, match="Allow"):
        ci.read_cookies(by_id(home)["Chrome:Default"], ["github.com"], now=NOW)


def test_site_of_groups_subdomains():
    assert ci.site_of(".mail.google.com") == "google.com"
    assert ci.site_of("www.bbc.co.uk") == "bbc.co.uk"
    assert ci.site_of("localhost") == "localhost"
    assert ci.site_of("127.0.0.1") == "127.0.0.1"


def test_no_sources_on_other_systems(monkeypatch):
    monkeypatch.setattr(ci.sys, "platform", "linux")
    assert ci.find_sources() == []


# --- the desktop window's bridge -------------------------------------------------------


class FakeBrowser:
    def __init__(self):
        self.cookies = []
        self.removed = None

    def add_cookies(self, cookies):
        self.cookies += cookies
        return len(cookies)

    def remove_cookies(self, sites):
        self.removed = sites
        return 2


class FakeWindow:
    def __init__(self, url="http://127.0.0.1:5000/", answer=True):
        self.url, self.answer, self.asked = url, answer, []

    def get_current_url(self):
        return self.url

    def create_confirmation_dialog(self, title, message):
        self.asked.append(message)
        return self.answer


@pytest.fixture
def bridge(home, monkeypatch, tmp_path):
    from jarvis.browser_view import ImportedSites
    from jarvis.desktop import WindowApi

    real = ci.find_sources
    monkeypatch.setattr(ci, "find_sources", lambda: real(home))
    monkeypatch.setattr(ci, "keychain_key", lambda source: PASSWORD)
    api = WindowApi(0, None, "http://127.0.0.1:5000", FakeBrowser(), ImportedSites(tmp_path / "sites.json"))
    api._window = FakeWindow()
    return api


def test_the_bridge_imports_only_after_the_user_confirms(bridge):
    assert [source["name"] for source in bridge.cookie_sources()][0] == "Chrome · Personal"
    assert {item["site"] for item in bridge.cookie_sites("Chrome:Default")["sites"]} == {"github.com", "example.co.uk", "old.com"}
    bridge._window.answer = False
    assert bridge.cookie_import("Chrome:Default", ["github.com"]) == {"cancelled": True}
    assert bridge._browser.cookies == []
    bridge._window.answer = True
    result = bridge.cookie_import("Chrome:Default", ["github.com"])
    assert result == {"imported": 3, "skipped": 0}
    assert "github.com" in bridge._window.asked[-1] and "Chrome" in bridge._window.asked[-1]
    assert "secret" not in json.dumps(result)  # the page gets counts, never values
    assert bridge._imported.load() == {"github.com"}
    assert bridge.cookie_clear() == {"removed": 2} and bridge._browser.removed == {"github.com"}
    assert bridge._imported.load() == set()


def test_the_bridge_refuses_when_nothing_is_chosen_or_the_window_left_jarvis(bridge):
    assert "error" in bridge.cookie_import("Chrome:Default", [])
    assert bridge._window.asked == []
    bridge._window.url = "https://evil.example/"
    assert bridge.cookie_sources() == [] and "error" in bridge.cookie_sites("Chrome:Default")
    assert "error" in bridge.cookie_import("Chrome:Default", ["github.com"]) and bridge._browser.cookies == []


def test_without_the_pane_browser_there_is_no_cookie_import():
    from jarvis.desktop import WindowApi

    api = WindowApi(0)
    api._window = FakeWindow()
    assert api.browser_info() == {"embedded": False, "cookies": False}
    assert api.cookie_sources() == [] and "error" in api.cookie_clear()
