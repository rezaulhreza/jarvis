"""The Browser pane of the desktop app on macOS: a web view of its own, placed over the pane.

The view is a WKWebView with its own cookie store, kept apart from the Jarvis window. Pages in it get no
``window.pywebview`` bridge, so a website cannot reach Jarvis. Imported cookies go into this store and stay there.
"""

from __future__ import annotations

import json
import threading
from collections.abc import Callable, Iterable
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

from .cookie_import import Cookie, site_of

# A fixed identifier, so that the store (and the sign-ins in it) is the same each time the app starts.
_STORE_ID = "6A0F5C1E-3B7D-4C55-9E62-4A1B7C0D9F31"
# Without the Safari part of the user agent, some sign-in pages say that the browser is not supported.
_AGENT_SUFFIX = "Version/18.0 Safari/605.1.15"


def web_page(url: str) -> bool:
    """True for an http or https address. The Browser pane loads nothing else."""
    try:
        parsed = urlparse(str(url))
    except ValueError:
        return False
    return parsed.scheme in ("http", "https") and bool(parsed.hostname)


class ImportedSites:
    """The sites the user imported cookies for: names only, no cookies. Clear uses it."""

    def __init__(self, path: Path):
        self.path = path

    def load(self) -> set[str]:
        try:
            return {str(site) for site in json.loads(self.path.read_text(encoding="utf-8"))}
        except (OSError, ValueError, TypeError):
            return set()

    def add(self, sites: Iterable[str]) -> None:
        self._save(self.load() | set(sites))

    def clear(self) -> None:
        self._save(set())

    def _save(self, sites: set[str]) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text(json.dumps(sorted(sites)), encoding="utf-8")


def _on_main(work: Callable[[], Any], timeout: float = 10) -> Any:
    """Run AppKit work on the main thread and wait for its result."""
    import Foundation
    from PyObjCTools import AppHelper

    if Foundation.NSThread.isMainThread():
        return work()
    box: dict[str, Any] = {}
    done = threading.Event()

    def run() -> None:
        try:
            box["value"] = work()
        except BaseException as exc:  # handed back to the calling thread
            box["error"] = exc
        finally:
            done.set()

    AppHelper.callAfter(run)
    if not done.wait(timeout):
        raise TimeoutError("The window did not answer.")
    if "error" in box:
        raise box["error"]
    return box.get("value")


class MacBrowser:
    """A WKWebView over the Browser pane of one Jarvis window."""

    def __init__(self, window: Any):
        self._window = window  # the pywebview window of the Jarvis UI
        self._view: Any = None
        self._delegate: Any = None

    # --- the view ------------------------------------------------------------------

    def _make(self) -> Any:
        import AppKit
        import Foundation
        import WebKit

        config = WebKit.WKWebViewConfiguration.alloc().init()
        store_id = Foundation.NSUUID.alloc().initWithUUIDString_(_STORE_ID)
        if hasattr(WebKit.WKWebsiteDataStore, "dataStoreForIdentifier_"):  # macOS 14 and later: kept on disk
            config.setWebsiteDataStore_(WebKit.WKWebsiteDataStore.dataStoreForIdentifier_(store_id))
        else:
            config.setWebsiteDataStore_(WebKit.WKWebsiteDataStore.nonPersistentDataStore())
        config.setApplicationNameForUserAgent_(_AGENT_SUFFIX)
        view = WebKit.WKWebView.alloc().initWithFrame_configuration_(Foundation.NSMakeRect(0, 0, 10, 10), config)
        view.setHidden_(True)
        self._delegate = _ui_delegate().alloc().init()
        view.setUIDelegate_(self._delegate)
        if hasattr(view, "setInspectable_"):
            view.setInspectable_(True)
        parent = self._window.native.contentView()
        parent.addSubview_positioned_relativeTo_(view, AppKit.NSWindowAbove, None)
        return view

    def _place(self, rect: dict[str, float]) -> None:
        import Foundation

        parent = self._view.superview()
        x, top = float(rect.get("x", 0)), float(rect.get("y", 0))
        width, height = max(1.0, float(rect.get("width", 1))), max(1.0, float(rect.get("height", 1)))
        y = top if parent.isFlipped() else parent.frame().size.height - top - height
        self._view.setFrame_(Foundation.NSMakeRect(x, y, width, height))

    def open(self, url: str, rect: dict[str, float]) -> bool:
        if not web_page(url):
            return False

        def work() -> None:
            import Foundation

            if self._view is None:
                self._view = self._make()
            self._place(rect)
            self._view.setHidden_(False)
            self._view.loadRequest_(Foundation.NSURLRequest.requestWithURL_(Foundation.NSURL.URLWithString_(url)))
        _on_main(work)
        return True

    def place(self, rect: dict[str, float]) -> None:
        def work() -> None:
            if self._view is not None:
                self._place(rect)
                self._view.setHidden_(False)
        _on_main(work)

    def hide(self) -> None:
        _on_main(lambda: self._view.setHidden_(True) if self._view is not None else None)

    def go(self, action: str) -> None:
        names = {"back": "goBack", "forward": "goForward", "reload": "reload", "stop": "stopLoading"}
        if action in names:
            _on_main(lambda: getattr(self._view, names[action])() if self._view is not None else None)

    def state(self) -> dict[str, Any]:
        def work() -> dict[str, Any]:
            view = self._view
            if view is None:
                return {"url": "", "title": "", "back": False, "forward": False, "loading": False}
            url = view.URL()
            return {"url": str(url.absoluteString()) if url else "", "title": str(view.title() or ""),
                    "back": bool(view.canGoBack()), "forward": bool(view.canGoForward()),
                    "loading": bool(view.isLoading())}
        return _on_main(work)

    # --- cookies ---------------------------------------------------------------------

    def _store(self) -> Any:
        if self._view is None:
            self._view = self._make()
        return self._view.configuration().websiteDataStore().httpCookieStore()

    def add_cookies(self, cookies: list[Cookie]) -> int:
        """Put cookies into the pane's own store. How many it took."""
        import Foundation

        done = threading.Event()
        taken = [0]
        pending = [0]

        def finished() -> None:
            pending[0] -= 1
            if pending[0] <= 0:
                done.set()

        def work() -> None:
            store = self._store()
            made = [made for made in (_ns_cookie(Foundation, cookie) for cookie in cookies) if made is not None]
            taken[0] = len(made)
            pending[0] = len(made)
            if not made:
                done.set()
            for item in made:
                store.setCookie_completionHandler_(item, finished)
        _on_main(work)
        done.wait(30)
        return taken[0]

    def remove_cookies(self, sites: set[str]) -> int:
        """Delete the cookies of these sites from the pane's own store. How many it deleted."""
        done = threading.Event()
        removed = [0]

        def work() -> None:
            store = self._store()

            def found(cookies: Any) -> None:
                matching = [cookie for cookie in (cookies or []) if site_of(str(cookie.domain())) in sites]
                removed[0] = len(matching)
                if not matching:
                    done.set()
                left = [len(matching)]

                def deleted() -> None:
                    left[0] -= 1
                    if left[0] <= 0:
                        done.set()
                for cookie in matching:
                    store.deleteCookie_completionHandler_(cookie, deleted)
            store.getAllCookies_(found)
        _on_main(work)
        done.wait(30)
        if self._view is not None:
            self.go("reload")
        return removed[0]


def _ns_cookie(Foundation: Any, cookie: Cookie) -> Any:
    properties: dict[Any, Any] = {
        Foundation.NSHTTPCookieDomain: cookie.domain,
        Foundation.NSHTTPCookiePath: cookie.path or "/",
        Foundation.NSHTTPCookieName: cookie.name,
        Foundation.NSHTTPCookieValue: cookie.value,
    }
    if cookie.secure:
        properties[Foundation.NSHTTPCookieSecure] = "TRUE"
    if cookie.http_only:
        properties["HttpOnly"] = "TRUE"
    if cookie.expires is not None:
        properties[Foundation.NSHTTPCookieExpires] = Foundation.NSDate.dateWithTimeIntervalSince1970_(cookie.expires)
    else:
        properties[Foundation.NSHTTPCookieDiscard] = "TRUE"
    policies = {"lax": "NSHTTPCookieSameSiteLax", "strict": "NSHTTPCookieSameSiteStrict"}
    if cookie.same_site in policies and hasattr(Foundation, policies[cookie.same_site]):
        properties[Foundation.NSHTTPCookieSameSitePolicy] = getattr(Foundation, policies[cookie.same_site])
    return Foundation.NSHTTPCookie.cookieWithProperties_(properties)


_DELEGATE: Any = None


def _ui_delegate() -> Any:
    """A WKUIDelegate that opens links meant for a new window in the same view. Made once per process."""
    global _DELEGATE
    if _DELEGATE is None:
        import Foundation
        import objc
        import WebKit  # noqa: F401 - loads the WKUIDelegate protocol

        class JarvisBrowserDelegate(Foundation.NSObject, protocols=[objc.protocolNamed("WKUIDelegate")]):
            def webView_createWebViewWithConfiguration_forNavigationAction_windowFeatures_(self, view, config, action,
                                                                                         features):
                request = action.request()
                if request is not None and request.URL() is not None and web_page(str(request.URL().absoluteString())):
                    view.loadRequest_(request)
                return None

        _DELEGATE = JarvisBrowserDelegate
    return _DELEGATE
