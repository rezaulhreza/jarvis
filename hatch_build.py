"""Put the built web UI in the wheel when it exists.

A fresh clone has no web/dist until `npm run build` runs. The install must still work then,
and the terminal UI needs no web build. An editable install reads web/dist from the checkout.
"""

from pathlib import Path

from hatchling.builders.hooks.plugin.interface import BuildHookInterface


class WebBuildHook(BuildHookInterface):
    def initialize(self, version, build_data):
        dist = Path(self.root) / "web" / "dist"
        if version != "editable" and dist.is_dir():
            build_data["force_include"][str(dist)] = "jarvis/web_dist"
