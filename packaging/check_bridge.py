"""Check that the packaged app can be the tool bridge: python packaging/check_bridge.py dist/Jarvis/Jarvis

The app has no console on Windows, so only a real build shows whether its stdin and stdout work.
"""

import http.server
import json
import os
import subprocess
import sys
import threading


class Host(http.server.BaseHTTPRequestHandler):
    """Answers a message with its own method name, the way Jarvis's tool host answers a call."""

    def do_POST(self):
        message = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        allowed = self.headers["Authorization"] == "Bearer check"
        body = json.dumps({"jsonrpc": "2.0", "id": message["id"], "result": message["method"] if allowed else "refused"}).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *arguments):
        pass


def main() -> None:
    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Host)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    app = subprocess.Popen(
        [os.path.abspath(sys.argv[1]), "--tool-bridge"], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
        env={**os.environ, "JARVIS_TOOLS_URL": f"http://127.0.0.1:{server.server_port}/mcp", "JARVIS_TOOLS_TOKEN": "check"})
    stop = threading.Timer(60, app.kill)
    stop.start()
    app.stdin.write(b'{"jsonrpc": "2.0", "id": 1, "method": "ping"}\n')
    app.stdin.flush()
    answer = app.stdout.readline()
    app.stdin.close()
    code = app.wait()
    stop.cancel()
    if not answer or json.loads(answer).get("result") != "ping" or code != 0:
        sys.exit(f"The app did not work as the tool bridge. Answer: {answer!r}, exit code: {code}")
    print("The app works as the tool bridge.")


if __name__ == "__main__":
    main()
