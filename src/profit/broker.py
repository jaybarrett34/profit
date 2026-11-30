"""Local token broker for the ProjectX (TopstepX) Gateway. Read-only, localhost only.

Why: the app must never hold the API key or the session token.
- The API key is read from macOS Keychain (service "projectx-api", account = your username),
  or PROJECTX_API_KEY as a fallback for non-Mac machines. Never from a file in the repo.
- The key is traded for a session token that lives only in this process's memory and is
  refreshed before its ~24 h expiry. It is never logged or written to disk.
- The broker binds 127.0.0.1 and serves GET /bars and GET /health. There is no order route.
- Every request must carry X-Profit-Secret: a random value made at startup and written to
  ~/.profit/broker.secret with mode 0600, so other local users and browser pages can't call it.

Run:  uv run python -m profit.broker --user <projectx username>
"""
from __future__ import annotations

import argparse
import json
import os
import secrets
import subprocess
import threading
import time
import urllib.request
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

BASE = "https://api.topstepx.com"
SECRET_PATH = Path.home() / ".profit" / "broker.secret"
PORT = 8799
REFRESH_S = 20 * 3600


def keychain_key(user: str, service: str = "projectx-api") -> str:
    try:
        return subprocess.run(["security", "find-generic-password", "-a", user, "-s", service, "-w"],
                              check=True, capture_output=True, text=True).stdout.strip()
    except (FileNotFoundError, subprocess.CalledProcessError):
        key = os.environ.get("PROJECTX_API_KEY")
        if not key:
            raise SystemExit("no API key: add it with\n  security add-generic-password -a <user> -s projectx-api -w")
        return key


class Gateway:
    """Holds the session token in memory only."""

    def __init__(self, user: str, key: str, symbol: str = "MNQ", live: bool = False):
        self.user, self._key, self.symbol, self.live = user, key, symbol, live
        self._token: str | None = None
        self._issued = 0.0
        self._contract: str | None = None
        self._lock = threading.Lock()

    def _post(self, path: str, body: dict, auth: bool = True) -> dict:
        headers = {"Content-Type": "application/json", "accept": "text/plain"}
        if auth:
            headers["Authorization"] = f"Bearer {self.token()}"
        req = urllib.request.Request(BASE + path, json.dumps(body).encode(), headers)
        with urllib.request.urlopen(req, timeout=20) as r:
            out = json.loads(r.read())
        if not out.get("success", True):
            raise RuntimeError(f"{path} failed: errorCode {out.get('errorCode')}")   # never echo the body
        return out

    def token(self) -> str:
        with self._lock:
            if not self._token or time.time() - self._issued > REFRESH_S:
                out = self._post("/api/Auth/loginKey", {"userName": self.user, "apiKey": self._key}, auth=False)
                self._token, self._issued = out["token"], time.time()
            return self._token

    def contract(self) -> str:
        if not self._contract:
            found = self._post("/api/Contract/search", {"searchText": self.symbol, "live": self.live})
            self._contract = found["contracts"][0]["id"]
        return self._contract

    def bars(self, start: str, end: str) -> list[dict]:
        body = {"contractId": self.contract(), "live": self.live, "startTime": start, "endTime": end,
                "unit": 2, "unitNumber": 1, "limit": 20_000, "includePartialBar": False}
        return self._post("/api/History/retrieveBars", body)["bars"]


def make_handler(gw: Gateway, secret: str):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *a):          # no request logging: URLs could carry ranges, never tokens, but keep quiet
            pass

        def _send(self, code: int, obj) -> None:
            data = json.dumps(obj).encode()
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self):
            if not secrets.compare_digest(self.headers.get("X-Profit-Secret", ""), secret):
                return self._send(403, {"error": "forbidden"})
            url = urlparse(self.path)
            if url.path == "/health":
                return self._send(200, {"ok": True, "symbol": gw.symbol})
            if url.path == "/bars":
                q = parse_qs(url.query)
                try:
                    return self._send(200, {"bars": gw.bars(q["start"][0], q["end"][0])})
                except Exception as e:                 # report the type only
                    return self._send(502, {"error": type(e).__name__})
            return self._send(404, {"error": "no such route"})

        def do_POST(self):
            self._send(405, {"error": "read-only broker"})

    return Handler


def write_secret() -> str:
    SECRET_PATH.parent.mkdir(mode=0o700, exist_ok=True)
    value = secrets.token_urlsafe(32)
    fd = os.open(SECRET_PATH, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(fd, "w") as f:
        f.write(value)
    return value


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--user", required=True)
    ap.add_argument("--symbol", default="MNQ")
    ap.add_argument("--port", type=int, default=PORT)
    a = ap.parse_args()
    gw = Gateway(a.user, keychain_key(a.user), a.symbol)
    secret = write_secret()
    srv = ThreadingHTTPServer(("127.0.0.1", a.port), make_handler(gw, secret))
    print(f"broker on 127.0.0.1:{a.port} ({datetime.now(timezone.utc):%H:%M}Z), secret in {SECRET_PATH}")
    try:
        srv.serve_forever()
    finally:
        SECRET_PATH.unlink(missing_ok=True)       # the secret dies with the process


if __name__ == "__main__":
    main()
