#!/usr/bin/env python3
"""Minimal localhost-only reverse proxy to an OpenAI-compatible /v1/chat/completions API.

Used to run `omp` with cloud OpenAI-compatible models inside an
air-gapped systemd-run + bwrap sandbox (`IPAddressDeny=any`, `IPAddressAllow=localhost`)
so the model has ZERO internet access in bash or tools, and the real API key never enters
the sandbox.

Usage:
  openai_local_proxy.py <upstream_base_url> <key_source> <port_file> [log_path]

  <key_source> is either:
    - a path to a plain text file containing the API key, OR
    - `models-yml:<provider_name>:<path_to_models_yml>` to read `apiKey` in memory
      without ever writing the secret to a temp file.
"""
import http.client
import http.server
import json
import os
import pathlib
import re
import socketserver
import ssl
import sys
import time
import urllib.parse

UPSTREAM_URL = sys.argv[1].rstrip("/")
KEY_SOURCE = sys.argv[2]
PORT_FILE = pathlib.Path(sys.argv[3])
LOG_PATH = pathlib.Path(sys.argv[4]) if len(sys.argv) > 4 else None
STRIP_OLD_REASONING = os.environ.get("SWE26_STRIP_OLD_REASONING", "1") != "0"
MAX_RETRIES = int(os.environ.get("SWE26_PROXY_RETRIES", "4"))

UP = urllib.parse.urlsplit(UPSTREAM_URL)
UP_SCHEME = UP.scheme.lower()
UP_HOST = UP.hostname
UP_PORT = UP.port or (443 if UP_SCHEME == "https" else 80)
UP_BASE_PATH = UP.path.rstrip("/")  # e.g. "/v1"

if KEY_SOURCE.startswith("models-yml:"):
    _, prov, ypath = KEY_SOURCE.split(":", 2)
    txt = pathlib.Path(ypath).read_text(encoding="utf-8")
    m = re.search(rf"(?:^|\n)\s*{re.escape(prov)}:\s*\n(.*?)(?=\n\s{{0,2}}[A-Za-z0-9_-]+:\s*\n|\Z)", txt, re.S)
    if not m:
        raise SystemExit(f"Provider {prov!r} not found in {ypath}")
    km = re.search(r'apiKey:\s*["\']?([^"\'\s]+)["\']?', m.group(1))
    if not km:
        raise SystemExit(f"apiKey not found under provider {prov!r} in {ypath}")
    API_KEY = km.group(1).strip()
else:
    API_KEY = pathlib.Path(KEY_SOURCE).read_text(encoding="utf-8").strip()

SSL_CTX = ssl.create_default_context()

HOP_BY_HOP = {
    "connection",
    "keep-alive",
    "proxy-authenticate",
    "proxy-authorization",
    "te",
    "trailers",
    "transfer-encoding",
    "upgrade",
    "host",
    "content-length",
    "authorization",
    "x-api-key",
    "accept-encoding",
}


def log_line(msg: str) -> None:
    if LOG_PATH:
        with LOG_PATH.open("a", encoding="utf-8") as f:
            f.write(msg + "\n")


class ThreadingHTTPServer(socketserver.ThreadingMixIn, http.server.HTTPServer):
    daemon_threads = True
    allow_reuse_address = True


def _sse_has_real_delta(buf: bytes) -> bool:
    """Return True once an SSE buffer contains actual text, reasoning, or tool_call output."""
    for raw_line in buf.splitlines():
        line = raw_line.strip()
        if not line.startswith(b"data:"):
            continue
        data = line[5:].strip()
        if not data or data == b"[DONE]":
            continue
        try:
            obj = json.loads(data)
        except Exception:
            continue
        if isinstance(obj, dict) and obj.get("error"):
            return False
        for ch in (obj.get("choices") or []):
            delta = ch.get("delta") or ch.get("message") or {}
            if not isinstance(delta, dict):
                continue
            for k in ("content", "reasoning_content", "reasoning", "reasoning_text"):
                v = delta.get(k)
                if isinstance(v, str) and len(v) > 0:
                    return True
            tc = delta.get("tool_calls")
            if isinstance(tc, list) and len(tc) > 0:
                return True
    return False


class ProxyHandler(http.server.BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, fmt, *args):
        pass

    def _forbid(self):
        log_line(f"FORBID {self.command} {self.path}")
        body = b'{"error":{"type":"forbidden","message":"only GET /v1/models and POST /v1/chat/completions allowed"}}'
        self.send_response(403)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Connection", "close")
        self.end_headers()
        self.wfile.write(body)

    def _forward(self, method: str, allowed_suffix: str):
        parsed = urllib.parse.urlsplit(self.path)
        if parsed.path != f"/v1{allowed_suffix}":
            self._forbid()
            return

        length = int(self.headers.get("Content-Length", "0"))
        body = self.rfile.read(length) if length > 0 else b""

        meta_note = ""
        is_stream_req = False
        if method == "POST" and body:
            try:
                payload = json.loads(body)
                eff = payload.get("reasoning_effort") or (payload.get("reasoning") or {}).get("effort")
                mdl = payload.get("model")
                is_stream_req = bool(payload.get("stream"))
                modified = False
                # Belt-and-suspenders: strip any server-side web_search / web_fetch tools.
                tools = payload.get("tools")
                if isinstance(tools, list):
                    filtered = [
                        t for t in tools
                        if str((t.get("function") or {}).get("name") or t.get("name") or "") not in ("web_search", "web_fetch", "fetch")
                        and not str(t.get("type", "")).startswith(("web_search", "web_fetch"))
                    ]
                    if len(filtered) != len(tools):
                        payload["tools"] = filtered
                        modified = True
                # Trim stale replayed reasoning_content from assistant turns earlier than
                # the most recent assistant message so multi-turn JSON bodies don't balloon
                # past 1-2 MB when omp enables local replayReasoningContent.
                stripped_cnt = 0
                if STRIP_OLD_REASONING and isinstance(payload.get("messages"), list):
                    msgs = payload["messages"]
                    asst_idxs = [i for i, m in enumerate(msgs) if isinstance(m, dict) and m.get("role") == "assistant"]
                    for idx in asst_idxs[:-1]:
                        m = msgs[idx]
                        for rk in ("reasoning_content", "reasoning", "reasoning_text"):
                            if rk in m:
                                del m[rk]
                                stripped_cnt += 1
                                modified = True
                if modified:
                    body = json.dumps(payload).encode("utf-8")
                strip_s = f" stripped={stripped_cnt}" if stripped_cnt else ""
                meta_note = f" model={mdl} effort={eff} stream={payload.get('stream')}{strip_s}"
            except Exception:
                pass

        fwd_headers = {
            "Host": UP_HOST,
            "Authorization": f"Bearer {API_KEY}",
            "Accept-Encoding": "identity",
            "User-Agent": "swe26-airgap-proxy/1.0",
            "Connection": "close",
        }
        if method == "POST":
            fwd_headers["Content-Length"] = str(len(body))
        for k, v in self.headers.items():
            if k.lower() in HOP_BY_HOP:
                continue
            fwd_headers[k] = v

        target_path = f"{UP_BASE_PATH}{allowed_suffix}"
        if parsed.query:
            target_path += f"?{parsed.query}"

        attempts = MAX_RETRIES if (method == "POST" and allowed_suffix == "/chat/completions") else 2
        backoffs = (3, 8, 15, 25)
        last_err: Exception | None = None

        for attempt in range(1, attempts + 1):
            conn = None
            headers_sent = False
            try:
                if UP_SCHEME == "https":
                    conn = http.client.HTTPSConnection(UP_HOST, UP_PORT, timeout=600, context=SSL_CTX)
                else:
                    conn = http.client.HTTPConnection(UP_HOST, UP_PORT, timeout=600)
                conn.request(method, target_path, body=body if method == "POST" else None, headers=fwd_headers)
                resp = conn.getresponse()

                # Retry transient 429 / 5xx before sending headers downstream
                if resp.status in (429, 500, 502, 503, 504) and attempt < attempts:
                    err_snip = resp.read(512).decode("utf-8", errors="replace").replace("\n", " ")
                    log_line(f"RETRY_HTTP {resp.status} attempt={attempt}/{attempts} {method} {self.path}{meta_note} req={len(body)} body={err_snip!r}")
                    conn.close()
                    conn = None
                    time.sleep(backoffs[min(attempt - 1, len(backoffs) - 1)])
                    continue

                is_sse = "text/event-stream" in (resp.getheader("Content-Type") or "").lower()
                preflight = bytearray()

                # For SSE chat completions, peek until the first real output delta arrives;
                # if upstream drops/ends early with zero output (e.g., 155-169B error frame),
                # log verbatim and retry cleanly before sending headers to omp.
                if is_sse and is_stream_req and resp.status == 200:
                    eof_before_delta = False
                    while len(preflight) < 16384:
                        chunk = resp.read1(4096)
                        if not chunk:
                            eof_before_delta = True
                            break
                        preflight.extend(chunk)
                        if _sse_has_real_delta(bytes(preflight)):
                            break
                    if eof_before_delta and not _sse_has_real_delta(bytes(preflight)):
                        snip = bytes(preflight[:400]).decode("utf-8", errors="replace").replace("\n", "\\n")
                        if attempt < attempts:
                            log_line(f"RETRY_EMPTY_SSE attempt={attempt}/{attempts} {method} {self.path}{meta_note} req={len(body)} resp={len(preflight)} body={snip!r}")
                            conn.close()
                            conn = None
                            time.sleep(backoffs[min(attempt - 1, len(backoffs) - 1)])
                            continue
                        log_line(f"FINAL_EMPTY_SSE attempt={attempt}/{attempts} {method} {self.path}{meta_note} req={len(body)} resp={len(preflight)} body={snip!r}")

                self.send_response(resp.status, resp.reason)
                for hk, hv in resp.getheaders():
                    hkl = hk.lower()
                    if hkl in ("transfer-encoding", "connection", "keep-alive", "content-encoding"):
                        continue
                    if is_sse and hkl == "content-length":
                        continue
                    self.send_header(hk, hv)
                self.send_header("Connection", "close")
                self.end_headers()
                headers_sent = True

                total = 0
                try:
                    if preflight:
                        total += len(preflight)
                        self.wfile.write(preflight)
                        self.wfile.flush()
                    if is_sse:
                        while True:
                            chunk = resp.read1(4096)
                            if not chunk:
                                break
                            total += len(chunk)
                            self.wfile.write(chunk)
                            self.wfile.flush()
                    else:
                        while True:
                            chunk = resp.read(16384)
                            if not chunk:
                                break
                            total += len(chunk)
                            self.wfile.write(chunk)
                        self.wfile.flush()
                except (BrokenPipeError, ConnectionResetError):
                    pass

                retry_note = f" attempt={attempt}" if attempt > 1 else ""
                log_line(f"OK {resp.status} {method} {self.path}{meta_note}{retry_note} req={len(body)} resp={total}")
                last_err = None
                break
            except Exception as e:
                last_err = e
                if not headers_sent and attempt < attempts:
                    log_line(f"RETRY_ERR attempt={attempt}/{attempts} {method} {self.path}{meta_note} req={len(body)}: {e}")
                    time.sleep(backoffs[min(attempt - 1, len(backoffs) - 1)])
                    continue
                log_line(f"ERR {method} {self.path}{meta_note} req={len(body)}: {e}")
                if not headers_sent:
                    try:
                        err_b = json.dumps({"error": {"type": "proxy_error", "message": str(e)}}).encode()
                        self.send_response(502)
                        self.send_header("Content-Type", "application/json")
                        self.send_header("Content-Length", str(len(err_b)))
                        self.send_header("Connection", "close")
                        self.end_headers()
                        self.wfile.write(err_b)
                    except Exception:
                        pass
                break
            finally:
                if conn is not None:
                    try:
                        conn.close()
                    except Exception:
                        pass
        self.close_connection = True

    def do_GET(self):
        self._forward("GET", "/models")

    def do_POST(self):
        self._forward("POST", "/chat/completions")

    def do_PUT(self):
        self._forbid()

    def do_DELETE(self):
        self._forbid()


def main():
    srv = ThreadingHTTPServer(("127.0.0.1", 0), ProxyHandler)
    port = srv.server_address[1]
    PORT_FILE.write_text(f"{port}\n", encoding="utf-8")
    log_line(f"LISTEN 127.0.0.1:{port} -> {UPSTREAM_URL}")
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        srv.server_close()


if __name__ == "__main__":
    main()
