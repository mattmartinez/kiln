#!/usr/bin/env python3
"""Minimal localhost-only reverse proxy to https://api.anthropic.com/v1/messages.

Used to run `omp` with Anthropic API models inside an air-gapped systemd-run + bwrap
sandbox (`IPAddressDeny=any`, `IPAddressAllow=localhost`) so the model has ZERO
internet access in bash or tools, and the real key/token never enters the sandbox.

Supports two credential modes (auto-detected from the secret file):
  - plain API key file (x-api-key)
  - Claude Code OAuth credentials JSON (`claudeAiOauth.accessToken`, Bearer + billing header)
"""
import http.client
import http.server
import json
import pathlib
import socketserver
import ssl
import sys
import time
import urllib.parse

SECRET_PATH = pathlib.Path(sys.argv[1])
PORT_FILE = pathlib.Path(sys.argv[2])
LOG_PATH = pathlib.Path(sys.argv[3]) if len(sys.argv) > 3 else None

OAUTH_BETA = "oauth-2025-04-20"
# Anthropic gates Claude Code OAuth traffic on this billing header block.
OAUTH_SYSTEM_PREFIX = "x-anthropic-billing-header: cc_version=2.1.337.fe7; cc_entrypoint=sdk-cli;"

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

RETRY_STATUSES = (429, 500, 502, 503, 529)
MAX_RETRIES = 5


def log_line(msg: str) -> None:
    if LOG_PATH:
        with LOG_PATH.open("a") as f:
            f.write(msg + "\n")


def load_credentials() -> dict:
    """Return {'mode': 'oauth', 'token': ...} or {'mode': 'key', 'key': ...}."""
    raw = SECRET_PATH.read_text(encoding="utf-8").strip()
    try:
        d = json.loads(raw)
        if isinstance(d, dict):
            oauth = d.get("claudeAiOauth")
            if isinstance(oauth, dict) and oauth.get("accessToken"):
                return {"mode": "oauth", "token": str(oauth["accessToken"])}
            if d.get("accessToken"):
                return {"mode": "oauth", "token": str(d["accessToken"])}
    except Exception:
        pass
    return {"mode": "key", "key": raw}


def inject_oauth_system(body: bytes) -> bytes:
    """Prepend Anthropic's Claude Code billing header to the system prompt (OAuth only)."""
    try:
        payload = json.loads(body)
    except Exception:
        return body
    if not isinstance(payload, dict):
        return body

    block = {"type": "text", "text": OAUTH_SYSTEM_PREFIX}
    sysval = payload.get("system")
    if isinstance(sysval, str):
        if sysval.startswith("x-anthropic-billing-header"):
            return body
        payload["system"] = [block, {"type": "text", "text": sysval}] if sysval else [block]
    elif isinstance(sysval, list):
        if any(
            isinstance(b, dict) and str(b.get("text", "")).startswith("x-anthropic-billing-header")
            for b in sysval
        ):
            return body
        payload["system"] = [block] + sysval
    elif sysval is None:
        payload["system"] = [block]
    else:
        return body
    return json.dumps(payload).encode("utf-8")


class ThreadingHTTPServer(socketserver.ThreadingMixIn, http.server.HTTPServer):
    daemon_threads = True
    allow_reuse_address = True


class ProxyHandler(http.server.BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, fmt, *args):
        pass

    def _forbid(self):
        log_line(f"FORBID {self.command} {self.path}")
        body = b'{"type":"error","error":{"type":"forbidden","message":"only POST /v1/messages allowed"}}'
        self.send_response(403)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Connection", "close")
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        self._forbid()

    def do_PUT(self):
        self._forbid()

    def do_DELETE(self):
        self._forbid()

    def do_POST(self):
        parsed = urllib.parse.urlsplit(self.path)
        if parsed.path != "/v1/messages":
            self._forbid()
            return

        length = int(self.headers.get("Content-Length", "0"))
        body = self.rfile.read(length) if length > 0 else b""

        # Belt-and-suspenders: strip any server-side web_search / web_fetch tool defs.
        try:
            payload = json.loads(body)
            tools = payload.get("tools")
            if isinstance(tools, list):
                filtered = [
                    t for t in tools
                    if not str(t.get("type", "")).startswith(("web_search", "web_fetch"))
                    and str(t.get("name", "")) not in ("web_search", "web_fetch", "fetch")
                ]
                if len(filtered) != len(tools):
                    payload["tools"] = filtered
                    body = json.dumps(payload).encode("utf-8")
        except Exception:
            pass

        try:
            creds = load_credentials()
        except Exception as e:
            log_line(f"ERR credentials: {e}")
            creds = {"mode": "key", "key": ""}

        fwd_headers = {
            "Host": "api.anthropic.com",
            "Accept-Encoding": "identity",
            "Connection": "close",
        }

        if creds["mode"] == "oauth":
            body = inject_oauth_system(body)
            fwd_headers["anthropic-version"] = "2023-06-01"
            fwd_headers["content-type"] = "application/json"
            fwd_headers["Authorization"] = f"Bearer {creds['token']}"
            fwd_headers["user-agent"] = "claude-cli/2.1.337 (external, sdk-cli)"
            fwd_headers["x-app"] = "cli"
            fwd_headers["anthropic-dangerous-direct-browser-access"] = "true"
            betas = []
            for k, v in self.headers.items():
                if k.lower() == "anthropic-beta":
                    betas.extend(p.strip() for p in v.split(",") if p.strip())
            if OAUTH_BETA not in betas:
                betas.append(OAUTH_BETA)
            fwd_headers["anthropic-beta"] = ",".join(dict.fromkeys(betas))
            upstream_path = "/v1/messages?beta=true"
        else:
            fwd_headers["x-api-key"] = creds["key"]
            for k, v in self.headers.items():
                kl = k.lower()
                if kl in HOP_BY_HOP:
                    continue
                # Strip oauth beta flag since we authenticate with x-api-key
                if kl == "anthropic-beta":
                    parts = [p.strip() for p in v.split(",") if p.strip() and not p.strip().startswith("oauth-")]
                    if parts:
                        fwd_headers[k] = ",".join(parts)
                    continue
                fwd_headers[k] = v
            upstream_path = self.path

        fwd_headers["Content-Length"] = str(len(body))

        conn = None
        resp = None
        try:
            for attempt in range(MAX_RETRIES + 1):
                conn = http.client.HTTPSConnection("api.anthropic.com", 443, timeout=600, context=SSL_CTX)
                conn.request("POST", upstream_path, body=body, headers=fwd_headers)
                resp = conn.getresponse()
                if resp.status in RETRY_STATUSES and attempt < MAX_RETRIES:
                    err_body = resp.read()
                    retry_after = resp.getheader("Retry-After")
                    delay = float(retry_after) if (retry_after or "").replace(".", "", 1).isdigit() else min(30.0, 2.0 ** attempt)
                    log_line(f"RETRY {resp.status} attempt={attempt + 1} sleep={delay:.1f}s err={err_body[:160]!r}")
                    try:
                        conn.close()
                    except Exception:
                        pass
                    conn = None
                    time.sleep(delay)
                    continue
                break

            if resp is None:
                raise RuntimeError("no upstream response")

            self.send_response(resp.status, resp.reason)
            is_sse = "text/event-stream" in (resp.getheader("Content-Type") or "").lower()
            for hk, hv in resp.getheaders():
                hkl = hk.lower()
                if hkl in ("transfer-encoding", "connection", "keep-alive", "content-encoding"):
                    continue
                if is_sse and hkl == "content-length":
                    continue
                self.send_header(hk, hv)
            self.send_header("Connection", "close")
            self.end_headers()

            total = 0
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

            log_line(f"OK {resp.status} POST {self.path} mode={creds['mode']} req={len(body)} resp={total}")
        except Exception as e:
            log_line(f"ERR POST {self.path}: {e}")
            try:
                err_b = json.dumps({"type": "error", "error": {"type": "proxy_error", "message": str(e)}}).encode()
                self.send_response(502)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(err_b)))
                self.send_header("Connection", "close")
                self.end_headers()
                self.wfile.write(err_b)
            except Exception:
                pass
        finally:
            if conn is not None:
                try:
                    conn.close()
                except Exception:
                    pass
        self.close_connection = True


def main():
    srv = ThreadingHTTPServer(("127.0.0.1", 0), ProxyHandler)
    port = srv.server_address[1]
    PORT_FILE.write_text(f"{port}\n")
    log_line(f"LISTEN 127.0.0.1:{port} creds={load_credentials()['mode']}")
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        srv.server_close()


if __name__ == "__main__":
    main()
