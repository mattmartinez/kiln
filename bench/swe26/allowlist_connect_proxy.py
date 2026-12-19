#!/usr/bin/env python3
"""Minimal localhost-only HTTP CONNECT allowlist proxy for air-gapped cloud-provider benchmarks.

Allows ONLY `CONNECT <host>:443` where `<host>` matches an explicitly allowlisted host
or suffix (e.g. `generativelanguage.googleapis.com`). Every other host (github.com,
google.com, pypi.org, etc.) and every plain HTTP request is rejected with 403 Forbidden.

Uses blocking bidirectional relay threads so large TLS records / multi-MB prompts never
hit BlockingIOError on sendall().
"""
import http.server
import pathlib
import socket
import socketserver
import sys
import threading

ALLOWED = [s.strip().lower() for s in sys.argv[1].split(",") if s.strip()]
PORT_FILE = pathlib.Path(sys.argv[2])
LOG_PATH = pathlib.Path(sys.argv[3]) if len(sys.argv) > 3 else None


def log_line(msg: str) -> None:
    if LOG_PATH:
        with LOG_PATH.open("a", encoding="utf-8") as f:
            f.write(msg + "\n")


def host_allowed(host: str) -> bool:
    h = host.lower().rstrip(".")
    for pat in ALLOWED:
        if pat.startswith("."):
            if h.endswith(pat) and len(h) > len(pat):
                return True
        elif h == pat:
            return True
    return False


def _pump(src: socket.socket, dst: socket.socket) -> None:
    try:
        while True:
            data = src.recv(65536)
            if not data:
                break
            dst.sendall(data)
    except OSError:
        pass
    finally:
        try:
            dst.shutdown(socket.SHUT_WR)
        except OSError:
            pass


class ThreadingHTTPServer(socketserver.ThreadingMixIn, http.server.HTTPServer):
    daemon_threads = True
    allow_reuse_address = True


class ConnectHandler(http.server.BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    # Unbuffered rfile so TLS ClientHello bytes are never swallowed by BufferedReader
    rbufsize = 0

    def log_message(self, fmt, *args):
        pass

    def _forbid(self, detail: str):
        log_line(f"FORBID {self.command} {self.path} ({detail})")
        body = f'{{"error":"forbidden: {detail}"}}\n'.encode("utf-8")
        try:
            self.send_response(403)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Connection", "close")
            self.end_headers()
            self.wfile.write(body)
            self.wfile.flush()
        except OSError:
            pass
        self.close_connection = True

    def do_GET(self):
        self._forbid("plain HTTP disabled")

    def do_POST(self):
        self._forbid("plain HTTP disabled")

    def do_PUT(self):
        self._forbid("plain HTTP disabled")

    def do_DELETE(self):
        self._forbid("plain HTTP disabled")

    def do_CONNECT(self):
        if ":" in self.path:
            host, port_s = self.path.rsplit(":", 1)
            try:
                port = int(port_s)
            except ValueError:
                self._forbid("bad port")
                return
        else:
            host, port = self.path, 443

        if port != 443 or not host_allowed(host):
            self._forbid(f"host/port not allowlisted: {host}:{port}")
            return

        upstream = None
        try:
            upstream = socket.create_connection((host, port), timeout=30)
            upstream.settimeout(600)
            upstream.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        except Exception as e:
            log_line(f"ERR CONNECT {host}:{port}: {e}")
            try:
                self.send_error(502, str(e))
            except OSError:
                pass
            self.close_connection = True
            return

        try:
            client = self.connection
            client.settimeout(600)
            client.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            self.wfile.write(b"HTTP/1.1 200 Connection Established\r\n\r\n")
            self.wfile.flush()
            log_line(f"ALLOW CONNECT {host}:{port}")

            t1 = threading.Thread(target=_pump, args=(client, upstream), daemon=True)
            t2 = threading.Thread(target=_pump, args=(upstream, client), daemon=True)
            t1.start()
            t2.start()
            t1.join()
            t2.join()
        except OSError:
            pass
        finally:
            try:
                upstream.close()
            except OSError:
                pass
        self.close_connection = True


def main():
    srv = ThreadingHTTPServer(("127.0.0.1", 0), ConnectHandler)
    port = srv.server_address[1]
    PORT_FILE.write_text(f"{port}\n", encoding="utf-8")
    log_line(f"LISTEN 127.0.0.1:{port} allow={ALLOWED}")
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        srv.server_close()


if __name__ == "__main__":
    main()
