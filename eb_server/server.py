"""Standalone HTTP server for EmbodiedBench (EB-Manipulation).

Architecture:
- Uses stdlib ThreadingHTTPServer (zero external HTTP framework dependencies; works on
  Python 3.9 in WSL2 embench_man and Python 3.15 on macOS).
- All simulator operations (reset, step, evaluate, close) are serialized through a
  single-thread dispatcher so CoppeliaSim/PyRep/Qt runs strictly on one owner thread
  (the main thread when started via CLI).
- Avoids CoppeliaSim 4.1.0 + PyRep QApplication signal 11 segfault on process exit via
  optional os._exit(0) after flushing HTTP responses.
"""
from __future__ import annotations

import argparse
import concurrent.futures
import json
import os
import queue
import signal
import socketserver
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any, Callable, Dict, Optional, Tuple

from .backend import EbBackend, MockEbBackend, RealEbManBackend
from .protocol import DEFAULT_RESOLUTION, EbProtocolError
from .session import EbSessionManager


class SingleThreadDispatcher:
    """Executes callables strictly on the thread that runs `serve_forever()`."""

    def __init__(self) -> None:
        self._queue: "queue.Queue[Optional[Tuple[Callable[[], Any], concurrent.futures.Future[Any]]]]" = (
            queue.Queue()
        )
        self._stopped = threading.Event()

    def submit(self, fn: Callable[[], Any]) -> Any:
        if self._stopped.is_set():
            raise EbProtocolError("SERVER_SHUTTING_DOWN", "EB server is shutting down.", status_code=503)
        fut: concurrent.futures.Future[Any] = concurrent.futures.Future()
        self._queue.put((fn, fut))
        return fut.result()

    def stop(self) -> None:
        if not self._stopped.is_set():
            self._stopped.set()
            self._queue.put(None)

    def serve_forever(self) -> None:
        while True:
            item = self._queue.get()
            if item is None:
                break
            fn, fut = item
            if fut.set_running_or_notify_cancel():
                try:
                    fut.set_result(fn())
                except BaseException as exc:  # noqa: BLE001
                    fut.set_exception(exc)


class _InlineDispatcher:
    """Lock-serialized dispatcher for in-process unit tests using MockEbBackend."""

    def __init__(self) -> None:
        self._lock = threading.Lock()

    def submit(self, fn: Callable[[], Any]) -> Any:
        with self._lock:
            return fn()

    def stop(self) -> None:
        return None


def create_http_server(
    session: EbSessionManager,
    *,
    host: str = "127.0.0.1",
    port: int = 8100,
    token: Optional[str] = None,
    dispatcher: Any = None,
    on_shutdown_requested: Optional[Callable[[], None]] = None,
) -> ThreadingHTTPServer:
    """Build a ThreadingHTTPServer exposing /health, /reset, /step, /evaluate, /close."""
    exec_dispatcher = dispatcher or _InlineDispatcher()
    auth_token = token.strip() if isinstance(token, str) and token.strip() else None

    class EbRequestHandler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            if os.environ.get("EB_SERVER_VERBOSE") == "1":
                super().log_message(format, *args)

        def _send_json(self, status: int, payload: Dict[str, Any]) -> None:
            body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Connection", "close")
            self.end_headers()
            self.wfile.write(body)

        def _send_error(self, status: int, code: str, message: str) -> None:
            self._send_json(status, {"error": {"code": code, "message": message}})

        def _check_auth(self) -> bool:
            if not auth_token:
                return True
            header = self.headers.get("Authorization", "")
            if header == f"Bearer {auth_token}":
                return True
            self._send_error(401, "UNAUTHORIZED", "Missing or invalid Bearer token.")
            return False

        def _read_json_body(self) -> Dict[str, Any]:
            raw_len = self.headers.get("Content-Length")
            if not raw_len:
                return {}
            try:
                length = int(raw_len)
            except ValueError as exc:
                raise EbProtocolError("INVALID_CONTENT_LENGTH", "Invalid Content-Length header.") from exc
            if length < 0 or length > 10 * 1024 * 1024:
                raise EbProtocolError("PAYLOAD_TOO_LARGE", "Request body exceeds size limit.", status_code=413)
            if length == 0:
                return {}
            raw = self.rfile.read(length)
            try:
                parsed = json.loads(raw.decode("utf-8"))
            except Exception as exc:
                raise EbProtocolError("INVALID_JSON", f"Malformed JSON body: {exc}") from exc
            if not isinstance(parsed, dict):
                raise EbProtocolError("INVALID_JSON", "JSON request body must be an object.")
            return parsed

        def _route_path(self) -> str:
            return self.path.split("?", 1)[0]

        def do_GET(self) -> None:  # noqa: N802
            if not self._check_auth():
                return
            path = self._route_path()
            if path == "/health":
                try:
                    data = exec_dispatcher.submit(session.health)
                    self._send_json(200, data)
                except EbProtocolError as err:
                    self._send_error(err.status_code, err.code, err.message)
                except Exception as exc:  # noqa: BLE001
                    self._send_error(500, "INTERNAL_ERROR", str(exc))
                return
            self._send_error(404, "NOT_FOUND", f"Unknown endpoint: GET {path}")

        def do_POST(self) -> None:  # noqa: N802
            if not self._check_auth():
                return
            path = self._route_path()
            try:
                body = self._read_json_body()
                if path == "/reset":
                    data = exec_dispatcher.submit(
                        lambda: session.reset(
                            eval_set=body.get("evalSet", "base"),
                            episode_index=body.get("episodeIndex", 0),
                            resolution=body.get("resolution", DEFAULT_RESOLUTION),
                            detection_box=body.get("detectionBox", True),
                            multiview=body.get("multiview", False),
                        )
                    )
                    self._send_json(200, data)
                    return

                if path == "/step":
                    if "episodeId" not in body:
                        raise EbProtocolError("MISSING_EPISODE_ID", "Request body must include 'episodeId'.")
                    if "action" not in body:
                        raise EbProtocolError("MISSING_ACTION", "Request body must include 'action'.")
                    data = exec_dispatcher.submit(
                        lambda: session.step(
                            episode_id=body["episodeId"],
                            action=body["action"],
                        )
                    )
                    self._send_json(200, data)
                    return

                if path == "/evaluate":
                    if "episodeId" not in body or not isinstance(body["episodeId"], str) or not body["episodeId"].strip():
                        raise EbProtocolError(
                            "MISSING_EPISODE_ID",
                            "Request body must include a non-empty 'episodeId'.",
                        )
                    data = exec_dispatcher.submit(
                        lambda: session.evaluate(episode_id=body["episodeId"])
                    )
                    self._send_json(200, data)
                    return

                if path == "/close":
                    shutdown = bool(body.get("shutdown", False))
                    data = exec_dispatcher.submit(
                        lambda: session.close(shutdown_backend=shutdown)
                    )
                    self._send_json(200, data)
                    if shutdown and on_shutdown_requested is not None:
                        threading.Thread(target=on_shutdown_requested, daemon=True).start()
                    return

                self._send_error(404, "NOT_FOUND", f"Unknown endpoint: POST {path}")
            except EbProtocolError as err:
                self._send_error(err.status_code, err.code, err.message)
            except Exception as exc:  # noqa: BLE001
                self._send_error(500, "INTERNAL_ERROR", str(exc))

    class _EbThreadingHTTPServer(ThreadingHTTPServer):
        allow_reuse_address = True

        def server_bind(self) -> None:
            # Skip socket.getfqdn() reverse-DNS lookup in HTTPServer.server_bind,
            # which can stall for 30s+ on macOS or isolated networks.
            socketserver.TCPServer.server_bind(self)
            bound_host, bound_port = self.server_address[:2]
            self.server_name = str(bound_host)
            self.server_port = int(bound_port)

    return _EbThreadingHTTPServer((host, port), EbRequestHandler)


def main(argv: Optional[list[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="RUA EmbodiedBench (EB-Manipulation) HTTP server")
    parser.add_argument("--host", default=os.environ.get("EB_SERVER_HOST", "0.0.0.0"))
    parser.add_argument("--port", type=int, default=int(os.environ.get("EB_SERVER_PORT", "8100")))
    parser.add_argument("--backend", choices=("real", "mock"), default="real")
    parser.add_argument("--eval-set", default="base")
    parser.add_argument("--resolution", type=int, default=DEFAULT_RESOLUTION)
    parser.add_argument("--no-detection-box", action="store_true")
    parser.add_argument("--eb-root", default=os.environ.get("EMBODIEDBENCH_ROOT"))
    parser.add_argument("--token", default=os.environ.get("RUA_EB_TOKEN"))
    parser.add_argument(
        "--safe-exit",
        action="store_true",
        default=None,
        help="Use os._exit(0) on shutdown to avoid CoppeliaSim Qt destructor SIGSEGV (default for real backend).",
    )
    args = parser.parse_args(argv)

    use_safe_exit = (args.backend == "real") if args.safe_exit is None else bool(args.safe_exit)

    # Create backend on the MAIN THREAD so PyRep/CoppeliaSim/Qt owns the main thread.
    backend: EbBackend
    if args.backend == "mock":
        backend = MockEbBackend()
    else:
        backend = RealEbManBackend(
            initial_eval_set=args.eval_set,
            resolution=args.resolution,
            detection_box=not args.no_detection_box,
            eb_root=args.eb_root,
        )

    session = EbSessionManager(backend)
    dispatcher = SingleThreadDispatcher()

    def request_shutdown() -> None:
        dispatcher.stop()

    httpd = create_http_server(
        session,
        host=args.host,
        port=args.port,
        token=args.token,
        dispatcher=dispatcher,
        on_shutdown_requested=request_shutdown,
    )

    def _handle_signal(_signum: int, _frame: Any) -> None:
        dispatcher.stop()

    signal.signal(signal.SIGINT, _handle_signal)
    signal.signal(signal.SIGTERM, _handle_signal)

    http_thread = threading.Thread(target=httpd.serve_forever, name="eb-http", daemon=True)
    http_thread.start()
    print(
        f"[eb_server] listening on http://{args.host}:{args.port} "
        f"(backend={args.backend}, eval_set={args.eval_set}, resolution={args.resolution})",
        flush=True,
    )

    try:
        dispatcher.serve_forever()
    finally:
        httpd.shutdown()
        httpd.server_close()
        if use_safe_exit:
            os._exit(0)
        session.close(shutdown_backend=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
