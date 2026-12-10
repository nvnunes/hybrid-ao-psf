"""Serve the Visualize frontend and its prediction API as a WSGI application."""

from __future__ import annotations

import argparse
import json
import logging
from configparser import Error as ConfigError
from functools import lru_cache, partial
from pathlib import Path
from socketserver import ThreadingMixIn
from threading import Lock
from time import perf_counter
from urllib.parse import parse_qs
from wsgiref.simple_server import WSGIServer, make_server
from wsgiref.util import FileWrapper

import exposure
from downloads import CalculationDownloads, open_zip
from prediction import Profile

FRONTEND = Path(__file__).resolve().parent.parent / "frontend"
LOGGER = logging.getLogger(__name__)
STATIC = {
    "/": ("index.html", "text/html; charset=utf-8"),
    "/index.html": ("index.html", "text/html; charset=utf-8"),
    "/app.js": ("app.js", "text/javascript; charset=utf-8"),
    "/etc.js": ("etc.js", "text/javascript; charset=utf-8"),
    "/aperture.js": ("aperture.js", "text/javascript; charset=utf-8"),
    "/app.css": ("app.css", "text/css; charset=utf-8"),
    "/config.js": ("config.js", "text/javascript; charset=utf-8"),
}


class LocalServer(ThreadingMixIn, WSGIServer):
    """Keep static assets available during model loading and idle browser connections."""

    daemon_threads = True

    def get_request(self):
        connection, address = super().get_request()
        connection.settimeout(10)
        return connection, address


def create_app(data_root: Path, *, frontend_origin: str | None = None):
    """Discover profile INIs and return a WSGI app that reuses the active model.

    Each ``<system>/<profile>/hybrid.ini`` defines one dataset. Directory names
    are returned as display labels and request IDs. Serve the bundled frontend
    by default. A separate frontend may send API requests from frontend_origin.
    """
    data_root = Path(data_root).resolve(strict=True)
    profiles = {
        tuple(path.relative_to(data_root).parts[:2]): path
        for path in sorted(data_root.glob("*/*/hybrid.ini"))
        if path.is_file()
    }
    if not profiles:
        raise ValueError(
            "Expected at least one <system>/<profile>/hybrid.ini in the data root."
        )
    systems = {}
    for system, profile in profiles:
        systems.setdefault(system, []).append(profile)
    instruments = {}
    try:
        import cubesim
    except ImportError:
        cubesim = None
    if cubesim is not None:
        for system in systems:
            ini = data_root / system / "etc" / "etc.ini"
            if ini.is_file():
                try:
                    instruments[system] = (ini.parent, exposure.instrument_options(ini))
                except (ConfigError, OSError, ValueError):
                    LOGGER.exception("Could not read ETC instrument for %s", system)

    catalog = {"systems": []}
    for system, values in systems.items():
        entry = {"id": system, "profiles": values}
        if system in instruments:
            entry["etc"] = instruments[system][1]
        catalog["systems"].append(entry)
    prediction_lock = Lock()
    exposure_lock = Lock()
    downloads = CalculationDownloads()
    api_paths = (
        "/api/catalog",
        "/api/profile",
        "/api/predict",
        "/api/etc",
        "/api/etc/download",
    )

    @lru_cache(maxsize=1)
    def load_profile(key):
        start = perf_counter()
        profile = Profile.load(profiles[key])
        LOGGER.info("Loaded %s / %s in %.2f s", *key, perf_counter() - start)
        return profile

    def configure_etc(system, scale, disperser, atmosphere):
        root, _ = instruments[system]
        etc = cubesim.Etc(root)
        etc.configure(scale=scale, disperser=disperser, atmosphere=atmosphere)
        return etc

    cached_etc = lru_cache(maxsize=4)(configure_etc)

    def new_etc(system, scale, disperser, atmosphere):
        if hasattr(cubesim.Etc, "new"):
            return cached_etc(system, scale, disperser, atmosphere).new()
        return configure_etc(system, scale, disperser, atmosphere)

    def app(environ, start_response):
        path = environ["PATH_INFO"]
        method = environ["REQUEST_METHOD"]
        headers = []
        origin = environ.get("HTTP_ORIGIN")
        if path.startswith("/api/") and frontend_origin:
            headers.append(("Vary", "Origin"))
            if origin == frontend_origin:
                headers.extend(
                    [
                        ("Access-Control-Allow-Origin", frontend_origin),
                        ("Access-Control-Allow-Methods", "GET, POST, OPTIONS"),
                        ("Access-Control-Allow-Headers", "Content-Type"),
                    ]
                )

        def send(status, body=b"", content_type="application/json; charset=utf-8"):
            start_response(
                status,
                [
                    ("Content-Type", content_type),
                    ("Content-Length", str(len(body))),
                    ("Cache-Control", "no-store"),
                    *headers,
                ],
            )
            return [body]

        def data(value, status="200 OK"):
            return send(status, json.dumps(value, allow_nan=False).encode())

        def error(message, status):
            return data({"error": message}, status)

        if method == "OPTIONS" and path in api_paths:
            return send("204 No Content")
        if method == "GET" and path in STATIC:
            filename, content_type = STATIC[path]
            return send("200 OK", (FRONTEND / filename).read_bytes(), content_type)
        if method == "GET" and path == "/api/catalog":
            return data(catalog)
        if method == "GET" and path == "/api/etc/download":
            query = parse_qs(environ["QUERY_STRING"])
            products = downloads.get(query.get("calculation", [""])[0])
            if products is None:
                return error(
                    "Download expired. Select Calculate to enable a new download.",
                    "404 Not Found",
                )
            if query.get("check") == ["1"]:
                return data({"available": True})
            try:
                stream, size = open_zip(*products)
            except (OSError, ValueError):
                LOGGER.exception("Could not package the ETC calculation")
                return error(
                    "Could not prepare the data cube download.",
                    "500 Internal Server Error",
                )
            try:
                start_response(
                    "200 OK",
                    [
                        ("Content-Type", "application/zip"),
                        ("Content-Length", str(size)),
                        (
                            "Content-Disposition",
                            'attachment; filename="ifu-data-cube.zip"',
                        ),
                        ("Cache-Control", "no-store"),
                        *headers,
                    ],
                )
                return FileWrapper(stream, blksize=65536)
            except BaseException:
                stream.close()
                raise
        if (method, path) == ("GET", "/api/profile"):
            query = parse_qs(environ["QUERY_STRING"])
            selection = {
                key: query.get(key, [None])[0] for key in ("system", "profile")
            }
        elif method == "POST" and path in ("/api/predict", "/api/etc"):
            try:
                length = int(environ.get("CONTENT_LENGTH") or 0)
                if not 0 < length <= 8192:
                    raise ValueError("Request body must contain at most 8192 bytes.")
                selection = json.loads(environ["wsgi.input"].read(length))
                if not isinstance(selection, dict):
                    raise TypeError("Request body must be a JSON object.")
            except (ValueError, TypeError) as exc:
                return error(str(exc), "400 Bad Request")
        else:
            return error("Route not found.", "404 Not Found")

        key = (selection.get("system"), selection.get("profile"))
        if not all(isinstance(value, str) for value in key) or key not in profiles:
            return error("Unknown system or profile.", "404 Not Found")
        if path == "/api/etc":
            if key[0] not in instruments:
                return error("ETC is unavailable for this system.", "404 Not Found")
            try:
                with exposure_lock:
                    with prediction_lock:
                        science = load_profile(key).simulate(selection)
                    _, options = instruments[key[0]]
                    return data(
                        exposure.calculate(
                            cubesim,
                            partial(new_etc, key[0]),
                            options,
                            selection,
                            science,
                            remember=downloads.remember,
                        )
                    )
            except (ValueError, TypeError, OverflowError) as exc:
                return error(str(exc), "400 Bad Request")
            except (OSError, ArithmeticError):
                LOGGER.exception("ETC failed for %s / %s", *key)
                return error("ETC calculation failed.", "500 Internal Server Error")

        with prediction_lock:
            try:
                profile = load_profile(key)
            except (OSError, ValueError, TypeError):
                LOGGER.exception("Could not load %s / %s", *key)
                return error(
                    "Could not load this prediction profile.", "503 Service Unavailable"
                )
            if method == "GET":
                return data(profile.coverage)
            try:
                return data(profile.predict(selection))
            except (ValueError, TypeError) as exc:
                return error(str(exc), "400 Bad Request")
            except (OSError, ArithmeticError):
                LOGGER.exception("Prediction failed for %s / %s", *key)
                return error("Prediction failed.", "500 Internal Server Error")

    return app


def main():
    """Serve one local Visualize worker with an optional cross-origin frontend."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--frontend-origin")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO)
    app = create_app(args.data_root, frontend_origin=args.frontend_origin)
    with make_server(args.host, args.port, app, server_class=LocalServer) as server:
        print(
            f"Visualize is listening on http://{args.host}:{server.server_port}/",
            flush=True,
        )
        server.serve_forever()


if __name__ == "__main__":
    main()
