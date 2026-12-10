"""Medical image enhancement web app.

Serves the two HTML pages and a small JSON API:

POST /api/enhance          apply one OpenCV technique to an uploaded image
POST /api/register         create an account (password is hashed server-side)
POST /api/login            start a session (signed, HTTP-only cookie)
POST /api/logout           end the session
GET  /api/me               current user and their enhancement history
GET  /api/health           liveness probe

Only files inside public/ are served. Nothing else in the project folder
(source code, the database) is reachable over HTTP.
"""
from __future__ import annotations

import base64
import binascii
import io
import logging
import os
import re
import secrets
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable, Dict

import cv2
import numpy as np
from flask import Flask, g, jsonify, request, send_from_directory, session
from PIL import Image, UnidentifiedImageError
from werkzeug.exceptions import HTTPException
from werkzeug.security import check_password_hash, generate_password_hash

BASE_DIR = Path(__file__).resolve().parent
PUBLIC_DIR = BASE_DIR / "public"

logging.basicConfig(level=os.getenv("LOG_LEVEL", "INFO"))
logger = logging.getLogger("image-enhancement")

MAX_UPLOAD_BYTES = 8 * 1024 * 1024  # decoded image size limit
MAX_PIXELS = 4096 * 4096
EMAIL_RE = re.compile(r"^[^@\s]+@[^@\s]+\.[^@\s]+$")
MIN_PASSWORD_LENGTH = 8


def _default_db_path() -> str:
    # Serverless hosts (Vercel) only allow writes under /tmp.
    if os.getenv("VERCEL"):
        return "/tmp/image-enhancement.db"
    return str(BASE_DIR / "instance" / "app.db")


def create_app(config: Dict | None = None) -> Flask:
    app = Flask(__name__, static_folder=None)
    secret = os.getenv("SECRET_KEY")
    if not secret:
        logger.warning("SECRET_KEY is not set; using a random key (sessions reset on restart).")
        secret = secrets.token_hex(32)
    app.config.update(
        SECRET_KEY=secret,
        DATABASE_PATH=os.getenv("DATABASE_PATH", _default_db_path()),
        # base64 inflates by ~4/3, plus JSON overhead
        MAX_CONTENT_LENGTH=int(MAX_UPLOAD_BYTES * 1.4) + 4096,
        SESSION_COOKIE_HTTPONLY=True,
        SESSION_COOKIE_SAMESITE="Lax",
        SESSION_COOKIE_SECURE=os.getenv("SESSION_COOKIE_SECURE", "false").lower() == "true",
    )
    if config:
        app.config.update(config)

    register_routes(app)
    app.teardown_appcontext(_close_db)
    with app.app_context():
        init_db()
    return app


# --------------------------------------------------------------------------- #
# Database
# --------------------------------------------------------------------------- #
SCHEMA = """
CREATE TABLE IF NOT EXISTS users (
    id            INTEGER PRIMARY KEY AUTOINCREMENT,
    email         TEXT    NOT NULL UNIQUE COLLATE NOCASE,
    password_hash TEXT    NOT NULL,
    created_at    TEXT    NOT NULL
);
CREATE TABLE IF NOT EXISTS enhancements (
    id         INTEGER PRIMARY KEY AUTOINCREMENT,
    user_id    INTEGER NOT NULL REFERENCES users(id) ON DELETE CASCADE,
    technique  TEXT    NOT NULL,
    created_at TEXT    NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_enhancements_user ON enhancements(user_id);
"""


def get_db() -> sqlite3.Connection:
    from flask import current_app

    if "db" not in g:
        path = current_app.config["DATABASE_PATH"]
        if path != ":memory:":
            Path(path).parent.mkdir(parents=True, exist_ok=True)
        g.db = sqlite3.connect(path)
        g.db.row_factory = sqlite3.Row
        g.db.execute("PRAGMA foreign_keys = ON")
    return g.db


def _close_db(_exc=None):
    db = g.pop("db", None)
    if db is not None:
        db.close()


def init_db() -> None:
    db = get_db()
    db.executescript(SCHEMA)
    db.commit()


def _now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")


# --------------------------------------------------------------------------- #
# Image processing
# --------------------------------------------------------------------------- #
def histogram_equalization(rgb: np.ndarray) -> np.ndarray:
    """Equalize luminance only, so colours are preserved."""
    yuv = cv2.cvtColor(rgb, cv2.COLOR_RGB2YUV)
    yuv[:, :, 0] = cv2.equalizeHist(yuv[:, :, 0])
    return cv2.cvtColor(yuv, cv2.COLOR_YUV2RGB)


def gaussian_blur(rgb: np.ndarray) -> np.ndarray:
    return cv2.GaussianBlur(rgb, (5, 5), 0)


def sharpen(rgb: np.ndarray) -> np.ndarray:
    kernel = np.array([[0, -1, 0], [-1, 5, -1], [0, -1, 0]], dtype=np.float32)
    return cv2.filter2D(rgb, -1, kernel)


def edge_detection(rgb: np.ndarray) -> np.ndarray:
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    edges = cv2.Canny(gray, 100, 200)
    return cv2.cvtColor(edges, cv2.COLOR_GRAY2RGB)


def complement(rgb: np.ndarray) -> np.ndarray:
    return 255 - rgb


def salt_and_pepper(rgb: np.ndarray, amount: float = 0.05, seed: int | None = None) -> np.ndarray:
    """Add salt-and-pepper noise (useful for testing the denoise filter)."""
    rng = np.random.default_rng(seed)
    out = rgb.copy()
    mask = rng.random(rgb.shape[:2])
    out[mask < amount / 2] = 0
    out[mask > 1 - amount / 2] = 255
    return out


def denoise(rgb: np.ndarray) -> np.ndarray:
    """Median filter: the standard fix for salt-and-pepper noise."""
    return cv2.medianBlur(rgb, 3)


TECHNIQUES: Dict[str, Callable[[np.ndarray], np.ndarray]] = {
    "histogram": histogram_equalization,
    "gaussian": gaussian_blur,
    "sharpening": sharpen,
    "edge": edge_detection,
    "complement": complement,
    "noise": salt_and_pepper,
    "denoise": denoise,
}


class BadRequest(ValueError):
    pass


def decode_image(data_url: str) -> np.ndarray:
    if not isinstance(data_url, str) or not data_url:
        raise BadRequest("'image' must be a base64 data URL")
    payload = data_url.split(",", 1)[1] if data_url.startswith("data:") else data_url
    try:
        raw = base64.b64decode(payload, validate=True)
    except (binascii.Error, ValueError):
        raise BadRequest("'image' is not valid base64") from None
    if len(raw) > MAX_UPLOAD_BYTES:
        raise BadRequest(f"Image is larger than {MAX_UPLOAD_BYTES // (1024 * 1024)} MB")
    try:
        Image.MAX_IMAGE_PIXELS = MAX_PIXELS
        with Image.open(io.BytesIO(raw)) as img:
            img.load()
            rgb = img.convert("RGB")
    except (UnidentifiedImageError, Image.DecompressionBombError, OSError):
        raise BadRequest("Could not read the image. Use PNG, JPEG, BMP or WebP.") from None
    return np.asarray(rgb, dtype=np.uint8)


def encode_png(rgb: np.ndarray) -> str:
    buf = io.BytesIO()
    Image.fromarray(rgb).save(buf, format="PNG", optimize=True)
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()


# --------------------------------------------------------------------------- #
# Routes
# --------------------------------------------------------------------------- #
def _error(message: str, status: int):
    return jsonify({"error": message}), status


def _current_user():
    uid = session.get("user_id")
    if uid is None:
        return None
    return get_db().execute("SELECT id, email, created_at FROM users WHERE id = ?", (uid,)).fetchone()


def _json_body() -> dict:
    body = request.get_json(silent=True)
    if not isinstance(body, dict):
        raise BadRequest("Send a JSON object with Content-Type: application/json")
    return body


def _credentials(body: dict) -> tuple[str, str]:
    email = body.get("email")
    password = body.get("password")
    if not isinstance(email, str) or not EMAIL_RE.match(email.strip()) or len(email) > 254:
        raise BadRequest("Enter a valid email address")
    if not isinstance(password, str) or not password:
        raise BadRequest("Enter a password")
    return email.strip().lower(), password


def register_routes(app: Flask) -> None:
    @app.get("/")
    def home():
        return send_from_directory(PUBLIC_DIR, "index.html")

    @app.get("/app")
    def app_page():
        return send_from_directory(PUBLIC_DIR, "index.html")

    @app.get("/auth")
    def auth_page():
        return send_from_directory(PUBLIC_DIR, "auth.html")

    @app.get("/<path:filename>")
    def public_file(filename: str):
        # Only files inside public/ are reachable; send_from_directory blocks "../".
        return send_from_directory(PUBLIC_DIR, filename)

    @app.get("/api/health")
    def health():
        return jsonify({"status": "healthy", "techniques": sorted(TECHNIQUES)})

    @app.post("/api/enhance")
    def enhance():
        body = _json_body()
        technique = body.get("enhancement")
        if technique not in TECHNIQUES:
            raise BadRequest(f"'enhancement' must be one of: {', '.join(TECHNIQUES)}")
        rgb = decode_image(body.get("image"))
        result = TECHNIQUES[technique](rgb)

        user = _current_user()
        if user is not None:
            db = get_db()
            db.execute(
                "INSERT INTO enhancements (user_id, technique, created_at) VALUES (?, ?, ?)",
                (user["id"], technique, _now()),
            )
            db.commit()

        return jsonify({"enhanced_image": encode_png(result), "technique": technique,
                        "width": int(result.shape[1]), "height": int(result.shape[0])})

    @app.post("/api/register")
    def register():
        email, password = _credentials(_json_body())
        if len(password) < MIN_PASSWORD_LENGTH:
            raise BadRequest(f"Password must be at least {MIN_PASSWORD_LENGTH} characters")
        db = get_db()
        try:
            cur = db.execute(
                "INSERT INTO users (email, password_hash, created_at) VALUES (?, ?, ?)",
                (email, generate_password_hash(password), _now()),
            )
            db.commit()
        except sqlite3.IntegrityError:
            return _error("An account with this email already exists", 409)
        session.clear()
        session["user_id"] = cur.lastrowid
        return jsonify({"email": email}), 201

    @app.post("/api/login")
    def login():
        email, password = _credentials(_json_body())
        row = get_db().execute("SELECT id, password_hash FROM users WHERE email = ?", (email,)).fetchone()
        if row is None or not check_password_hash(row["password_hash"], password):
            return _error("Invalid email or password", 401)
        session.clear()
        session["user_id"] = row["id"]
        return jsonify({"email": email})

    @app.post("/api/logout")
    def logout():
        session.clear()
        return jsonify({"ok": True})

    @app.get("/api/me")
    def me():
        user = _current_user()
        if user is None:
            return _error("Not signed in", 401)
        rows = get_db().execute(
            "SELECT technique, created_at FROM enhancements WHERE user_id = ? ORDER BY id DESC LIMIT 50",
            (user["id"],),
        ).fetchall()
        total = get_db().execute(
            "SELECT COUNT(*) FROM enhancements WHERE user_id = ?", (user["id"],)
        ).fetchone()[0]
        return jsonify({
            "email": user["email"],
            "member_since": user["created_at"],
            "enhancement_count": total,
            "history": [dict(r) for r in rows],
        })

    @app.errorhandler(BadRequest)
    def handle_bad_request(exc: BadRequest):
        return _error(str(exc), 400)

    @app.errorhandler(HTTPException)
    def handle_http(exc: HTTPException):
        if request.path.startswith("/api/"):
            return _error(exc.description or exc.name, exc.code or 500)
        return exc

    @app.errorhandler(Exception)
    def handle_unexpected(exc: Exception):
        logger.exception("Unhandled error on %s", request.path)
        return _error("Internal server error", 500)

    @app.after_request
    def headers(resp):
        resp.headers.setdefault("X-Content-Type-Options", "nosniff")
        resp.headers.setdefault("Referrer-Policy", "strict-origin-when-cross-origin")
        resp.headers.setdefault("X-Frame-Options", "DENY")
        return resp


app = create_app()

if __name__ == "__main__":
    app.run(
        host=os.getenv("HOST", "127.0.0.1"),
        port=int(os.getenv("PORT", "5000")),
        debug=os.getenv("DEBUG", "false").lower() == "true",
    )
