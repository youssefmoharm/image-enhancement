import base64
import io
import sys
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import server  # noqa: E402


@pytest.fixture()
def app(tmp_path):
    return server.create_app({"TESTING": True, "DATABASE_PATH": str(tmp_path / "test.db"), "SECRET_KEY": "test"})


@pytest.fixture()
def client(app):
    return app.test_client()


def to_data_url(arr: np.ndarray, fmt: str = "PNG") -> str:
    buf = io.BytesIO()
    Image.fromarray(arr).save(buf, format=fmt)
    return f"data:image/{fmt.lower()};base64," + base64.b64encode(buf.getvalue()).decode()


def from_data_url(url: str) -> np.ndarray:
    raw = base64.b64decode(url.split(",", 1)[1])
    return np.asarray(Image.open(io.BytesIO(raw)).convert("RGB"))


@pytest.fixture()
def low_contrast_rgb():
    rng = np.random.default_rng(0)
    gray = rng.integers(100, 140, size=(64, 64), dtype=np.uint8)
    return np.stack([gray] * 3, axis=-1)
