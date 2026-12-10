import base64

import pytest

from conftest import from_data_url, to_data_url


def test_pages_are_served(client):
    for path in ("/", "/app", "/auth", "/styles.css", "/sample-phantom.png"):
        assert client.get(path).status_code == 200, path


@pytest.mark.parametrize("path", ["/server.py", "/users.json", "/instance/app.db", "/../server.py", "/tests/conftest.py"])
def test_project_files_are_not_exposed(client, path):
    # Regression: the old catch-all route served every file in the folder.
    assert client.get(path).status_code == 404


def test_old_user_dump_endpoint_is_gone(client):
    assert client.post("/users.json", json={"x": {"password": "y"}}).status_code in (404, 405)


@pytest.mark.parametrize("technique", ["histogram", "gaussian", "sharpening", "edge", "complement", "noise", "denoise"])
def test_enhance_every_technique(client, low_contrast_rgb, technique):
    res = client.post("/api/enhance", json={"image": to_data_url(low_contrast_rgb), "enhancement": technique})
    assert res.status_code == 200, res.get_json()
    body = res.get_json()
    assert body["technique"] == technique
    assert from_data_url(body["enhanced_image"]).shape == low_contrast_rgb.shape


def test_enhance_accepts_jpeg(client, low_contrast_rgb):
    res = client.post("/api/enhance", json={"image": to_data_url(low_contrast_rgb, "JPEG"), "enhancement": "histogram"})
    assert res.status_code == 200


@pytest.mark.parametrize(
    "body,fragment",
    [
        ({"enhancement": "histogram"}, "base64 data URL"),
        ({"image": "data:image/png;base64,%%%", "enhancement": "histogram"}, "not valid base64"),
        ({"image": "data:image/png;base64," + base64.b64encode(b"not an image").decode(), "enhancement": "histogram"}, "Could not read"),
        ({"image": "x", "enhancement": "magic"}, "must be one of"),
        ([1, 2], "JSON object"),
    ],
)
def test_enhance_rejects_bad_input(client, body, fragment):
    res = client.post("/api/enhance", json=body)
    assert res.status_code == 400
    assert fragment in res.get_json()["error"]


def test_enhance_rejects_oversized_body(client):
    res = client.post("/api/enhance", json={"image": "A" * 13_000_000, "enhancement": "histogram"})
    assert res.status_code == 413


def _register(client, email="user@example.com", password="correct horse"):
    return client.post("/api/register", json={"email": email, "password": password})


def test_register_login_logout_flow(client, low_contrast_rgb, app):
    assert client.get("/api/me").status_code == 401
    assert _register(client).status_code == 201
    assert client.get("/api/me").get_json()["email"] == "user@example.com"

    client.post("/api/enhance", json={"image": to_data_url(low_contrast_rgb), "enhancement": "edge"})
    me = client.get("/api/me").get_json()
    assert me["enhancement_count"] == 1
    assert me["history"][0]["technique"] == "edge"

    assert client.post("/api/logout").status_code == 200
    assert client.get("/api/me").status_code == 401

    assert client.post("/api/login", json={"email": "USER@example.com", "password": "correct horse"}).status_code == 200
    assert client.get("/api/me").status_code == 200


def test_passwords_are_hashed(client, app):
    _register(client)
    import sqlite3

    row = sqlite3.connect(app.config["DATABASE_PATH"]).execute("SELECT password_hash FROM users").fetchone()
    assert "correct horse" not in row[0]
    assert row[0].startswith(("scrypt:", "pbkdf2:"))


def test_duplicate_email_rejected(client):
    _register(client)
    assert _register(client).status_code == 409


def test_wrong_password(client):
    _register(client)
    res = client.post("/api/login", json={"email": "user@example.com", "password": "nope-nope"})
    assert res.status_code == 401


@pytest.mark.parametrize(
    "body",
    [{"email": "not-an-email", "password": "longenough"}, {"email": "a@b.co", "password": "short"}, {"email": "a@b.co"}],
)
def test_register_validation(client, body):
    assert client.post("/api/register", json=body).status_code == 400


def test_session_cookie_is_httponly(client):
    res = _register(client)
    cookie = res.headers.get("Set-Cookie", "")
    assert "HttpOnly" in cookie


def test_guest_enhancement_is_not_recorded(client, low_contrast_rgb, app):
    client.post("/api/enhance", json={"image": to_data_url(low_contrast_rgb), "enhancement": "edge"})
    import sqlite3

    assert sqlite3.connect(app.config["DATABASE_PATH"]).execute("SELECT COUNT(*) FROM enhancements").fetchone()[0] == 0
