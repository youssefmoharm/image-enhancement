# Medical Image Enhancer

[![CI](https://github.com/youssefmoharm/image-enhancement/actions/workflows/ci.yml/badge.svg)](https://github.com/youssefmoharm/image-enhancement/actions/workflows/ci.yml)

**Live demo:** _added after the first production deployment_

A web application that applies classic image-processing techniques to medical images (X-rays, scans, microscopy) to make structures easier to see. Upload an image, or use the built-in synthetic sample scan, pick a technique, compare before and after, and download the result as PNG, JPG or WebP. Processing runs on the server with **OpenCV**; optional accounts keep a history of the techniques you have used.

> Educational project. Enhanced images are not intended for clinical diagnosis.

## Problem and solution

Medical images are often low-contrast or noisy, which hides detail. Simple, well-understood operations such as histogram equalization, sharpening and median filtering can reveal that detail without a trained model. This app makes those operations available in a browser and shows their effect side by side.

## Techniques

| Option | What it does | OpenCV call |
|---|---|---|
| Histogram Equalization | Spreads intensities across the full range; equalizes luminance only so colour is preserved | `cv2.equalizeHist` on the Y channel |
| Gaussian Blur | Smooths fine noise (5×5 kernel) | `cv2.GaussianBlur` |
| Sharpening | Emphasises edges with a Laplacian-style kernel | `cv2.filter2D` |
| Edge Detection | Outlines structures | `cv2.Canny(100, 200)` |
| Complement | Inverts intensities (common for reading X-rays) | `255 - image` |
| Salt and Pepper Noise | Adds impulse noise, to demonstrate denoising | NumPy |
| Denoise | Removes impulse noise with a 3×3 median filter | `cv2.medianBlur` |

Every technique has a unit test that checks it does what its name says (for example, equalization must widen the intensity range, and denoise must recover a noisy flat image).

## Architecture

```mermaid
flowchart LR
  B[Browser<br/>public/index.html, auth.html] -- "POST /api/enhance (base64 image)" --> F[Flask app<br/>server.py]
  F --> CV[OpenCV + NumPy<br/>technique functions]
  F -- "signed HTTP-only session cookie" --> B
  F --> DB[(SQLite<br/>users, enhancements)]
```

- **Pages and assets** live in `public/`. Only files in that folder are served.
- **Accounts** are optional. Passwords are hashed with Werkzeug (scrypt); the session is a signed, HTTP-only cookie.
- **Storage** is SQLite (`DATABASE_PATH`). Guests can use every feature; only signed-in users get a history.

## Security fixes in this version

The first version kept accounts in a `users.json` file that the server returned in full at `GET /users.json` (plaintext passwords included), let anyone overwrite it with `POST /users.json`, and served every file in the project folder, including the source code. Login was checked in the browser. All of that is gone: credentials are verified server-side, passwords are hashed, and tests assert that `/users.json`, `/server.py` and the database are not reachable.

The previous UI also simulated the techniques with canvas tricks (for example, "edge detection" was a brightness threshold). It now calls the real OpenCV implementations.

## Run locally

```bash
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
export SECRET_KEY=$(python -c "import secrets; print(secrets.token_hex(32))")
python server.py                                     # http://127.0.0.1:5000
```

### Configuration

| Variable | Default | Purpose |
|---|---|---|
| `SECRET_KEY` | random per process | Signs session cookies. Set it in production or sessions reset on every restart |
| `SESSION_COOKIE_SECURE` | `false` | Set `true` when served over HTTPS |
| `DATABASE_PATH` | `instance/app.db` (`/tmp/...` on Vercel) | SQLite file |
| `PORT`, `HOST`, `DEBUG` | `5000`, `127.0.0.1`, `false` | Local server |

## Tests

```bash
pip install -r requirements-dev.txt
pytest -q
```

37 tests cover each technique's behaviour, every API endpoint, input validation (bad base64, non-images, unknown techniques, oversized uploads), the register/login/logout flow, password hashing, and the closed file-exposure holes. CI runs them on Python 3.11 to 3.13, then builds the Docker image and smoke-tests it.

## API

| Method | Path | Body | Result |
|---|---|---|---|
| `POST` | `/api/enhance` | `{"image": "data:image/png;base64,...", "enhancement": "histogram"}` | `{"enhanced_image": "data:image/png;base64,...", "technique", "width", "height"}` |
| `POST` | `/api/register` | `{"email", "password"}` (8+ characters) | `201`, signs you in |
| `POST` | `/api/login` | `{"email", "password"}` | `200` or `401` |
| `POST` | `/api/logout` | | `200` |
| `GET` | `/api/me` | | email, count, last 50 enhancements; `401` for guests |
| `GET` | `/api/health` | | `{"status": "healthy"}` |

Errors are JSON: `{"error": "..."}` with status `400`, `401`, `409` or `413` (images over 8 MB).

## Deployment

- **Vercel:** import the repo (Flask preset). Set `SECRET_KEY` and `SESSION_COOKIE_SECURE=true`. Vercel's filesystem is temporary, so accounts reset when the function restarts; the enhancement features are unaffected.
- **Docker** (persistent accounts):

  ```bash
  docker build -t image-enhancement .
  docker run -p 5000:5000 -e SECRET_KEY=change-me -v enhancer-data:/data image-enhancement
  ```

## Tech stack

Python, Flask 3, OpenCV, NumPy, Pillow, SQLite, vanilla HTML/CSS/JS, pytest, Ruff, Docker, GitHub Actions.
