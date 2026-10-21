import base64
import io
import json
import os
import uuid
import zipfile
import cv2
import math
import ai_agent
from flask import Flask, render_template, request, jsonify, send_file
from werkzeug.utils import secure_filename
from analyzer import analyze_video

app = Flask(__name__)
BASE = os.path.dirname(os.path.abspath(__file__))
UPLOAD_DIR = os.path.join(BASE, "uploads")
os.makedirs(UPLOAD_DIR, exist_ok=True)

ALLOWED = {".mp4", ".mov", ".mkv", ".webm", ".avi", ".m4v"}


@app.get("/")
def index():
    return render_template("index.html")


@app.get("/api/health")
def health():
    return {"ok": True}


@app.get("/favicon.ico")
def favicon():
    return ("", 204)


@app.post("/api/analyze")
def analyze():
    if "video" not in request.files:
        return jsonify({"error": "No video file uploaded (field 'video')."}), 400
    f = request.files["video"]
    if not f.filename:
        return jsonify({"error": "Empty filename."}), 400
    ext = os.path.splitext(f.filename)[1].lower()
    if ext not in ALLOWED:
        return jsonify({"error": f"Unsupported type {ext}. Use mp4/mov/mkv/webm/avi."}), 400
    try:
        threshold = float(request.form.get("threshold", 27.0))
    except ValueError:
        threshold = 27.0
    threshold = min(60.0, max(5.0, threshold))
    name = f"{uuid.uuid4().hex}{ext}"
    path = os.path.join(UPLOAD_DIR, secure_filename(name))
    f.save(path)
    try:
        result = analyze_video(path, threshold=threshold)
        result["filename"] = f.filename
        result["threshold"] = threshold
        return jsonify(result)
    except Exception as e:
        return jsonify({"error": str(e)}), 500
    finally:
        try:
            os.remove(path)
        except OSError:
            pass


def _save_upload(f):
    ext = os.path.splitext(f.filename)[1].lower()
    if ext not in ALLOWED:
        raise ValueError(f"Unsupported type {ext}.")
    name = f"{uuid.uuid4().hex}{ext}"
    path = os.path.join(UPLOAD_DIR, secure_filename(name))
    f.save(path)
    return path


def _aspect_label(w, h):
    if not w or not h:
        return "unknown aspect"
    g = math.gcd(int(w), int(h)) or 1
    return f"{w}x{h} (~{int(w)//g}:{int(h)//g})"


def _extract_scene_frames(path, cuts, offset=0.25):
    """Return list of (filename, jpg_bytes, time, w, h). First frame of each scene."""
    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        raise ValueError("Could not open video file.")
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    duration = (total / fps) if fps and total else float("inf")
    starts = sorted({0.0, *[round(float(c), 2) for c in (cuts or [])]})
    starts = [s for s in starts if s < duration][:1000]
    out = []
    for i, s in enumerate(starts):
        target = min(s + offset, max(0.0, duration - 0.05))
        cap.set(cv2.CAP_PROP_POS_MSEC, target * 1000.0)
        ret, frame = cap.read()
        if not ret:  # retry exact cut time
            cap.set(cv2.CAP_PROP_POS_MSEC, s * 1000.0)
            ret, frame = cap.read()
        if not ret:
            continue
        ok, buf = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 92])
        if not ok:
            continue
        fh, fw = frame.shape[:2]
        out.append((f"scene_{i:04d}_t{target:.2f}s.jpg", bytes(buf), round(target, 2), int(fw), int(fh)))
    cap.release()
    return out


@app.post("/api/export_frames")
def export_frames():
    """Export first frame of each scene. Params: video file, scenes JSON array,
    offset (s, default 0.25 to skip transition), format=zip|json."""
    if "video" not in request.files:
        return jsonify({"error": "No video file uploaded."}), 400
    f = request.files["video"]
    if not f.filename:
        return jsonify({"error": "Empty filename."}), 400
    try:
        cuts = json.loads(request.form.get("scenes", "[]"))
    except Exception:
        return jsonify({"error": "Invalid scenes JSON."}), 400
    try:
        offset = float(request.form.get("offset", 0.25))
    except ValueError:
        offset = 0.25
    offset = min(2.0, max(0.0, offset))
    fmt = (request.form.get("format") or request.args.get("format") or "zip").lower()
    path = _save_upload(f)
    try:
        frames = _extract_scene_frames(path, cuts, offset=offset)
        if not frames:
            return jsonify({"error": "No frames could be extracted."}), 500
        if fmt == "json":
            imgs = []
            for item in frames:
                n, b, t = item[0], item[1], item[2]
                w, h = (item[3], item[4]) if len(item) > 4 else (0, 0)
                imgs.append({"name": n, "time": t, "width": w, "height": h,
                             "aspect": _aspect_label(w, h),
                             "data": "data:image/jpeg;base64," + base64.b64encode(b).decode()})
            return jsonify({"count": len(imgs), "images": imgs})
        buf = io.BytesIO()
        with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
            for item in frames:
                z.writestr(item[0], item[1])
        buf.seek(0)
        base = os.path.splitext(secure_filename(f.filename))[0] or "scenes"
        return send_file(buf, mimetype="application/zip", as_attachment=True,
                         download_name=f"{base}_scene_stills.zip")
    except Exception as e:
        return jsonify({"error": str(e)}), 500
    finally:
        try:
            os.remove(path)
        except OSError:
            pass


@app.get("/api/styles")
def styles():
    return jsonify({"styles": ai_agent.STYLES, "model": ai_agent.DEFAULT_MODEL})


@app.post("/api/analyze_image")
def analyze_image():
    """Stickman agent: one still -> {has_stickman, prompt}.
    Body JSON: {api_key, image (dataURL), style, width, height, model?}"""
    data = request.get_json(silent=True) or {}
    api_key = (data.get("api_key") or "").strip()
    image = (data.get("image") or "").strip()
    style = (data.get("style") or "Anime").strip()[:80] or "Anime"
    model = (data.get("model") or ai_agent.DEFAULT_MODEL).strip()
    if not api_key:
        return jsonify({"error": "Missing OpenRouter API key."}), 400
    if not image.startswith("data:image"):
        return jsonify({"error": "Missing image (dataURL)."}), 400
    w, h = int(data.get("width") or 0), int(data.get("height") or 0)
    aspect = data.get("aspect") or _aspect_label(w, h)
    try:
        retries = int(data.get("retries", 3))
    except (ValueError, TypeError):
        retries = 3
    retries = min(6, max(0, retries))
    try:
        has, prompt, _raw = ai_agent.analyze_image(api_key, image, style=style,
                                                   aspect_label=aspect, model=model,
                                                   retries=retries)
        return jsonify({"has_stickman": has, "prompt": prompt, "style": style,
                        "aspect": aspect, "model": model})
    except ValueError as e:
        return jsonify({"error": str(e)}), 502
    except Exception as e:
        return jsonify({"error": f"Agent failed: {e}"}), 500


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=8000, debug=True)
