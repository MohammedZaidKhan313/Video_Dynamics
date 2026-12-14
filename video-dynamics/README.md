# Video Dynamics

A local Flask + OpenCV web application for analyzing video motion energy ("dynamicness"), detecting scene cuts, exporting per-scene still frames, and optionally converting stickman storyboard frames into styled AI image-generation prompts via OpenRouter.

---

## Features

- **Instant Video Playback & Synced Motion Graph**
  - Pick any local video (`.mp4`, `.mov`, `.mkv`, `.webm`, `.avi`, `.m4v`) to play immediately in the top video player while the backend computes its motion profile.
  - Plots a `0–100` **Dynamicness** curve over time with **orange triangles** marking detected scene cuts and a **red playhead** synced to video playback.
  - **Click anywhere on the graph to seek** to that timestamp.
  - Supports **Follow playhead** scrolling windows (`30s`, `60s follow`, `2 min`, `5 min`) or **Full video** view.

- **Motion Energy & Scene Cut Detection**
  - Samples frames at `5 fps`, downscales to `160px` width, applies grayscale + `5×5` Gaussian blur, and measures frame-to-frame absolute differences normalized via 5th–95th percentile scaling and a 3-point moving average.
  - Detects scene cuts using **PySceneDetect** (`ContentDetector`) with configurable cut sensitivity (`5`–`60`, default `27`), and automatically falls back to statistical motion-peak detection (`mean + 1.8 × std`) if PySceneDetect is unavailable.
  - Re-run scene detection on the loaded video anytime with a different sensitivity threshold.

- **Scene Stills Extraction**
  - Captures the first frame of every detected scene (including `t = 0.0s`) with a configurable post-cut frame offset (`0`–`2.0s`, default `0.25s`, to skip fade/dissolve transitions).
  - Export all stills as a downloadable **ZIP** (`<video>_scene_stills.zip`) or write them directly to a local folder in supported browsers (Chrome / Edge via `showDirectoryPicker`).

- **Stickman Storyboard AI Agent (Optional)**
  - Sends extracted scene stills sequentially (concurrency = `1`, configurable delay `0–30s`, default `4s`) to **OpenRouter** (`nvidia/nemotron-3-nano-omni-30b-a3b-reasoning:free` by default) with automatic exponential backoff retries.
  - Detects whether each still contains a stickman figure (line/circle humanoid).
  - Frames **with a stickman** are converted into `.txt` text-to-image prompts in your chosen art style while preserving the scene's composition, pose, background, and exact source aspect ratio.
  - Frames **without a stickman** (or failed requests) are kept as `.jpg` images.
  - Bundles everything client-side with **JSZip** into `<video>_ai_stills.zip` along with `_AI_REPORT.txt`, and provides a **Retry failed** action that preserves already-completed frames.
  - Built-in styles: `Anime`, `Watercolor`, `Cyberpunk Neon`, `Pixel Art`, `Oil Painting`, `Comic / Manga Ink`, `3D Render (Pixar-style)`, `Photorealistic Cinematic`, `Flat Vector Illustration`, `Pencil Sketch`, or any custom style.

---

## Tech Stack

- **Backend:** Python, Flask (`>=3.0`), OpenCV (`>=4.8`), NumPy (`>=1.24`), PySceneDetect (`>=0.6`)
- **Frontend:** Vanilla HTML/CSS/JS, [Chart.js](https://www.chartjs.org/) (`4.4.3`), [JSZip](https://stuk.github.io/jszip/) (`3.10.1`)
- **AI Vision Integration:** OpenRouter Chat Completions API (no extra Python SDK required; uses `urllib.request`)

---

## Getting Started

### Prerequisites

- Python 3.10+ recommended
- An [OpenRouter](https://openrouter.ai/) API key (only needed if you use the Stickman AI Agent)

### Installation & Run

```bash
cd video-dynamics
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python app.py
```

Open **http://127.0.0.1:8000** in your browser.

---

## Usage

1. Click **Pick a video** and select a local video file.
2. Watch the video play while the **Dynamicness** curve and **Scene cut** markers populate below.
3. Adjust **Cut sensitivity** and click **Re-detect scenes** if you want finer or coarser scene splits.
4. Under **Scene stills**, set the **Frame offset after cut (s)** and click **Download ZIP of first frames** or **Pick folder & save stills there**.
5. *(Optional)* Under **Stickman agent**, paste your OpenRouter API key (`sk-or-…`), choose or type an art style, adjust the request delay if needed, and click **AI-process stills & Download ZIP**.

> **Privacy & Temporary Storage:** Uploaded videos are stored temporarily in `uploads/` only for the duration of the analysis/extraction request and deleted immediately afterward. Your OpenRouter API key is kept only in browser `localStorage` and forwarded by the local Flask server to OpenRouter without server-side persistence.

---

## API Endpoints

| Method | Endpoint | Description |
| --- | --- | --- |
| `GET` | `/` | Serves the web UI (`templates/index.html`) |
| `GET` | `/api/health` | Health check (`{"ok": true}`) |
| `POST` | `/api/analyze` | Multipart upload (`video`, optional `threshold`) returning `times`, `motion`, `scenes`, `fps`, `duration`, `avg_motion`, `peak_motion` |
| `POST` | `/api/export_frames` | Multipart upload (`video`, `scenes` JSON, `offset`, `format=zip\|json`) returning a ZIP archive or base64 JSON stills with dimensions & aspect ratios |
| `GET` | `/api/styles` | Returns preset art `styles` and default `model` |
| `POST` | `/api/analyze_image` | JSON (`api_key`, `image` data URL, `style`, `width`, `height`, `aspect`, `retries`, `model`) returning `{has_stickman, prompt, style, aspect, model}` |

---

## Project Structure

```text
video-dynamics/
├── app.py               # Flask server, upload handling, frame export, and AI proxy routes
├── analyzer.py          # OpenCV motion energy scoring & PySceneDetect cut detection
├── ai_agent.py          # OpenRouter vision client for stickman detection & prompt generation
├── templates/
│   └── index.html       # Single-page UI, Chart.js timeline, File System Access & JSZip export
├── requirements.txt     # Python dependencies
├── LICENSE              # MIT License
└── README.md
```

---

## License

This project is licensed under the [MIT License](LICENSE).
