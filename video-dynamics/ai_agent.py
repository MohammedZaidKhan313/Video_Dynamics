"""AI agent: Nemotron 3 Nano Omni via OpenRouter.

Two tasks per still image:
  1. Detect a stickman figure (crude line/circle humanoid).
  2. If present -> write an image-generation prompt in the chosen art style,
     preserving exact aspect ratio + scene details (as .txt replacing the image).
     If absent -> keep the image as-is.
"""
import json
import random
import time
import urllib.request
import urllib.error

DEFAULT_MODEL = "nvidia/nemotron-3-nano-omni-30b-a3b-reasoning:free"
OPENROUTER_URL = "https://openrouter.ai/api/v1/chat/completions"

STYLES = [
    "Anime",
    "Watercolor",
    "Cyberpunk Neon",
    "Pixel Art",
    "Oil Painting",
    "Comic / Manga Ink",
    "3D Render (Pixar-style)",
    "Photorealistic Cinematic",
    "Flat Vector Illustration",
    "Pencil Sketch",
]


def build_user_prompt(style, aspect_label):
    return (
        "You are a perception sub-agent for a storyboard pipeline.\n"
        f"Art style chosen by the user: {style}\n"
        f"Image aspect info: {aspect_label}\n\n"
        "TASK 1 - Detect: does this image show a STICKMAN character? "
        "A stickman = a crude/simple humanoid drawn with lines and a circle head "
        "(stick arms/legs, minimal features). Answer true even if crude, small, or partial. "
        "Answer false for realistic humans, cartoon characters with bodies, robots, statues, or abstract shapes.\n\n"
        "TASK 2 - If has_stickman is true, write ONE detailed text-to-image generation prompt that:\n"
        "- recreates this exact scene (same composition, pose/action, background elements, "
        "objects, colors/mood, camera framing) but rendered in the chosen art style, and\n"
        f"- explicitly specifies the exact aspect ratio ({aspect_label}) so the output matches the source frame, and\n"
        "- describes the character as a proper stylized character (NOT a stickman).\n"
        "If has_stickman is false, prompt must be an empty string.\n\n"
        "Respond with STRICT JSON only, no markdown, no extra text:\n"
        '{"has_stickman": true/false, "prompt": "..."}'
    )


def _extract_json(text):
    text = (text or "").strip()
    if text.startswith("```"):
        lines = text.split("\n")
        lines = [l for l in lines if not l.strip().startswith("```")]
        text = "\n".join(lines).strip()
    try:
        return json.loads(text)
    except Exception:
        start, end = text.find("{"), text.rfind("}")
        if start != -1 and end != -1 and end > start:
            return json.loads(text[start:end + 1])
        raise ValueError(f"Model did not return JSON: {text[:300]}")


RETRYABLE_CODES = {429, 502, 503, 529}
RETRYABLE_MARKERS = ("resourceexhausted", "provider_unavailable", "rate limit",
                     "overloaded", "temporarily", "try again", "worker local total")


def _is_retryable_message(msg):
    m = (msg or "").lower()
    return any(k in m for k in RETRYABLE_MARKERS)


def _short_provider_error(body):
    """OpenRouter returns HTTP 200 with {'error': {...}} for upstream failures.
    Condense to a human-readable one-liner."""
    err = (body or {}).get("error") or {}
    msg = str(err.get("message", "") or "").strip()
    code = err.get("code", "")
    if "ResourceExhausted" in msg or "provider_unavailable" in str(err):
        return f"Nvidia workers saturated (upstream {code or 502}, ResourceExhausted). Free-tier capacity — retry with backoff."
    return f"Provider error ({code}): {msg[:200]}" if msg else "Provider returned an error."


def analyze_image(api_key, image_data_url, style="Anime", aspect_label="unknown",
                  model=DEFAULT_MODEL, timeout=120, retries=3, base_delay=2.0):
    """Call OpenRouter vision model with automatic retries on transient
    provider saturation. Returns (has_stickman: bool, prompt: str, raw_text: str).

    Concurrency note: callers must send ONE image at a time (sequential) —
    the free tier has no headroom for parallel requests.
    """
    if not api_key or not api_key.strip():
        raise ValueError("Missing OpenRouter API key.")
    style = (style or "Anime").strip()[:80] or "Anime"
    payload = {
        "model": model,
        "messages": [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": build_user_prompt(style, aspect_label)},
                    {"type": "image_url", "image_url": {"url": image_data_url}},
                ],
            }
        ],
        "temperature": 0.2,
        "max_tokens": 1200,
    }
    data = json.dumps(payload).encode()
    last_error = "unknown error"
    for attempt in range(retries + 1):
        req = urllib.request.Request(
            OPENROUTER_URL,
            data=data,
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {api_key.strip()}",
                "HTTP-Referer": "http://127.0.0.1:8000",
                "X-Title": "VideoDynamics-Stickman-Agent",
            },
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                body = json.loads(resp.read().decode())
            if isinstance(body, dict) and body.get("error"):
                last_error = _short_provider_error(body)
                raise _Retryable(last_error)
            try:
                text = body["choices"][0]["message"]["content"]
            except (KeyError, IndexError, TypeError):
                raise ValueError(f"Unexpected OpenRouter response: {str(body)[:300]}")
        except _Retryable as e:
            last_error = str(e)
        except urllib.error.HTTPError as e:
            try:
                detail = e.read().decode(errors="replace")[:500]
            except Exception:
                detail = ""
            if e.code == 401:
                raise ValueError("OpenRouter rejected the API key (401). Check your key.")
            last_error = f"OpenRouter error {e.code}: {detail[:200]}"
            if e.code not in RETRYABLE_CODES and not _is_retryable_message(detail):
                raise ValueError(last_error)
        except urllib.error.URLError as e:
            last_error = f"Network error reaching OpenRouter: {e}"
        except ValueError:
            raise
        else:
            return _finalize(text, style, aspect_label)
        if attempt < retries:
            wait = base_delay * (2 ** attempt) + random.uniform(0, 1.0)
            time.sleep(wait)
    raise ValueError(f"{last_error} (after {retries + 1} tries)")


class _Retryable(Exception):
    pass


def _finalize(text, style, aspect_label):
    data = _extract_json(text)
    has = bool(data.get("has_stickman", False))
    prompt = str(data.get("prompt", "") or "").strip()
    if has and not prompt:
        prompt = (
            f"Recreate this scene in {style} style with exact aspect ratio {aspect_label}, "
            "same composition, pose and background, as a fully rendered stylized character."
        )
    if not has:
        prompt = ""
    return has, prompt, text
