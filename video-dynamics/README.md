# Video Dynamics

Top section: video player. Bottom section: live graph of video "dynamicness".

- Pick any video file → plays instantly on top
- Backend analyzes motion energy (frame differencing, OpenCV) + scene cuts (PySceneDetect with motion-peak fallback)
- Bottom graph plots dynamicness 0–100 vs time, with orange triangles for cuts and a red playhead synced to playback. Click graph to seek.

## Run

```bash
cd video-dynamics
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python app.py
# open http://127.0.0.1:8000
```
