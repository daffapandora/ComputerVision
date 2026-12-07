# Porch Suspicious Behavior Detection

Computer vision pipeline that turns home-camera footage into behavior alerts, using pose estimation, object detection, and multi-object tracking.

> Recorded on my own property for learning and portfolio purposes. Alerts are rule-based heuristics, not proof of intent. Any real deployment needs human review and consent from the people being recorded.

## Features

- Person detection and pose estimation (Ultralytics YOLO)
- Multi-object tracking with ByteTrack
- Behavior signals per tracked person:
  - `LOITER`: staying in the zone too long
  - `PACE`: walking back and forth
  - `LOOK`: repeatedly scanning the surroundings
  - `CROUCH` and `REACH`: pose-based cues
  - `NEAR_VEH`: lingering near a vehicle
  - `FLEE`: sudden fast movement away
  - `THEFT: ITEM REMOVED`: scene change where an object disappears from the monitored area
- Annotated output video with HUD, skeletons, ROI overlay, and alert timeline
- Alert screenshots saved to `output/alerts`

## Project structure

    .
    |-- calib.py          # Extracts a frame so you can pick the ROI coordinates
    |-- suspicious.py     # Main pipeline: detection, tracking, rules, rendering
    |-- requirements.txt
    |-- assets/           # Demo images

## Setup

    python -m venv .venv
    source .venv/bin/activate
    pip install -r requirements.txt

A GPU is strongly recommended. I ran it on a Google Colab T4.

## Usage

1. Put your video at `BASE/porch.mp4`. `BASE` is set at the top of both scripts.
2. Run `calib.py` to save a calibration frame, then set the `ROI` polygon in `suspicious.py`.
3. Run the pipeline:

        python suspicious.py

4. Outputs are written to `BASE/output`:
   - `result_pro.mp4`: annotated video
   - `timeline.png`: alert timeline
   - `alerts/`: screenshots per alert

Set `MAX_FRAMES = 300` for a quick test, or `None` to process the full video.

## Results

On a Colab T4 GPU, a 12-minute clip (22,339 frames) was processed in 824 seconds (about 27 FPS) and produced 58 alerts.

![Timeline](assets/timeline.png)

## Limitations

- Rules use fixed thresholds that depend on camera angle and distance.
- Pose keypoints get unreliable for small or distant people.
- Normal activity such as deliveries can trigger false alerts.

## Tech stack

Python, Ultralytics YOLO, ByteTrack, OpenCV, NumPy, Matplotlib

## Author

Daffa Pandora Elfarisin
