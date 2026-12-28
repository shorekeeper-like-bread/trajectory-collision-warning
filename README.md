# Trajectory Prediction and Collision Warning

[![CI](https://github.com/shorekeeper-like-bread/trajectory-collision-warning/actions/workflows/ci.yml/badge.svg)](https://github.com/shorekeeper-like-bread/trajectory-collision-warning/actions/workflows/ci.yml)

Watches a scene through a camera mounted up high, predicts where people, vehicles and objects will be in the next few seconds, and sounds an alarm before two paths cross. Runs locally with YOLO, FastAPI and a plain web page.

> A support and research tool. It does not replace certified sensors, barriers or safety equipment.

![The simulation: two people about to cross are flagged with a countdown, then a ball rolling towards a person](docs/images/simulation.webp)

*The app's built-in simulation. Left: the camera view. Right: the same scene seen from above, in metres. The interface is in Vietnamese; "VA CHẠM" means "collision".*

## What it does

- Takes video from IP Webcam, DroidCam, RTSP cameras, a USB webcam or a file.
- Maps the image to the ground plane, tracks each object and estimates time to collision.
- Includes a simulation mode, so it can be tried without a camera.

## How it works

| Step | What happens |
|---|---|
| 1. Detect | YOLO11 finds people, vehicles and a few household objects in each frame |
| 2. Map to the floor | A four-point calibration turns pixels into metres on the ground plane |
| 3. Track | A Kalman filter estimates position, speed and their uncertainty |
| 4. Predict | Each path is extended a few seconds ahead, with a cone that widens as certainty drops |
| 5. Judge | For every pair, the closest approach gives the time to collision. The siren needs several dangerous frames in a row, so one bad frame does not set it off |

The predictor is a small interface (`predict()` in `app/predictor.py`), so a learned model can replace the Kalman one without touching the rest.

## Results in simulation

Each scenario runs up to 300 times with random paths and detection noise, at 30 and at 10 frames per second. These are the same checks the tests enforce (`tests/test_scenarios.py`, December 2026).

| Should warn | Warned at least 1 s before | Median warning time |
|---|---|---|
| Two people crossing | 100% | 2.1 s |
| Walking into someone standing | 100% | 2.2 s |
| Turning into someone | 100% | 1.7 to 1.8 s |
| Standing, then stepping into someone | 100% | 1.7 to 1.9 s |
| Ball rolling into a person | 100% | 2.1 s |
| Two cars crossing | 100% | 1.8 s |

| Should stay silent | False alarms |
|---|---|
| Side by side, standing and talking, walking past | 0% |
| Opposite directions, passing 1.5 m apart | 0 to 0.7% |
| Tracker swaps two people | 1.3% |

Runs where the two objects are not both in view 2 seconds before contact are left out, because no camera system could warn in time. Real rooms are harder than this. See [Limits](#limits).

## Install and run (Windows)

1. Install 64-bit Python 3.12.
2. Double-click `setup.bat` once. It creates the environment and downloads the libraries and the detection model.
3. Double-click `run.bat`. The browser opens the local page by itself.

Step-by-step guide: [QUICK_START.md](QUICK_START.md). The interface is in Vietnamese, and the guide explains each label in English.

## Tests

```powershell
.venv\Scripts\python.exe -X utf8 -m pytest tests
```

The tests cover the ground-plane geometry, tracking, the scenarios above, stalled Wi-Fi, and the web API with a fake camera. CI runs all of them on Windows without a GPU.

## Limits

Warning accuracy was measured in simulation and with cut-out photos of people, not with real people crossing paths.

## Third-party components

Uses [Ultralytics YOLO](https://github.com/ultralytics/ultralytics), which is licensed under AGPL-3.0.

## License

[AGPL-3.0](LICENSE), the same license as Ultralytics YOLO, which this app is built on.
