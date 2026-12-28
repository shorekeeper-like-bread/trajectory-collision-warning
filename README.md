# Trajectory Prediction and Collision Warning

Watches a scene through a camera mounted up high, predicts where people, vehicles and objects will be in the next few seconds, and sounds an alarm before two paths cross. Runs locally with YOLO, FastAPI and a plain web page.

> A support and research tool. It does not replace certified sensors, barriers or safety equipment.

## What it does

- Takes video from IP Webcam, DroidCam, RTSP cameras, a USB webcam or a file.
- Maps the image to the ground plane, tracks each object and estimates time to collision.
- Includes a simulation mode, so it can be tried without a camera.

## Install and run (Windows)

1. Install 64-bit Python 3.12.
2. Double-click `setup.bat` once. It creates the environment and downloads the libraries and the detection model.
3. Double-click `run.bat`. The browser opens the local page by itself.

Step-by-step guide: [QUICK_START.md](QUICK_START.md). The interface is in Vietnamese, and the guide explains each label in English.

## Limits

Warning accuracy was measured in simulation and with cut-out photos of people, not with real people crossing paths.

## Third-party components

Uses [Ultralytics YOLO](https://github.com/ultralytics/ultralytics), which is licensed under AGPL-3.0.

## License

[AGPL-3.0](LICENSE), the same license as Ultralytics YOLO, which this app is built on.
