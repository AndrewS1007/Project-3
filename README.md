# Hand Controls to Navigate a Computer

A Windows computer vision application using OpenCV and MediaPipe that lets you control your mouse and an on-screen swipe keyboard with hand gestures through a webcam.

## 1. Current Status

* **Works:** Adaptive cursor tracking, left/right/double click, drag-and-drop, 2D fist scrolling, two-hand swat handoff, Rock-On pause, auto-dodging corner HUD, and a focus-safe on-screen keyboard with tap/swipe typing, 5-slot word suggestions, and sticky `CTRL`/`ALT`/`SHIFT` combos.
* 
* **Limitations & Known Issues:**
  * **Windows-only:** Relies on Win32 APIs (`ctypes.windll`) for cursor-shape detection.
  * **OS Security Restrictions:** Windows blocks software initiated Ctrl+Alt+Del.
  * **Out of Scope / Environment:** Multi-monitor support is excluded.

## 2. Build & Run

**Standalone Release (No Python Required)**
Download and extract the latest `.zip` from the GitHub Releases page, then run `HandTracker.exe`.

**Run from Source**

python -m venv venv && .\venv\Scripts\activate
pip install opencv-python mediapipe numpy pynput &&
python main.py

## 3. External Libraries & Data Sources

* [MediaPipe Hand Landmarker](https://ai.google.dev/edge/mediapipe/solutions/vision/hand_landmarker) (`hand_landmarker.task`)
* [OpenCV](https://opencv.org/)
* [NumPy](https://numpy.org/)
* [pynput](https://pynput.readthedocs.io/)

LLMs were used in the development/coding of this application. There is no LLM implemented in the application itself.
