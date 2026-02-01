# FaceLocking
# FaceLocking

Lightweight face locking demo that tracks a target person and logs simple actions while locked.

## Features
- **Face detection**: OpenCV Haar cascade.
- **Locking logic**: Locks when the target person is recognized (demo uses a placeholder recognizer that locks on the first detected face).
- **Action logging**: Logs horizontal movements (MOVE_LEFT/MOVE_RIGHT) while locked.
- **History files**: Events are appended to timestamped files in a `history/` folder.

## Quickstart

1. Create and activate a virtual environment (Windows PowerShell):
   - `python -m venv .venv`
   - `.\.venv\Scripts\Activate.ps1`

2. Install dependencies:
   - `pip install -r requirements.txt`

3. Run the demo app:
   - [python -m src.main](cci:1://file:///c:/Users/PC/Documents/YEAR3/ROBOTICS/face-recognistion-5pt/src/detect.py:4:0-40:27)

4. Quit:
   - Press `q` in the video window.

Notes:
- If your webcam isn’t on index 0, change `cv2.VideoCapture(0)` in [src/main.py](cci:7://file:///c:/Users/PC/Documents/YEAR3/ROBOTICS/face-recognistion-5pt/src/main.py:0:0-0:0) to 1 or 2.
- A `history` directory will be created with a timestamped log file once the target is locked for the first time.

## Project Structure
- [src/main.py](cci:7://file:///c:/Users/PC/Documents/YEAR3/ROBOTICS/face-recognistion-5pt/src/main.py:0:0-0:0): Runnable entrypoint (webcam loop, detection, overlays, calls controller).
- [src/face_locking_controller.py](cci:7://file:///c:/Users/PC/Documents/YEAR3/ROBOTICS/face-recognistion-5pt/src/face_locking_controller.py:0:0-0:0): Orchestrates lock state and action logging.
- [src/face_tracker.py](cci:7://file:///c:/Users/PC/Documents/YEAR3/ROBOTICS/face-recognistion-5pt/src/face_tracker.py:0:0-0:0): Maintains lock state and timeouts.
- [src/actions.py](cci:7://file:///c:/Users/PC/Documents/YEAR3/ROBOTICS/face-recognistion-5pt/src/actions.py:0:0-0:0): Movement/blink/smile helpers (demo uses movement detection).
- [src/history_logger.py](cci:7://file:///c:/Users/PC/Documents/YEAR3/ROBOTICS/face-recognistion-5pt/src/history_logger.py:0:0-0:0): History file creation + logging.

## Roadmap (optional)
- Integrate real face recognition (ArcFace ONNX + 5-point alignment) to lock on a specific enrolled identity.
- Add blink/smile action detection in the live loop.
