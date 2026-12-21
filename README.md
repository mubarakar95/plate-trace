# PlateTrace, gate plate logging with computer vision

The problem: many building and warehouse gates still log cars by hand
in a notebook. One wrong digit makes the record useless, and when a
car is scratched in parking or there is a dispute, nobody can search
a notebook or prove entry time. PlateTrace is a prototype that
watches the gate with a camera, detects the car, reads the plate,
tracks it across frames and writes the entry log itself, with plates
blurred and masked by default so it does not become a public tracking
tool. It is a working prototype on public footage, not a deployed
product.

A speed-camera-style pipeline in Python:

**frame → detect plate → OCR plate text → track across frames →
estimate speed → overspeed event**

Demo video is attached to the LinkedIn post. Binary assets are kept
out of this repo snapshot.

Built by [Mubarak Abdul Rahim](https://linkedin.com/in/mubarakar95) ·
[Portfolio](https://mubarakar.pages.dev)

## Run the demo

```bash
pip install numpy pillow scipy
python3 make_assets.py   # writes assets/demo.gif, capture image, events.json
python3 -m pytest tests  # detection, OCR, speed accuracy, overspeed flag
```

The demo runs on a **synthetic traffic scene** (labelled as such in every
frame) so anyone can run and verify it without a camera. Three vehicles
at 62 / 88 / 118 km/h in a 100 km/h zone; the system reads all three
plates, tracks them across 45 frames, estimates speed within ~1 km/h of
ground truth, and flags only the overspeed vehicle.

## How it works

- `plate_trace.py` — synthetic scene renderer, white-plate segmentation
  detector, template OCR with plate-format validation (`AAA 12345`),
  nearest-centroid tracker, speed from calibrated pixels-per-metre.
- `make_assets.py` — annotated GIF, LinkedIn capture image, `events.json`.
- `live_camera.py` — real-camera adapter skeleton (OpenCV), reusing the
  same tracker.
- `tests/` — plate reading, speed accuracy vs ground truth, event flagging.

## Real footage version

`real_pipeline.py` runs the same idea on **real video with real
detectors**, locally on CPU via ONNX Runtime (no PyTorch):

- **Footage:** "Traffic on a cobbled street" (Ljubljana) by Sounds of
  Changes, CC BY via Wikimedia Commons — stationary camera, cars
  passing close with rear plates visible.
- **Vehicle detector:** YOLOv8n COCO ONNX
  (`huggingface.co/Kalray/yolov8/resolve/main/yolov8n.onnx`)
- **Plate detector:** YOLOv8n vehicle-plate ONNX
  (`huggingface.co/imsobluu/vehicle-plate-detector`, AGPL-3.0)
- **OCR:** RapidOCR (recognition-only on the plate crop works far
  better than full OCR here)
- **Tracking:** IoU + centroid association across frames

Clean annotated video: `assets/real_video.mp4` (full frame only,
detection rectangles and small labels, no dashboard UI).

![Real footage demo](assets/real_demo.gif)

```bash
python3 -m venv .venv-real
.venv-real/bin/pip install -r requirements-real.txt
# download the two models above into real/models/ and the footage
# into real/footage/cobbled_720p.webm (Wikimedia Commons, CC BY)
.venv-real/bin/python real_pipeline.py
```

Results on 91 processed frames: 15 vehicle tracks and 4 plate tracks
(passing silver car, delivery van, parked car), OCR reads
(masked in public assets, plates blurred) close to ground truth with
typical single-character errors. Movement is reported in **px/s** —
converting to km/h needs calibration for that camera position, and
inventing that number would be exactly the kind of fake this project
avoids.

## Honest limits — read before calling this a speed camera

- The detector/OCR here are demo-grade (segmentation + template matching
  for the demo font). A real system needs a trained plate detector
  (e.g. YOLO fine-tuned on UAE plates) and a real OCR engine
  (EasyOCR/PaddleOCR), plus handling for angle, glare, night and occlusion.
- Video speed is only as good as the **calibration** (pixels-per-metre at
  the road plane) and frame timing. This is an estimate, not
  enforcement-grade measurement.
- Recording or publishing real number plates needs permission and a
  privacy/legal review in your jurisdiction. The demo plates are invented.


## Edge version, small IoT device

`edge_pipeline.py` is the on-device version: plate detector only
(12 MB, 3.2 MB int8), motion gate so it sleeps at a quiet gate,
OCR once per car, gate log stored locally in SQLite, no cloud and
no internet needed. Target hardware is Raspberry Pi 5 class, Jetson
Orin Nano, or an old Android phone at the gate. See `EDGE.md` for
hardware tiers and honest limits.
