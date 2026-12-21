"""PlateTrace Edge: gate plate logging on a small IoT device.

The problem this solves: building and warehouse gates still log cars
by hand in a notebook. One wrong digit makes the record useless, and
nobody can search a notebook after a parking scratch or a dispute.

The usual answer is a big CCTV system plus cloud AI. That is costly,
needs internet, and sends plate data to someone else's server.

This version is built for a small device at the gate instead:
  * One small plate detector only (12 MB fp32, 3.2 MB int8).
    No vehicle detector, no cloud, no internet needed.
  * Motion gate: the detector sleeps until something moves, so the
    device uses little power and stays cool.
  * OCR runs once per car, only when the plate is big and clear,
    not on every frame.
  * The entry log is stored on the device itself (SQLite).
    Plate data never leaves the gate unless the owner chooses.

Target hardware: Raspberry Pi 5 with camera module, Jetson Orin
Nano, or an old Android phone fixed at the gate. A plain ESP32-CAM
is too weak for this detector and OCR; it can only stream video to
a Pi or phone doing the AI.

Run on recorded footage (demo):
  .venv-real/bin/python edge_pipeline.py --video real/footage/cobbled_720p.webm

Run live on the device camera:
  python3 edge_pipeline.py --camera 0

Honest limits: prototype, not deployed. OCR is imperfect on
non-UAE plates and bad angles. A production version needs a model
tuned for UAE plates, a fixed gate angle, and privacy/legal review.
"""
from __future__ import annotations

import argparse
import csv
import json
import re
import sqlite3
import subprocess
import time
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw

from real_pipeline import IouTracker, YoloOnnx, font, mask_plate

ROOT = Path(__file__).resolve().parent


def motion_score(prev_small, frame) -> float:
    small = cv2.resize(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), (160, 90))
    if prev_small is None:
        return 999.0, small
    return float(np.mean(cv2.absdiff(small, prev_small))), small


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--video", default=str(
        ROOT / "real/footage/cobbled_720p.webm"))
    parser.add_argument("--camera", type=int, default=None,
                        help="live camera index on the device")
    parser.add_argument("--model", default=str(
        ROOT / "real/models/vehicle-plate-detector-fp32.onnx"))
    parser.add_argument("--start", type=float, default=3.5)
    parser.add_argument("--end", type=float, default=14.5)
    parser.add_argument("--stride", type=int, default=3)
    parser.add_argument("--motion-threshold", type=float, default=1.2,
                        help="below this, the detector sleeps")
    args = parser.parse_args()

    from rapidocr_onnxruntime import RapidOCR
    ocr_engine = RapidOCR()
    plate_model = YoloOnnx(Path(args.model))
    tracker = IouTracker("plate", max_jump_factor=0.8, max_gap_s=3.0)

    cap = cv2.VideoCapture(args.camera if args.camera is not None
                           else args.video)
    fps = cap.get(cv2.CAP_PROP_FPS) or 25
    annotated, frame_index = [], 0
    prev_small, skipped, detect_ms = None, 0, []
    logged = {}
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        frame_index += 1
        t = frame_index / fps
        if args.camera is None and (t < args.start or t > args.end):
            continue
        if frame_index % args.stride:
            continue

        score, prev_small = motion_score(prev_small, frame)
        if score < args.motion_threshold and not tracker.tracks:
            skipped += 1
            continue

        t0 = time.time()
        plates = plate_model.detect(frame, 0.3)
        detect_ms.append((time.time() - t0) * 1000)
        matches = tracker.update(plates, t, frame_bgr=frame)

        img = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        d = ImageDraw.Draw(img)
        for track, det in matches:
            x0, y0, x1, y1 = det["bbox"]
            # OCR once per car, when the plate is big enough to read.
            if x1 - x0 >= 85 and not track.ocr_text:
                pad = int((x1 - x0) * 0.15)
                crop = frame[max(0, y0 - 6):y1 + 6,
                             max(0, x0 - pad):x1 + pad]
                if crop.size:
                    big = cv2.resize(crop, None, fx=3, fy=3,
                                     interpolation=cv2.INTER_CUBIC)
                    result, _ = ocr_engine(big, use_det=False,
                                           use_cls=False)
                    if result:
                        text = re.sub(r"[^A-Za-z0-9]", "",
                                      "".join(r[0] for r in result))
                        if len(text) >= 5:
                            track.ocr_text = text.upper()
                            track.ocr_confidence = float(result[0][1])
                            logged[track.track_id] = {
                                "plate": track.ocr_text,
                                "plate_masked": mask_plate(track.ocr_text),
                                "confidence": round(track.ocr_confidence, 2),
                                "first_seen_s": round(track.history[0][0], 1),
                            }
            d.rectangle([x0 - 2, y0 - 2, x1 + 2, y1 + 2],
                        outline=(248, 113, 113), width=2)
            label = (f"{track.ocr_text}  {track.ocr_confidence:.0%}"
                     if track.ocr_text else f"plate #{track.track_id}")
            w = int(d.textlength(label, font=font(16, True))) + 14
            d.rounded_rectangle([x0, y1 + 5, x0 + w, y1 + 29], 6,
                                fill=(10, 14, 22))
            d.text((x0 + 7, y1 + 8), label, font=font(16, True),
                   fill=(248, 113, 113))
        annotated.append(img)
    cap.release()

    assets = ROOT / "assets"
    assets.mkdir(exist_ok=True)

    # Local gate log on the device. No cloud involved.
    db = sqlite3.connect(assets / "gate_log.db")
    db.execute("CREATE TABLE IF NOT EXISTS entries "
               "(plate TEXT, plate_masked TEXT, confidence REAL, "
               "first_seen_s REAL)")
    db.execute("DELETE FROM entries")
    db.executemany("INSERT INTO entries VALUES (?,?,?,?)",
                   [(v["plate"], v["plate_masked"], v["confidence"],
                     v["first_seen_s"]) for v in logged.values()])
    db.commit()
    db.close()
    with open(assets / "gate_log.csv", "w", newline="") as fh:
        writer = csv.DictWriter(
            fh, fieldnames=["plate_masked", "confidence", "first_seen_s"])
        writer.writeheader()
        for v in logged.values():
            writer.writerow({k: v[k] for k in writer.fieldnames})

    summary = {
        "mode": "edge, on-device, plate detector only, no cloud",
        "model_mb": round(Path(args.model).stat().st_size / 1e6, 1),
        "frames_processed": len(annotated),
        "frames_skipped_by_motion_gate": skipped,
        "avg_detect_ms_this_cpu": round(float(np.mean(detect_ms)), 1)
        if detect_ms else None,
        "gate_log_entries": list(logged.values()),
        "note": "detect ms measured on this server CPU, a Pi will be "
                "slower; measure on the target device before claiming fps",
    }
    (assets / "edge_events.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))

    if annotated:
        width, height = annotated[0].size
        proc = subprocess.Popen(
            ["ffmpeg", "-y", "-v", "error", "-f", "rawvideo",
             "-pix_fmt", "rgb24", "-s", f"{width}x{height}",
             "-r", str(fps / args.stride), "-i", "-",
             "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "20",
             str(assets / "edge_video.mp4")],
            stdin=subprocess.PIPE)
        for frame_img in annotated:
            proc.stdin.write(frame_img.tobytes())
        proc.stdin.close()
        proc.wait()
        print("saved assets/edge_video.mp4, assets/gate_log.db, "
              "assets/gate_log.csv, assets/edge_events.json")


if __name__ == "__main__":
    main()
