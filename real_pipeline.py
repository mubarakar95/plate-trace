"""PlateTrace on REAL footage with REAL detectors.

Pipeline:
  real video -> YOLOv8n (COCO) vehicle detector -> YOLOv8n plate detector
             -> multi-frame tracking -> RapidOCR on plate crops
             -> per-track movement speed (px/s, uncalibrated)

Models run locally on CPU via ONNX Runtime. No PyTorch needed.

Setup:
  python3 -m venv .venv-real
  .venv-real/bin/pip install onnxruntime opencv-python-headless \\
      rapidocr-onnxruntime pillow numpy
  # download models + footage (URLs in README, "Real footage" section)
  .venv-real/bin/python real_pipeline.py

Honest limits:
  * Speed is reported in px/s. Converting to km/h needs camera
    calibration (known road distances / homography) for this exact
    camera position — without it, a km/h number would be invented.
  * Plate text in outputs is masked and plate regions are blurred in
    the public assets by default (--show-plates to disable locally).
  * The plate detector is a general model, not tuned for UAE plates.
"""
from __future__ import annotations

import argparse
import json
import re
import subprocess
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parent
COCO_VEHICLES = {2: "car", 3: "motorcycle", 5: "bus", 7: "truck"}
FONT = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"
BOLD = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"


def font(size, bold=False):
    return ImageFont.truetype(BOLD if bold else FONT, size)


class YoloOnnx:
    """Minimal YOLOv8 ONNX runner: letterbox in, NMS-filtered boxes out."""

    def __init__(self, model_path: Path):
        self.session = ort.InferenceSession(
            str(model_path), providers=["CPUExecutionProvider"])
        shape = self.session.get_inputs()[0].shape  # [1, 3, H, W]
        self.input_h, self.input_w = int(shape[2]), int(shape[3])
        self.input_name = self.session.get_inputs()[0].name

    def detect(self, frame_bgr, conf_threshold=0.35, classes=None):
        h, w = frame_bgr.shape[:2]
        scale = min(self.input_w / w, self.input_h / h)
        nw, nh = int(w * scale), int(h * scale)
        resized = cv2.resize(frame_bgr, (nw, nh))
        canvas = np.full((self.input_h, self.input_w, 3), 114, np.uint8)
        dx, dy = (self.input_w - nw) // 2, (self.input_h - nh) // 2
        canvas[dy:dy + nh, dx:dx + nw] = resized
        blob = canvas[:, :, ::-1].transpose(2, 0, 1)[None].astype(np.float32) / 255
        output = self.session.run(None, {self.input_name: blob})[0][0]  # [4+nc, N]
        preds = output.T
        boxes, scores, class_ids = [], [], []
        for pred in preds:
            class_scores = pred[4:]
            class_id = int(np.argmax(class_scores))
            score = float(class_scores[class_id])
            if score < conf_threshold:
                continue
            if classes is not None and class_id not in classes:
                continue
            cx, cy, bw, bh = pred[:4]
            x0 = (cx - bw / 2 - dx) / scale
            y0 = (cy - bh / 2 - dy) / scale
            boxes.append([float(x0), float(y0), float(bw / scale), float(bh / scale)])
            scores.append(score)
            class_ids.append(class_id)
        if not boxes:
            return []
        keep = cv2.dnn.NMSBoxes(boxes, scores, conf_threshold, 0.45)
        results = []
        for i in np.array(keep).flatten():
            x, y, bw, bh = boxes[i]
            results.append({
                "bbox": (max(0, int(x)), max(0, int(y)),
                         min(w, int(x + bw)), min(h, int(y + bh))),
                "score": round(scores[i], 3),
                "class_id": class_ids[i],
            })
        return sorted(results, key=lambda r: -r["score"])


@dataclass
class Track:
    track_id: int
    kind: str
    history: list = field(default_factory=list)  # (t, bbox)
    best_crop: object = None
    best_crop_area: int = 0
    ocr_text: str = ""
    ocr_confidence: float = 0.0
    ocr_area: int = 0

    @property
    def centre_speed_px_s(self) -> float:
        if len(self.history) < 2:
            return 0.0
        (t0, b0), (t1, b1) = self.history[0], self.history[-1]
        if t1 == t0:
            return 0.0
        c0 = ((b0[0] + b0[2]) / 2, (b0[1] + b0[3]) / 2)
        c1 = ((b1[0] + b1[2]) / 2, (b1[1] + b1[3]) / 2)
        return float(np.hypot(c1[0] - c0[0], c1[1] - c0[1]) / (t1 - t0))


def _iou(a, b) -> float:
    x0, y0 = max(a[0], b[0]), max(a[1], b[1])
    x1, y1 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0, x1 - x0) * max(0, y1 - y0)
    area = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / area if area else 0.0


class IouTracker:
    def __init__(self, kind, iou_threshold=0.25, max_jump_factor=1.2,
                 max_gap_s=1.0):
        self.kind, self.iou_threshold = kind, iou_threshold
        self.max_jump_factor = max_jump_factor
        self.max_gap_s = max_gap_s
        self.tracks: list[Track] = []

    def update(self, detections, t, frame_bgr=None):
        matched = []
        used = set()
        for det in detections:
            best, best_score = None, 0.0
            cx = (det["bbox"][0] + det["bbox"][2]) / 2
            cy = (det["bbox"][1] + det["bbox"][3]) / 2
            max_jump = max(60.0, (det["bbox"][2] - det["bbox"][0])
                           * self.max_jump_factor)
            for track in self.tracks:
                if track.track_id in used or not track.history:
                    continue
                if t - track.history[-1][0] > self.max_gap_s:
                    continue
                last = track.history[-1][1]
                iou = _iou(det["bbox"], last)
                dist = float(np.hypot(cx - (last[0] + last[2]) / 2,
                                      cy - (last[1] + last[3]) / 2))
                if iou < self.iou_threshold and dist > max_jump:
                    continue
                score = iou + max(0.0, 1 - dist / max_jump) * 0.5
                if score > best_score:
                    best, best_score = track, score
            if best is None:
                best = Track(len(self.tracks) + 1, self.kind)
                self.tracks.append(best)
            used.add(best.track_id)
            best.history.append((t, det["bbox"]))
            if frame_bgr is not None:
                x0, y0, x1, y1 = det["bbox"]
                area = max(0, x1 - x0) * max(0, y1 - y0)
                if area > best.best_crop_area and x1 > x0 and y1 > y0:
                    best.best_crop = frame_bgr[y0:y1, x0:x1].copy()
                    best.best_crop_area = area
            matched.append((best, det))
        return matched


def mask_plate(text: str) -> str:
    clean = re.sub(r"[^A-Z0-9]", "", text.upper())
    if len(clean) <= 4:
        return clean[:2] + "••"
    return clean[:2] + "•••" + clean[-2:]


def ocr_plate_crops(tracks) -> None:
    from rapidocr_onnxruntime import RapidOCR
    engine = RapidOCR()
    candidates = [t for t in tracks
                  if t.best_crop is not None and len(t.history) >= 3]
    candidates.sort(key=lambda t: -t.best_crop_area)
    for track in candidates[:8]:   # OCR is the slow step; best crops only
        if track.best_crop.size == 0:
            continue
        crop = cv2.resize(track.best_crop, None, fx=3, fy=3,
                          interpolation=cv2.INTER_CUBIC)
        # Recognition-only works far better than full OCR on a tight
        # single-line plate crop (verified on this footage).
        result, _ = engine(crop, use_det=False, use_cls=False)
        if result:
            text = "".join(item[0] for item in result)
            track.ocr_text = re.sub(r"[^A-Za-z0-9]", "", text).upper()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--video", default=str(
        ROOT / "real/footage/cobbled_720p.webm"))
    parser.add_argument("--show-plates", action="store_true",
                        help="do not blur plates / mask OCR (local use only)")
    parser.add_argument("--proof", action="store_true",
                        help="show plates with live OCR label so viewers "
                             "can verify the read (public demo footage)")
    parser.add_argument("--stride", type=int, default=3,
                        help="process every Nth frame")
    parser.add_argument("--start", type=float, default=3.5,
                        help="start second in the source video")
    parser.add_argument("--end", type=float, default=14.5,
                        help="end second in the source video")
    args = parser.parse_args()

    vehicle_model = YoloOnnx(ROOT / "real/models/yolov8n.onnx")
    plate_model = YoloOnnx(ROOT / "real/models/vehicle-plate-detector-fp32.onnx")
    if args.proof:
        args.show_plates = True
    ocr_engine = None
    if args.proof:
        from rapidocr_onnxruntime import RapidOCR
        ocr_engine = RapidOCR()
    vehicle_tracker = IouTracker("vehicle")
    plate_tracker = IouTracker("plate", max_jump_factor=0.8, max_gap_s=3.0)

    cap = cv2.VideoCapture(args.video)
    fps = cap.get(cv2.CAP_PROP_FPS) or 25
    annotated, frame_index = [], 0
    best_frame, best_plate_count = None, -1
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        frame_index += 1
        t = frame_index / fps
        if t < args.start or t > args.end:
            continue
        if frame_index % args.stride:
            continue
        vehicles = vehicle_model.detect(frame, 0.4, classes=set(COCO_VEHICLES))
        # Privacy recall beats precision here: a low threshold plus the
        # track-persistence blur below stops a missed frame leaving a
        # readable plate in the public video.
        plates = plate_model.detect(frame, 0.2)
        vehicle_matches = vehicle_tracker.update(vehicles, t)
        plate_matches = plate_tracker.update(plates, t, frame_bgr=frame)

        img = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        d = ImageDraw.Draw(img)

        def chip(x, y, text, colour):
            w = int(d.textlength(text, font=font(16, True))) + 14
            y = max(0, y)
            d.rounded_rectangle([x, y, x + w, y + 24], 6, fill=(10, 14, 22))
            d.text((x + 7, y + 3), text, font=font(16, True), fill=colour)

        for track, det in vehicle_matches:
            x0, y0, x1, y1 = det["bbox"]
            d.rectangle([x0, y0, x1, y1], outline=(45, 212, 191), width=2)
            if x1 - x0 > 180:  # labels only on main cars, less clutter
                chip(x0, y0 - 26, f"car #{track.track_id}", (45, 212, 191))
        def blur_plate(bbox):
            nonlocal img, d
            x0, y0, x1, y1 = bbox
            if x1 <= x0 or y1 <= y0:
                return
            pad_x, pad_y = int((x1 - x0) * 0.35) + 4, int((y1 - y0) * 0.4) + 3
            bx0, by0 = max(0, x0 - pad_x), max(0, y0 - pad_y)
            bx1, by1 = min(img.width, x1 + pad_x), min(img.height, y1 + pad_y)
            if bx1 <= bx0 or by1 <= by0:
                return
            region = img.crop((bx0, by0, bx1, by1)).resize(
                (max(1, (bx1 - bx0) // 16), max(1, (by1 - by0) // 8)))
            img.paste(region.resize((bx1 - bx0, by1 - by0)), (bx0, by0))
            d = ImageDraw.Draw(img)

        if not args.show_plates:
            # Blur every plate detection, matched or not.
            for det in plates:
                blur_plate(det["bbox"])
            # Blur where a known plate should be on frames the detector
            # missed it, extrapolating its last movement for up to 3 s.
            matched_ids = {track.track_id for track, _ in plate_matches}
            for track in plate_tracker.tracks:
                if track.track_id in matched_ids or not track.history:
                    continue
                last_t, last_box = track.history[-1]
                gap = t - last_t
                if gap <= 0 or gap > 2.0 or len(track.history) < 5:
                    continue
                box = list(last_box)
                if len(track.history) >= 2:
                    prev_t, prev_box = track.history[-2]
                    dt = last_t - prev_t
                    if dt > 0:
                        shift = [max(-160 * gap, min(160 * gap,
                                 (last_box[i] - prev_box[i]) / dt * gap))
                                 for i in range(4)]
                        box = [int(last_box[i] + shift[i]) for i in range(4)]
                        # Keep predicted size near the last real size.
                        w = min(box[2] - box[0], int((last_box[2] - last_box[0]) * 1.3))
                        h = min(box[3] - box[1], int((last_box[3] - last_box[1]) * 1.3))
                        box[2], box[3] = box[0] + max(w, 10), box[1] + max(h, 6)
                # Widen with the gap: prediction gets less certain.
                grow_x = min(30, int((box[2] - box[0]) * 0.15 * gap))
                grow_y = min(12, int((box[3] - box[1]) * 0.15 * gap))
                blur_plate((box[0] - grow_x, box[1] - grow_y,
                            box[2] + grow_x, box[3] + grow_y))
        for track, det in plate_matches:
            x0, y0, x1, y1 = det["bbox"]
            if ocr_engine is not None and x1 - x0 >= 85:
                area = (x1 - x0) * (y1 - y0)
                if not track.ocr_text or area > track.ocr_area * 1.6:
                    crop = frame[y0:y1, x0:x1]
                    if crop.size:
                        big = cv2.resize(crop, None, fx=3, fy=3,
                                         interpolation=cv2.INTER_CUBIC)
                        result, _ = ocr_engine(big, use_det=False,
                                               use_cls=False)
                        if result:
                            text = re.sub(r"[^A-Za-z0-9]", "",
                                          "".join(r[0] for r in result))
                            if len(text) >= 4:
                                track.ocr_text = text.upper()
                                track.ocr_confidence = float(result[0][1])
                                track.ocr_area = area
            d.rectangle([x0 - 2, y0 - 2, x1 + 2, y1 + 2],
                        outline=(248, 113, 113), width=2)
            if args.proof and track.ocr_text:
                label = f"{track.ocr_text}  {track.ocr_confidence:.0%}"
            else:
                label = f"plate #{track.track_id}"
            chip(x0, y1 + 5, label, (248, 113, 113))
        annotated.append(img)
        if len(plate_matches) > best_plate_count and t > 3:
            best_plate_count, best_frame = len(plate_matches), img.copy()
    cap.release()

    if not args.proof:
        ocr_plate_crops(plate_tracker.tracks)
    summary = {
        "source": "Traffic on a cobbled street, Ljubljana — Sounds of Changes, "
                  "CC BY via Wikimedia Commons",
        "processed_frames": len(annotated),
        "vehicle_tracks": len(vehicle_tracker.tracks),
        "plate_tracks": [
            {"track_id": tr.track_id,
             "frames_tracked": len(tr.history),
             "ocr_masked": mask_plate(tr.ocr_text) if tr.ocr_text else "",
             "ocr_raw_length": len(tr.ocr_text),
             "movement_px_per_s": round(tr.centre_speed_px_s, 1)}
            for tr in plate_tracker.tracks if len(tr.history) >= 3],
        "gate_log": [
            {"plate_masked": mask_plate(tr.ocr_text) if tr.ocr_text else "unread",
             "first_seen_s": round(tr.history[0][0], 1),
             "last_seen_s": round(tr.history[-1][0], 1)}
            for tr in plate_tracker.tracks if len(tr.history) >= 3],
        "speed_note": "px/s only, km/h needs camera calibration",
    }
    assets = ROOT / "assets"
    assets.mkdir(exist_ok=True)
    (assets / "real_events.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))

    out_fps = fps / args.stride
    gif = [f.resize((560, 315)) for f in annotated[::2]]
    gif[0].save(assets / "real_demo.gif", save_all=True,
                append_images=gif[1:], duration=int(2000 / out_fps), loop=0)

    # Clean video only: full frame, detection rectangles, nothing else.
    width, height = annotated[0].size
    proc = subprocess.Popen(
        ["ffmpeg", "-y", "-v", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
         "-s", f"{width}x{height}", "-r", str(out_fps), "-i", "-",
         "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "20",
         str(assets / "real_video.mp4")],
        stdin=subprocess.PIPE)
    for frame_img in annotated:
        proc.stdin.write(frame_img.tobytes())
    proc.stdin.close()
    proc.wait()

    (best_frame or annotated[len(annotated) // 2]).save(
        assets / "real_capture.png")
    print("saved assets/real_video.mp4, assets/real_demo.gif, "
          "assets/real_capture.png, assets/real_events.json")


if __name__ == "__main__":
    main()
