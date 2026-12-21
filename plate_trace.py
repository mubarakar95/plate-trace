"""PlateTrace — number-plate detection, tracking and speed estimation.

Pipeline (same shape as a real speed-camera system):
  frame -> detect plate regions -> OCR plate text -> track across frames
        -> estimate speed from calibrated pixels-per-metre -> overspeed event

This runnable demo uses a SYNTHETIC traffic scene so anyone can run and
verify it without a camera. The detector/OCR here are deliberately simple
(white-plate segmentation + template OCR for the demo font). For a real
camera, swap in a trained plate detector (e.g. YOLO) and a real OCR
engine (EasyOCR/PaddleOCR) — see live_camera.py. Speed from video is an
estimate that depends entirely on camera calibration; this is not an
enforcement-grade system.
"""
from __future__ import annotations

import string
from dataclasses import dataclass, field

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy import ndimage

W, H = 1280, 720
PX_PER_METRE = 14.0          # camera calibration: 14 px == 1 m on the road
SPEED_LIMIT_KMH = 100
PLATE_W, PLATE_H = 132, 30
SLOT_W = 13                  # fixed character slot width on demo plates
FONT_PATH = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"
CHARSET = string.ascii_uppercase + string.digits


def _font(size: int):
    return ImageFont.truetype(FONT_PATH, size)


@dataclass
class Car:
    plate: str
    lane_x: int
    y: float                 # centre y, moving up (decreasing)
    speed_kmh: float         # ground truth (synthetic scene only)
    colour: tuple


def demo_cars() -> list[Car]:
    return [
        Car("DXB 48217", 320, 640, 62, (37, 99, 235)),
        Car("SHJ 90534", 640, 700, 118, (220, 38, 38)),
        Car("AUH 12786", 960, 600, 88, (16, 185, 129)),
    ]


def draw_plate(draw: ImageDraw.ImageDraw, cx: int, cy: int, text: str) -> None:
    x0, y0 = cx - PLATE_W // 2, cy - PLATE_H // 2
    draw.rounded_rectangle([x0, y0, x0 + PLATE_W, y0 + PLATE_H], 4,
                           fill=(245, 245, 245), outline=(20, 20, 20), width=2)
    start_x = cx - (len(text) * SLOT_W) // 2
    for i, ch in enumerate(text):
        if ch == " ":
            continue
        draw.text((start_x + i * SLOT_W + 1, y0 + 4), ch,
                  font=_font(20), fill=(10, 10, 10))


def render_frame(cars: list[Car], t: float) -> Image.Image:
    img = Image.new("RGB", (W, H), (24, 28, 36))
    d = ImageDraw.Draw(img)
    d.rectangle([140, 0, W - 140, H], fill=(38, 42, 52))          # road
    for lane_x in (480, 800):                                      # lane lines
        for y in range(-40, H, 90):
            offset = int(t * 220) % 90
            d.rectangle([lane_x - 4, y + offset, lane_x + 4, y + offset + 46],
                        fill=(150, 155, 165))
    for car in cars:
        cx, cy = car.lane_x, int(car.y)
        d.rounded_rectangle([cx - 95, cy - 135, cx + 95, cy + 85], 26,
                            fill=car.colour)                       # body
        d.rounded_rectangle([cx - 72, cy - 72, cx + 72, cy + 22], 18,
                            fill=(17, 24, 39))                     # cabin
        d.rectangle([cx - 72, cy - 72, cx + 72, cy - 48],
                    fill=(96, 165, 250))                           # windshield
        for wx, wy in ((-100, -108), (86, -108), (-100, 42), (86, 42)):
            d.rounded_rectangle([cx + wx, cy + wy, cx + wx + 16, cy + wy + 34],
                                6, fill=(10, 10, 10))              # wheels
        draw_plate(d, cx, cy + 62, car.plate)                      # rear plate
    d.rectangle([0, 0, W, 44], fill=(10, 14, 22))
    d.text((18, 10), f"PlateTrace  DEMO - SYNTHETIC SCENE   t={t:05.2f}s   "
                     f"limit {SPEED_LIMIT_KMH} km/h",
           font=_font(22), fill=(232, 238, 247))
    return img


def advance(cars: list[Car], dt: float) -> None:
    for car in cars:
        car.y -= (car.speed_kmh / 3.6) * PX_PER_METRE * dt


# ---------------- detection + OCR ----------------

@dataclass
class Detection:
    bbox: tuple              # x0, y0, x1, y1
    plate: str

    @property
    def centre(self) -> tuple[float, float]:
        x0, y0, x1, y1 = self.bbox
        return (x0 + x1) / 2, (y0 + y1) / 2


_templates: dict[str, np.ndarray] | None = None


def _char_templates() -> dict[str, np.ndarray]:
    global _templates
    if _templates is None:
        _templates = {}
        for ch in CHARSET:
            canvas = Image.new("L", (SLOT_W, PLATE_H), 245)
            ImageDraw.Draw(canvas).text((1, 4), ch, font=_font(20), fill=10)
            _templates[ch] = (np.asarray(canvas) < 128)
    return _templates


def _ocr_plate(frame: np.ndarray, bbox: tuple) -> str:
    """Template OCR for the demo plate font (fixed character slots).

    The detected white region sits inside the plate outline, so search a
    few pixels of alignment offset and keep the best-scoring read.
    """
    x0, y0, _, _ = bbox
    grey = frame.mean(axis=2)
    templates = _char_templates()
    best_text, best_score = "UNKNOWN", None
    for dx in range(-8, 5):
        for dy in range(-5, 4):
            start_x = x0 + dx + (PLATE_W - 9 * SLOT_W) // 2
            out, score = [], 0
            for i in range(9):
                slot = grey[y0 + dy:y0 + dy + PLATE_H,
                            start_x + i * SLOT_W:start_x + (i + 1) * SLOT_W] < 128
                if slot.shape != (PLATE_H, SLOT_W):
                    score += 9999
                    out.append(" ")
                    continue
                if i == 3:      # plate format: AAA 12345
                    out.append(" ")
                    continue
                if slot.sum() < 8:
                    out.append(" ")
                    continue
                allowed = string.ascii_uppercase if i < 3 else string.digits
                ranked = min(
                    ((np.count_nonzero(slot != templates[ch]), ch)
                     for ch in allowed))
                score += ranked[0]
                out.append(ranked[1])
            if best_score is None or score < best_score:
                best_text, best_score = "".join(out).strip(), score
    return best_text


def detect_plates(frame_img: Image.Image) -> list[Detection]:
    frame = np.asarray(frame_img)
    white = (frame > 210).all(axis=2)
    labelled, count = ndimage.label(white)
    detections = []
    for region in ndimage.find_objects(labelled):
        if region is None:
            continue
        ys, xs = region
        w, h = xs.stop - xs.start, ys.stop - ys.start
        if 110 <= w <= 150 and 24 <= h <= 38 and w / max(h, 1) > 3:
            bbox = (xs.start, ys.start, xs.stop, ys.stop)
            detections.append(Detection(bbox, _ocr_plate(frame, bbox)))
    return sorted(detections, key=lambda d: d.centre[0])


# ---------------- tracking + speed ----------------

@dataclass
class Track:
    track_id: int
    plate: str
    history: list = field(default_factory=list)   # (t, cx, cy)

    @property
    def speed_kmh(self) -> float:
        if len(self.history) < 2:
            return 0.0
        (t0, _, y0), (t1, _, y1) = self.history[0], self.history[-1]
        if t1 == t0:
            return 0.0
        metres = abs(y1 - y0) / PX_PER_METRE
        return metres / (t1 - t0) * 3.6


class Tracker:
    def __init__(self, max_jump_px: float = 70):
        self.tracks: list[Track] = []
        self.max_jump_px = max_jump_px

    def update(self, detections: list[Detection], t: float) -> list[Track]:
        for det in detections:
            cx, cy = det.centre
            best, best_dist = None, self.max_jump_px
            for track in self.tracks:
                if track.plate != det.plate or not track.history:
                    continue
                _, px, py = track.history[-1]
                dist = ((cx - px) ** 2 + (cy - py) ** 2) ** 0.5
                if dist < best_dist:
                    best, best_dist = track, dist
            if best is None:
                best = Track(len(self.tracks) + 1, det.plate)
                self.tracks.append(best)
            best.history.append((t, cx, cy))
        return self.tracks


def run_demo(frames: int = 45, fps: int = 30):
    """Run the full pipeline on the synthetic scene.

    Returns (events, annotated_frames, tracker). Events are overspeed
    captures: plate, estimated speed, limit, timestamp.
    """
    cars = demo_cars()
    tracker = Tracker()
    annotated, events, flagged = [], [], set()
    dt = 1 / fps
    for i in range(frames):
        t = i * dt
        frame = render_frame(cars, t)
        detections = detect_plates(frame)
        tracker.update(detections, t)
        by_plate = {tr.plate: tr for tr in tracker.tracks}
        d = ImageDraw.Draw(frame)
        for det in detections:
            track = by_plate.get(det.plate)
            speed = track.speed_kmh if track else 0.0
            over = speed > SPEED_LIMIT_KMH
            colour = (248, 113, 113) if over else (45, 212, 191)
            x0, y0, x1, y1 = det.bbox
            d.rectangle([x0 - 6, y0 - 6, x1 + 6, y1 + 6], outline=colour, width=4)
            label = f"{det.plate}  {speed:.0f}" + ("  OVER" if over else "")
            label_w = int(d.textlength(label, font=_font(21))) + 16
            d.rectangle([x0 - 6, y0 - 44, x0 - 6 + label_w, y0 - 14],
                        fill=(10, 14, 22))
            d.text((x0, y0 - 40), label, font=_font(21), fill=colour)
            if over and det.plate not in flagged and len(track.history) >= 10:
                flagged.add(det.plate)
                events.append({
                    "plate": det.plate,
                    "estimated_speed_kmh": round(speed, 1),
                    "limit_kmh": SPEED_LIMIT_KMH,
                    "timestamp_s": round(t, 2),
                    "source": "synthetic demo scene",
                })
        annotated.append(frame)
        advance(cars, dt)
    return events, annotated, tracker
