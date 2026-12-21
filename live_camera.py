"""Real-camera adapter (requires OpenCV + a plate model + calibration).

This is the honest boundary of the demo: a real speed camera needs
  1. a camera feed you have permission to use,
  2. a trained plate detector for your plate format (e.g. a YOLO model),
  3. a real OCR engine (EasyOCR / PaddleOCR),
  4. measured pixels-per-metre calibration for that exact camera angle,
  5. legal/privacy review before recording or publishing real plates.

The tracking + speed logic in plate_trace.Tracker is reused unchanged;
only detection/OCR are swapped. Not tested against a live camera here.

Usage:  pip install opencv-python easyocr
        python3 live_camera.py --source 0 --px-per-metre 14
"""
import argparse
import time


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", default="0", help="camera index or video path")
    parser.add_argument("--px-per-metre", type=float, required=True,
                        help="calibrated pixels per metre on the road plane")
    args = parser.parse_args()

    import cv2  # optional dependency, imported lazily

    import plate_trace
    plate_trace.PX_PER_METRE = args.px_per_metre
    tracker = plate_trace.Tracker()
    source = int(args.source) if args.source.isdigit() else args.source
    cap = cv2.VideoCapture(source)
    start = time.time()
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        # TODO: replace with your trained plate detector + OCR, returning
        # plate_trace.Detection(bbox, plate_text) per plate.
        detections = []
        tracker.update(detections, time.time() - start)
        cv2.imshow("PlateTrace", frame)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break
    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
