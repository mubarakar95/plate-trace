import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from plate_trace import demo_cars, detect_plates, render_frame, run_demo


def test_detects_and_reads_all_plates():
    cars = demo_cars()
    for car in cars:
        car.y = 480  # bring every car fully into frame
    detections = detect_plates(render_frame(cars, 0.0))
    assert {d.plate for d in detections} == {c.plate for c in cars}


def test_speed_estimates_match_ground_truth():
    _, _, tracker = run_demo(frames=45)
    truth = {c.plate: c.speed_kmh for c in demo_cars()}
    assert len(tracker.tracks) == 3
    for track in tracker.tracks:
        assert abs(track.speed_kmh - truth[track.plate]) < 3.0


def test_only_overspeed_car_is_flagged():
    events, _, _ = run_demo(frames=45)
    assert [e["plate"] for e in events] == ["SHJ 90534"]
    assert events[0]["estimated_speed_kmh"] > events[0]["limit_kmh"]
