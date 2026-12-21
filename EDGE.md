# PlateTrace Edge, small device, on-device AI

## The core problem

Building and warehouse gates still log cars by hand in a notebook.
One wrong digit and the record is useless. When a car is scratched
in parking, nobody can search a notebook. Nobody can prove entry
time.

The usual fix is sold as a big CCTV system plus cloud AI. That
means cameras, cabling, a server or a cloud bill, internet at the
gate, and plate data living on someone else's computer.

Most gates do not need any of that. They need one small device that
watches the entry, reads the plate, and writes the log.

## How the edge version works

- One small plate detector only. 12 MB normal, 3.2 MB int8.
  No vehicle detector, so half the compute of the full version.
- Motion gate. The detector sleeps until something moves, so the
  device stays cool and uses little power at a quiet gate.
- OCR runs once per car, only when the plate is big and clear.
  Not on every frame.
- The log is stored on the device itself in SQLite. No cloud, no
  internet needed, plate data never leaves the gate.
- Proof stays visible. The plate and the OCR result are shown
  together, so anyone can check the read, including its mistakes.

## Hardware tiers, honest version

- Raspberry Pi 5 with camera module. The main target. Runs the
  detector and OCR on device, fixed at the gate, USB or PoE power.
- Jetson Orin Nano. Faster, more headroom, higher cost. For busy
  gates with many cars.
- Old Android phone fixed at the gate. Cheapest way to start, the
  camera and AI chip are already inside.
- ESP32-CAM alone is too weak for this detector and OCR. It can
  only stream video to a Pi or phone that does the AI. Anyone
  selling full plate reading on a bare ESP32 is overselling.

Speed note: detection measured about 25 to 64 ms per frame on a
server CPU depending on load. A Pi will be slower. Measure on the
actual device before claiming any fps number.

## Run it

Demo on recorded footage:

    .venv-real/bin/python edge_pipeline.py

Live on the device camera:

    python3 edge_pipeline.py --camera 0

Outputs: clean annotated video, local gate log database and CSV,
and a JSON summary with model size and timing.

## Honest limits

Prototype, not deployed anywhere. OCR still makes character
mistakes on non-UAE plates and bad angles, and the video shows
that openly. A production version needs a model tuned for UAE
plates, a fixed gate camera angle, night testing, and privacy and
legal review before any real gate uses it.
