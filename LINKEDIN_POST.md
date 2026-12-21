# LinkedIn post draft, PlateTrace Edge version

Attach: `assets/edge_video.mp4`. Only the video. No dashboard image.
Before posting: add the GitHub link only after the repo is actually
uploaded. Do not post a link that does not resolve yet.

---

You do not need a CCTV system to fix the gate notebook problem.

I still see security guards writing car plates in a notebook at
building gates in Dubai. One wrong digit and that record is
useless. When a car gets scratched in the parking, nobody can
search a notebook.

The usual answer is big cameras, cabling, a server and cloud AI.
Most gates do not need that. They need one small device.

So I built PlateTrace Edge. A small IoT device at the gate. The AI
runs on the device itself. No cloud. No internet needed. It
detects the plate, reads the number, and writes the entry log
locally. The detector even sleeps until something moves, so it
uses very little power.

The plate model is only 12 MB, and 3.2 MB in its int8 version.
That is small enough for a Raspberry Pi class device, not a server
room.

I kept the plate visible in this demo on purpose. The OCR result
is written under the plate, so you can check the read yourself.
You will also see it is not perfect yet. Some characters are
wrong on these non-UAE plates. I would rather show that openly
than hide it behind a blur.

Honest part. This is a working prototype on public footage, not
deployed at any gate. A real version needs a UAE plate model, a
fixed gate angle and night testing.

Facility managers, would a small device like this work at your
gate, or do you still prefer the notebook?

Footage: Traffic on a cobbled street by Sounds of Changes, CC BY
via Wikimedia Commons.

#EdgeAI #IoT #ComputerVision #Python #Dubai
