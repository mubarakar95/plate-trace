"""Generate assets: annotated GIF, LinkedIn capture image, events.json.
Run: python3 make_assets.py
"""
import json

from PIL import Image, ImageDraw, ImageFont

from plate_trace import SPEED_LIMIT_KMH, run_demo

FONT = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"
BOLD = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"


def font(size, bold=False):
    return ImageFont.truetype(BOLD if bold else FONT, size)


events, frames, tracker = run_demo()
print("events:", events)
for tr in tracker.tracks:
    print(tr.plate, f"{tr.speed_kmh:.1f} km/h", f"({len(tr.history)} frames tracked)")

with open("assets/events.json", "w") as f:
    json.dump(events, f, indent=2)

gif_frames = [f.resize((640, 360)) for f in frames[::2]]
gif_frames[0].save("assets/demo.gif", save_all=True,
                   append_images=gif_frames[1:], duration=90, loop=0)

# LinkedIn portrait capture: annotated frame + event panel
capture = frames[26].resize((1080, 608))
img = Image.new("RGB", (1080, 1350), (11, 18, 32))
img.paste(capture, (0, 150))
d = ImageDraw.Draw(img)
d.text((48, 36), "PlateTrace", font=font(54, True), fill=(232, 238, 247))
d.text((48, 100), "Live number-plate tracking + speed estimation (synthetic demo)",
       font=font(25), fill=(45, 212, 191))
y = 800
d.text((48, y), "Tracked vehicles", font=font(32, True), fill=(232, 238, 247))
y += 58
for tr in sorted(tracker.tracks, key=lambda t: -t.speed_kmh):
    over = tr.speed_kmh > SPEED_LIMIT_KMH
    colour = (248, 113, 113) if over else (74, 222, 128)
    d.rounded_rectangle([48, y, 1032, y + 92], 14, fill=(19, 30, 51),
                        outline=(34, 52, 90))
    d.text((76, y + 16), tr.plate, font=font(34, True), fill=(232, 238, 247))
    d.text((76, y + 56), f"tracked {len(tr.history)} frames",
           font=font(21), fill=(147, 164, 187))
    label = f"{tr.speed_kmh:.0f} km/h" + ("  OVER LIMIT" if over else "")
    tw = d.textlength(label, font=font(32, True))
    d.text((1032 - 28 - tw, y + 26), label, font=font(32, True), fill=colour)
    y += 112
d.text((48, 1288), "github.com/mubarakar95  ·  detection → OCR → tracking → speed",
       font=font(23), fill=(147, 164, 187))
img.save("assets/speed_camera_capture.png")
print("saved assets/demo.gif, assets/speed_camera_capture.png, assets/events.json")
