"""
make_scanned_pdf.py
-------------------
Creates the INPUT DATA for the assignment: a "scanned" PDF whose pages are
ONLY images (no text layer), so the pipeline must use OCR to read it.

Document: a fictional user manual for the "NovaLink AX3000" Wi-Fi router.
Every page has things the Clean step must remove or fix:
  * running header            -> Header & Footer removal
  * running footer            -> Header & Footer removal
  * "Page N of M" line        -> Page Number removal
  * a safety note repeated on two pages -> Duplicate Text removal
  * curly quotes, a hyphenated word split across lines -> Text Normalization

Run:  python make_scanned_pdf.py
Out:  data/novalink_router_manual_scanned.pdf  (+ data/pages/page_N.png)
"""
import os
import random

from PIL import Image, ImageDraw, ImageFilter, ImageFont

OUT_DIR = "data"
PAGES_DIR = os.path.join(OUT_DIR, "pages")
PDF_PATH = os.path.join(OUT_DIR, "novalink_router_manual_scanned.pdf")

HEADER = "NovaLink AX3000 Dual-Band Wi-Fi Router | User Manual v2.1"
FOOTER = "NovaLink Networks - Customer Support Edition"

SAFETY = ("Safety note: use only the 12 V power adapter supplied in the box. "
          "Do not place the router near water, inside a closed cabinet or on top "
          "of other electronic devices.")

# Each page is a list of paragraphs. A paragraph starting with '#' is a heading.
PAGES = [
    [
        "# 1. What is in the Box",
        "The box contains the NovaLink AX3000 router, a 12 V power adapter, one "
        "Ethernet cable and a quick start card. The default Wi-Fi name and password "
        "are printed on the label at the bottom of the router.",
        "# 2. Setting Up the Router",
        "Connect the internet cable from your service provider to the blue WAN port "
        "on the back of the router. Then plug in the power adapter and press the "
        "power button. Setup is complete when the Internet LED on the front turns "
        "solid white, which normally takes about two minutes.",
        "To change settings, open a browser on a connected phone or laptop and go to "
        "http://192.168.0.1. The default admin username is admin and the default "
        "admin password is also admin. You will be asked to create a new admin "
        "password the first time you log in.",
        SAFETY,
    ],
    [
        "# 3. Understanding the LED Lights",
        "Solid white Internet LED means the router is online. Blinking white means "
        "the router is starting up or updating its firmware; do not switch it off "
        "while it is blinking.",
        "Solid red Internet LED means the router has no internet connection. First "
        "check that the WAN cable is firmly connected. If the LED stays red for more "
        "than 5 minutes, restart the modem from your service provider and then the "
        "router.",
        "Blinking orange LED means the router is in WPS pairing mode. It returns to "
        "white automatically after 2 minutes.",
        "# 4. Wi-Fi Bands",
        "The router has two Wi-Fi bands. The 2.4 GHz band covers a longer distance "
        "and goes through walls better, but it is slower. The 5 GHz band is much "
        "faster but has a shorter range, so it works best in the same room as the "
        "router.",
    ],
    [
        "# 5. Troubleshooting Slow or Dropping Wi-Fi",
        "If the internet is slow or keeps disconnecting, first restart the router: "
        "switch it off, wait 30 seconds and switch it on again. Place the router in "
        "a central, open spot about 1 to 2 metres above the floor, away from "
        "microwaves and cordless phones, which disturb the 2.4 GHz band.",
        "If the connection drops at the same time every night, check whether the "
        "Wi-Fi Schedule feature is turned on. It is found under Advanced > Wi-Fi "
        "Schedule in the admin page and switches Wi-Fi off at set hours.",
        "Too many devices can also slow the network. The router supports up to 64 "
        "connected devices, but performance is best with fewer than 30 active "
        "devices.",
        "# 6. Forgotten Wi-Fi Password",
        "If you forgot the Wi-Fi password, log in to http://192.168.0.1 with a cable "
        "connection and open Wireless > Security to see or change it. If you never "
        "changed it, the default password is printed on the bottom label.",
    ],
    [
        "# 7. Factory Reset",
        "A factory reset erases all your settings, including the Wi-Fi name, the "
        "Wi-Fi password and the admin password. To reset, keep the router switched "
        "on and press the RESET hole on the back with a pin for 10 seconds, until "
        "all LEDs blink once. The router restarts with the default settings from "
        "the label after about 3 minutes.",
        "# 8. Parental Controls and Guest Network",
        "Parental Controls let you block websites and set internet time limits for "
        "a child’s device. Open Parental Controls in the admin page, add the "
        "device and choose the allowed hours.",
        "The Guest Network gives visitors internet access without letting them see "
        "your own devices. Turn it on under Wireless > Guest Network and set a "
        "separate password. Guest access can be limited to 2, 4 or 8 hours.",
        SAFETY,
    ],
    [
        "# 9. Firmware Updates",
        "NovaLink releases firmware updates to fix bugs and improve security. Turn "
        "on Auto Update under System > Firmware so the router installs updates "
        "between 2:00 am and 4:00 am. The update takes about 5 minutes and the "
        "internet stops during that time.",
        "# 10. Warranty and Support",
        "The router has a 2-year warranty from the date of purchase. The warranty "
        "does not cover damage caused by water, power surges or opening the case. "
        "To make a claim you need the original purchase bill and the serial number "
        "from the bottom label.",
        "Customer support is available on the toll-free number 1800-200-3344 from "
        "9:00 am to 9:00 pm, Monday to Saturday, or by e-mail at "
        "support@novalink.example. For the fastest help, keep your router’s "
        "“serial number” ready.",
    ],
]

W, H = 1700, 2200          # about 200 dpi on an A4-like page
MARGIN = 140


def load_font(size, bold=False):
    candidates = [
        f"/usr/share/fonts/truetype/dejavu/DejaVuSerif{'-Bold' if bold else ''}.ttf",
        "/System/Library/Fonts/Supplemental/Times New Roman Bold.ttf" if bold
        else "/System/Library/Fonts/Supplemental/Times New Roman.ttf",
    ]
    for path in candidates:
        if os.path.exists(path):
            return ImageFont.truetype(path, size)
    return ImageFont.load_default()


def wrap(draw, text, font, max_w):
    """Simple greedy word wrap."""
    words, lines, cur = text.split(" "), [], ""
    for w in words:
        test = (cur + " " + w).strip()
        if draw.textlength(test, font=font) <= max_w:
            cur = test
        else:
            lines.append(cur)
            cur = w
    if cur:
        lines.append(cur)
    return lines


def render_page(paragraphs, page_no, total):
    img = Image.new("L", (W, H), 255)
    d = ImageDraw.Draw(img)
    f_small, f_body, f_head = load_font(26), load_font(34), load_font(40, bold=True)

    d.text((MARGIN, 80), HEADER, font=f_small, fill=40)              # header
    d.line((MARGIN, 125, W - MARGIN, 125), fill=90, width=2)

    y = 190
    for p in paragraphs:
        if p.startswith("#"):
            y += 20
            d.text((MARGIN, y), p[1:].strip(), font=f_head, fill=0)
            y += 75
            continue
        for line in wrap(d, p, f_body, W - 2 * MARGIN):
            d.text((MARGIN, y), line, font=f_body, fill=15)
            y += 50
        y += 32

    d.line((MARGIN, H - 175, W - MARGIN, H - 175), fill=90, width=2)  # footer
    d.text((MARGIN, H - 155), FOOTER, font=f_small, fill=40)
    num = f"Page {page_no} of {total}"                                # page no.
    d.text(((W - d.textlength(num, font=f_small)) / 2, H - 100), num, font=f_small, fill=40)

    # make it look scanned: slight tilt, slight blur, paper speckle
    rnd = random.Random(page_no)
    img = img.rotate(rnd.uniform(-0.6, 0.6), fillcolor=255, resample=Image.BICUBIC)
    img = img.filter(ImageFilter.GaussianBlur(0.5))
    speckle = Image.effect_noise((W, H), 20).point(lambda v: 255 if v > 110 else 238)
    img = Image.composite(img, speckle, img.point(lambda v: 255 if v < 200 else 0))
    return img


def main():
    os.makedirs(PAGES_DIR, exist_ok=True)
    images = []
    for i, paras in enumerate(PAGES, start=1):
        im = render_page(paras, i, len(PAGES))
        im.save(os.path.join(PAGES_DIR, f"page_{i}.png"))
        images.append(im.convert("RGB"))
    images[0].save(PDF_PATH, save_all=True, append_images=images[1:], resolution=200)
    print(f"Saved {PDF_PATH}  ({len(images)} image-only pages)")


if __name__ == "__main__":
    main()
