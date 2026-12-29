"""Nail-and-thread designs: run by test_adapter.py inside the tool's own environment."""
import io
import json
import math
import os
import re
import subprocess
import sys
import tempfile
import unittest
import zipfile

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

ADAPTER = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src", "adapter.py")


def invoke(image, **settings):
    """The ZIP's files by name, or the error."""
    with tempfile.TemporaryDirectory() as work:
        path = os.path.join(work, "in.png")
        image.save(path)
        request = {"jsonrpc": "2.0", "id": 1, "method": "invoke", "params": {
            "capability": "image.convert.string-art@1", "inputs": {"image": {"path": path}},
            "settings": settings, "output_dir": work}}
        reply = json.loads(subprocess.run([sys.executable, "-I", ADAPTER], input=json.dumps(request) + "\n",
                                          capture_output=True, text=True, check=True).stdout)
        if "error" in reply:
            return reply["error"]["data"]
        with zipfile.ZipFile(reply["result"]["outputs"]["archive"]["path"]) as archive:
            return {name: archive.read(name) for name in archive.namelist()}


def order_of(files):
    """The nail numbers in winding order."""
    rows = [line.split(":", 1)[1] for line in files["order.txt"].decode().splitlines() if ":" in line]
    return [int(n) for row in rows for n in row.split()]


def disc_picture(centre=(200, 200), size=(400, 400), **background):
    image = Image.new("RGB", size, "white")
    x, y = centre
    ImageDraw.Draw(image).ellipse((x - 80, y - 80, x + 80, y + 80), fill="black")
    return image


class StringArtTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.files = invoke(disc_picture(), nails=120, lines=600)

    def test_archive_holds_the_preview_template_order_and_report(self):
        self.assertEqual(sorted(self.files), ["order.txt", "preview.png", "report.json", "template.svg"])
        report = json.loads(self.files["report.json"])
        self.assertEqual(report["lines"], len(order_of(self.files)) - 1)
        self.assertEqual((report["nails"], report["diameter_mm"]), (120, 400))
        self.assertGreater(report["thread_metres"], 1)

    def test_the_template_is_at_real_size_with_every_nail_numbered(self):
        svg = self.files["template.svg"].decode()
        self.assertIn('width="430mm" height="430mm" viewBox="0 0 430 430"', svg)
        nails = [(float(x), float(y)) for x, y in re.findall(r'<circle class="nail" cx="([\d.]+)" cy="([\d.]+)"', svg)]
        self.assertEqual(len(nails), 120)
        for x, y in nails:
            self.assertAlmostEqual(math.dist((x, y), (215, 215)), 200, delta=0.01)
        self.assertEqual(re.findall(r">(\d+)</text>", svg), [str(n) for n in range(1, 121)])

    def test_the_order_can_be_wound(self):
        order = order_of(self.files)
        self.assertTrue(all(1 <= n <= 120 for n in order))
        for a, b in zip(order, order[1:]):
            gap = min(abs(a - b), 120 - abs(a - b))
            self.assertGreaterEqual(gap, 6)                    # neighbouring nails make no picture

    def test_the_preview_is_dark_where_the_picture_is(self):
        with Image.open(io.BytesIO(self.files["preview.png"])) as image:
            pixels = np.asarray(image.convert("L"), dtype=float)
        side = len(pixels)
        y, x = np.mgrid[:side, :side]
        away = np.hypot(x - side / 2, y - side / 2) / side
        self.assertLess(pixels[away < 0.15].mean() + 40, pixels[(away > 0.3) & (away < 0.45)].mean())

    def test_the_preview_looks_like_the_picture(self):
        picture = Image.new("L", (400, 400), 235)
        draw = ImageDraw.Draw(picture)
        draw.ellipse((95, 60, 305, 320), fill=150)
        draw.pieslice((85, 40, 315, 250), 180, 360, fill=25)
        for x in (150, 250):
            draw.ellipse((x - 20, 170, x + 20, 190), fill=15)
        draw.chord((155, 245, 245, 290), 0, 180, fill=45)

        def seen(image):
            small = image.convert("L").resize((100, 100), Image.Resampling.BOX).filter(ImageFilter.GaussianBlur(2))
            values = np.asarray(small, dtype=float)
            y, x = np.mgrid[:100, :100]
            return values[np.hypot(x - 49.5, y - 49.5) < 47]

        with Image.open(io.BytesIO(invoke(picture)["preview.png"])) as made:
            self.assertGreater(np.corrcoef(seen(picture), seen(made))[0, 1], 0.75)
            shown = np.asarray(made.convert("L").resize((400, 400), Image.Resampling.BOX), dtype=float)
        hair, cheek, mouth = shown[60:100, 170:230], shown[205:235, 125:160], shown[252:275, 175:225]
        self.assertLess(hair.mean(), 90)                       # dark parts come out dark, not a faint web
        self.assertLess(mouth.mean() + 15, cheek.mean())       # and features still stand out

    def test_a_nearly_even_picture_is_refused(self):
        self.assertEqual(invoke(Image.effect_noise((300, 300), 4).point(lambda v: v))["code"], "input.unsuitable")

    def test_the_same_request_gives_the_same_bytes(self):
        self.assertEqual(self.files, invoke(disc_picture(), nails=120, lines=600))

    def test_wide_pictures_use_their_centre_square(self):
        wide = disc_picture((400, 200), (800, 400))
        self.assertEqual(order_of(invoke(wide, nails=120, lines=600)), order_of(self.files))

    def test_clear_pictures_are_printed_on_white(self):
        clear = Image.new("RGBA", (400, 400), (0, 0, 0, 0))
        ImageDraw.Draw(clear).ellipse((120, 120, 280, 280), fill=(0, 0, 0, 255))
        self.assertEqual(order_of(invoke(clear, nails=120, lines=600)), order_of(self.files))

    def test_a_blank_picture_is_refused(self):
        self.assertEqual(invoke(Image.new("RGB", (300, 300), "white"))["code"], "input.unsuitable")

    def test_nails_too_close_to_drive_are_refused(self):
        error = invoke(disc_picture(), nails=360, diameter=150)
        self.assertEqual(error["code"], "input.unsuitable")
        self.assertIn("nails", error["fix"])


if __name__ == "__main__":
    unittest.main()
