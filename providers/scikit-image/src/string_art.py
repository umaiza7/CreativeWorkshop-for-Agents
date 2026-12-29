"""Nail-and-thread designs: one thread wound between nails on a circle, darkest runs first."""
import io
import json
import math
import zipfile

import numpy as np
from PIL import Image, ImageOps

WORK = 500                     # pixels across the circle while choosing the runs
PREVIEW = 1200                 # pixels
CLOSEST = 3.0                  # millimetres between neighbouring nails
BORDER = 15                    # millimetres around the circle on the template, for the numbers
OVERLAP = 0.5                  # runs cross each other, so each adds about half its width of new dark
ENOUGH = 0.3                   # stop when the best run is wanted less than this share of one run
FLAT = 0.15                    # darkness range under which there is nothing to draw
RECENT = 20                    # nails not wound again straight away, so the thread does not pile up


class Unsuitable(ValueError):
    def __init__(self, message, fix):
        super().__init__(message)
        self.fix = fix


def darkness(path):
    """The centre square as 0 (leave white) to 1 (black), and nothing outside the circle."""
    with Image.open(path) as image:
        image = ImageOps.exif_transpose(image)
        if image.mode.startswith(("I", "F")):          # more than 8 bits: scale, a plain conversion clips
            values = np.asarray(image, dtype=float)
            image = Image.fromarray((values * (255 / (65535 if values.max() > 255 else 255))).astype(np.uint8))
        if image.has_transparency_data:
            image = image.convert("RGBA")
            image = Image.alpha_composite(Image.new("RGBA", image.size, "white"), image)
        gray = ImageOps.fit(image.convert("L"), (WORK, WORK), Image.Resampling.LANCZOS)
    dark = 1.0 - np.asarray(gray, dtype=np.float32) / 255
    y, x = np.mgrid[:WORK, :WORK]
    inside = np.hypot(x - (WORK - 1) / 2, y - (WORK - 1) / 2) <= (WORK - 1) / 2
    # Thread gives little contrast, so spread the picture's own tones: its lighter third stays bare.
    low, high = np.percentile(dark[inside], (30, 99))
    if high - low < FLAT:
        return np.zeros_like(dark)
    return np.where(inside, np.clip((dark - low) / (high - low), 0, 1), 0).astype(np.float32)


def nails_at(count, radius, middle):
    """Positions clockwise from the top."""
    turn = 2 * math.pi * np.arange(count) / count
    return np.stack((middle + radius * np.sin(turn), middle - radius * np.cos(turn)), axis=1)


def pixels(a, b, side):
    """Flat indices of the pixels under the straight line from a to b."""
    steps = max(2, int(math.dist(a, b)) + 1)
    x, y = (np.rint(np.linspace(a[n], b[n], steps)).astype(np.int32) for n in (0, 1))
    return y * side + x


def wind(dark, count, most, weight):
    """Nail indices in winding order: from each nail, the run that covers the most darkness still wanted."""
    radius = (WORK - 1) / 2
    nails = nails_at(count, radius, radius)
    skip = max(2, count // 20)
    runs = {(a, b): pixels(nails[a], nails[b], WORK) for a in range(count) for b in range(a + skip, count)
            if count - (b - a) >= skip}
    reach = []
    for a in range(count):
        ends = [b for b in range(count) if (min(a, b), max(a, b)) in runs]
        parts = [runs[min(a, b), max(a, b)] for b in ends]
        starts = np.concatenate(([0], np.cumsum([len(p) for p in parts])[:-1]))
        sizes = np.array([len(p) for p in parts])
        reach.append((np.array(ends), np.concatenate(parts), starts, sizes))
    wanted = dark.ravel().copy()
    order = [0]
    while len(order) <= most:
        ends, under, starts, sizes = reach[order[-1]]
        score = np.add.reduceat(wanted[under], starts) / sizes
        score[np.isin(ends, order[-RECENT:])] = -np.inf
        best = int(np.argmax(score))
        if not score[best] > weight * ENOUGH:      # past this, another run muddies the picture
            break
        end = int(ends[best])
        wanted[runs[min(order[-1], end), max(order[-1], end)]] -= weight
        order.append(end)
    return order


def preview(order, count, thread_px):
    paper = np.ones(PREVIEW * PREVIEW, dtype=np.float32)
    radius = (PREVIEW - 1) / 2
    nails = nails_at(count, radius, radius)
    for a, b in zip(order, order[1:]):
        paper[pixels(nails[a], nails[b], PREVIEW)] *= 1 - min(1.0, thread_px)
    return Image.fromarray(np.rint(paper.reshape(PREVIEW, PREVIEW) * 255).astype(np.uint8))


def template(count, diameter):
    side = diameter + 2 * BORDER
    middle, radius = side / 2, diameter / 2
    size = min(3.0, 0.6 * math.pi * diameter / count)
    parts = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{side}mm" height="{side}mm" viewBox="0 0 {side} {side}">',
             f'<circle cx="{middle:g}" cy="{middle:g}" r="{radius:g}" fill="none" stroke="#999999" stroke-width="0.2"/>',
             f'<path d="M{middle - 5:g},{middle:g}h10M{middle:g},{middle - 5:g}v10" stroke="#999999" stroke-width="0.2"/>']
    for n, (x, y) in enumerate(nails_at(count, radius, middle)):
        angle = 360 * n / count
        out_x, out_y = math.sin(math.radians(angle)), -math.cos(math.radians(angle))
        tx, ty = x + out_x * 6, y + out_y * 6
        # Numbers run along the spoke and are never upside down.
        turn = angle - 90 if angle < 180 else angle - 270
        parts.append(f'<circle class="nail" cx="{x:.3f}" cy="{y:.3f}" r="0.6"/>')
        parts.append(f'<text x="{tx:.3f}" y="{ty:.3f}" font-size="{size:.2f}" font-family="sans-serif" '
                     f'text-anchor="middle" dominant-baseline="central" '
                     f'transform="rotate({turn:.2f} {tx:.3f} {ty:.3f})">{n + 1}</text>')
    return "\n".join([*parts, "</svg>"]) + "\n"


def instructions(order):
    rows = ["Nail 1 is at the top of the template; the numbers go clockwise.",
            "Tie the thread to the first nail below, then take it round each following nail in turn.", ""]
    for start in range(0, len(order), 10):
        rows.append(f"{start + 1}-{min(start + 10, len(order))}: " + " ".join(str(n + 1) for n in order[start:start + 10]))
    return "\n".join(rows) + "\n"


def write(path, settings, out):
    """Write the design ZIP and return the report."""
    count, most = int(settings.get("nails", 200)), int(settings.get("lines", 2500))
    diameter, thread = int(settings.get("diameter", 400)), float(settings.get("thread", 0.25))
    if math.pi * diameter / count < CLOSEST:
        raise Unsuitable(f"{count} nails on a {diameter} mm circle leave under {CLOSEST:g} mm between them",
                         "use fewer 'nails' or a larger 'diameter'")
    order = wind(darkness(path), count, most, OVERLAP * thread * WORK / diameter)
    if len(order) < 2:
        raise Unsuitable("the picture is too light to make a design",
                         "use a picture with clear dark areas, or a thinner 'thread'")
    nails = nails_at(count, diameter / 2, 0)
    length = sum(math.dist(nails[a], nails[b]) for a, b in zip(order, order[1:])) / 1000
    report = {"nails": count, "lines": len(order) - 1, "diameter_mm": diameter, "thread_mm": thread,
              "thread_metres": round(float(length), 1)}
    held = io.BytesIO()
    preview(order, count, thread * PREVIEW / diameter).save(held, "PNG")
    files = {"preview.png": held.getvalue(), "template.svg": template(count, diameter).encode(),
             "order.txt": instructions(order).encode(), "report.json": json.dumps(report, indent=2).encode()}
    with zipfile.ZipFile(out, "w") as archive:
        for name, data in files.items():
            # A fixed date keeps the same request giving the same bytes.
            archive.writestr(zipfile.ZipInfo(name, (1980, 1, 1, 0, 0, 0)), data, zipfile.ZIP_DEFLATED)
    return report
