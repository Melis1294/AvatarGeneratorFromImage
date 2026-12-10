"""Realistic-leaning procedural face texture with subtle subsurface & pore variation.

UV layout matches blender_avatar.py: planar front projection, u = 0.5 + x*0.55, v = 0.5 + z*0.55.
Eyes sit at v~0.546, brows v~0.67-0.71, nose tip v~0.40, mouth v~0.22.
"""
from PIL import Image, ImageDraw, ImageFilter


def _rgb(h):
    h = h.lstrip("#")
    return tuple(int(h[i:i + 2], 16) for i in (0, 2, 4))


def _mix(a, b, k):
    return tuple(max(0, min(255, int(a[i] * (1 - k) + b[i] * k))) for i in range(3))


def paint_face(p, size=1024):
    S = size * 2
    skin = _rgb(p.get("skin", "#d9a384"))
    hair = _rgb(p.get("hair", "#4a3626"))
    eye = _rgb(p.get("eyes", "#3b2a20"))
    eye_spacing = float(p.get("eye_spacing", 1.0))
    brow_thick = float(p.get("brow_thickness", 1.0))
    expression = p.get("expression", "neutral")

    dark = _mix(skin, (75, 32, 32), 0.45)
    light = _mix(skin, (255, 245, 238), 0.42)
    pink = _mix(skin, (215, 95, 102), 0.25)
    ink = _mix(hair, (16, 12, 12), 0.7)
    brow_c = _mix(hair, (20, 14, 12), 0.35)
    lipc = _mix(skin, (162, 74, 78), 0.42)

    img = Image.new("RGB", (S, S), skin)
    d = ImageDraw.Draw(img)

    def P(u, v):
        return (u * S, (1 - v) * S)

    def L(n):
        return n * S

    def blob(u, v, ru, rv, color, alpha, power=1.6):
        w, h = max(2, int(L(ru) * 2)), max(2, int(L(rv) * 2))
        g = Image.radial_gradient("L").resize((w, h), Image.BILINEAR)
        m = g.point(lambda x: int(255 * alpha * max(0.0, 1 - x / 255) ** power))
        x, y = P(u, v)
        img.paste(Image.new("RGB", (w, h), color), (int(x - w / 2), int(y - h / 2)), m)

    # Soft anatomical shading
    blob(0.5, 0.62, 0.24, 0.12, light, 0.12)
    for sx in (-1, 1):
        blob(0.5 + sx * 0.26 * eye_spacing, 0.33, 0.15, 0.11, pink, 0.22)
        blob(0.5 + sx * 0.185 * eye_spacing, 0.55, 0.12, 0.08, dark, 0.18)
    blob(0.5, 0.03, 0.42, 0.16, dark, 0.14)

    # Nose shading
    blob(0.5, 0.50, 0.02, 0.075, light, 0.16)
    for sx in (-1, 1):
        blob(0.5 + sx * 0.058, 0.435, 0.028, 0.058, dark, 0.16)
        blob(0.5 + sx * 0.025, 0.378, 0.013, 0.008, _mix(skin, (38, 16, 16), 0.65), 0.52)
    blob(0.5, 0.405, 0.032, 0.026, light, 0.22)
    blob(0.5, 0.350, 0.06, 0.024, dark, 0.22)

    # Realistic eye anatomy
    for sx in (-1, 1):
        cx, cy = P(0.5 + sx * 0.185 * eye_spacing, 0.546)
        a, b = L(0.082), L(0.044)

        def pt(x, y, cx=cx, cy=cy, a=a, b=b, sx=sx):
            return (cx + sx * x * a, cy + y * b)

        xs = [i / 20 - 1 for i in range(41)]
        up_lift = 0.06 if expression == "subtle_smile" else 0.0
        up = [pt(x, x * 0.18 - max(0, 1 - x * x) ** 0.65 - up_lift * max(0, 1 - x * x)) for x in xs]
        lo = [pt(x, x * 0.18 + max(0, 1 - x * x) ** 0.72 * 0.55) for x in xs]
        poly = up + lo[::-1]
        ox, oy = cx - a * 1.4, cy - b * 2.4
        w, h = int(a * 2.8), int(b * 4.2)
        mask = Image.new("L", (w, h), 0)
        ImageDraw.Draw(mask).polygon([(x - ox, y - oy) for x, y in poly], fill=255)
        layer = Image.new("RGB", (w, h), (238, 235, 232))
        ld = ImageDraw.Draw(layer)
        icx, icy, r = cx - ox, cy - oy + b * 0.04, b * 0.96
        ld.ellipse((icx - r, icy - r, icx + r, icy + r), fill=_mix(eye, (0, 0, 0), 0.42))
        r2 = r * 0.84
        ld.ellipse((icx - r2, icy - r2 + r * 0.03, icx + r2, icy + r2 + r * 0.03), fill=eye)
        r3 = r * 0.48
        ld.ellipse((icx - r3, icy - r3 + r * 0.16, icx + r3, icy + r3 + r * 0.16), fill=_mix(eye, (255, 255, 255), 0.22))
        r4 = r * 0.36
        ld.ellipse((icx - r4, icy - r4, icx + r4, icy + r4), fill=(10, 8, 8))
        hr = r * 0.16
        hx, hy = icx - r * 0.32, icy - r * 0.34
        ld.ellipse((hx - hr, hy - hr, hx + hr, hy + hr), fill=(250, 250, 252))
        img.paste(layer, (int(ox), int(oy)), mask)

        w1 = max(2, int(L(0.011)))
        d.line(up, fill=ink, width=w1, joint="curve")
        d.line(lo[6:36], fill=_mix(skin, (85, 42, 42), 0.45), width=max(1, int(L(0.0028))), joint="curve")
        d.line([(x, y - b * 0.55) for x, y in up[6:35]], fill=_mix(skin, (85, 42, 42), 0.3),
               width=max(1, int(L(0.0025))), joint="curve")

    # Natural eyebrows
    for sx in (-1, 1):
        for i in range(41):
            t = i / 40
            u = (1 - t) ** 2 * (0.5 + sx * 0.08 * eye_spacing) + 2 * (1 - t) * t * (0.5 + sx * 0.185 * eye_spacing) + t * t * (0.5 + sx * 0.30 * eye_spacing)
            v = (1 - t) ** 2 * 0.655 + 2 * (1 - t) * t * 0.705 + t * t * 0.668
            x, y = P(u, v)
            r = L(0.0135 * brow_thick) * (1 - 0.62 * t ** 1.3)
            d.ellipse((x - r, y - r * 0.85, x + r, y + r * 0.85), fill=brow_c)

    # Restrained lip shading (neutral or subtle smile)
    cx, cy = P(0.5, 0.222)
    wL, hh = L(0.082), L(0.048)
    smile_lift = 0.10 if expression == "subtle_smile" else 0.02

    def lp(x, y):
        return (cx + x * wL, cy - y * hh)

    xs = [i / 20 - 1 for i in range(41)]
    line = [lp(x, smile_lift * x * x) for x in xs]
    top = [lp(x, smile_lift * x * x + max(0, 1 - x * x) ** 0.55 * (0.26 + 0.10 * (1 - min(1, abs(x) / 0.35)))) for x in xs]
    bottom = [lp(x, smile_lift * x * x - max(0, 1 - x * x) ** 0.65 * 0.40) for x in xs]
    d.polygon(top + line[::-1], fill=_mix(lipc, (85, 28, 32), 0.14))
    d.polygon(line + bottom[::-1], fill=_mix(lipc, (255, 210, 210), 0.14))
    d.line(line, fill=_mix(lipc, (55, 18, 22), 0.55), width=max(2, int(L(0.0032))), joint="curve")
    blob(0.5, 0.205, 0.032, 0.009, (255, 255, 255), 0.14)

    img = img.filter(ImageFilter.GaussianBlur(radius=1.2))
    return img.resize((size, size), Image.LANCZOS)


if __name__ == "__main__":
    paint_face({"skin": "#d9a384", "hair": "#4a3626", "eyes": "#3b2a20"}).save("face_test.png")
