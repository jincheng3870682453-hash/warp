"""Generate the WARP wire-aperture logo (SVG + PNG) and social preview.

The mark is a camera-iris / pinwheel assembled from TEN identical OPEN staples
(upside-down U shapes: one straight bar + two legs, square corners), each one
rotated by 36 degrees around the centre.  This mirrors the hand-bent wire model:
many inverted-U wire staples stacked into a ten-bladed aperture.  Pure stdlib +
Pillow; the SVG is vector and the PNG is rendered with 2x supersampling.
"""
import math
import os

from PIL import Image, ImageDraw, ImageFilter, ImageFont

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ASSETS = os.path.join(ROOT, 'assets')
os.makedirs(ASSETS, exist_ok=True)

# ---------------------------------------------------------------------------
# Geometry of ONE inverted-U wire staple in the canonical (0 degree) pose.
# Units are arbitrary "wire model" pixels; +x is right, +y is down (SVG/Pillow).
# ---------------------------------------------------------------------------
N_STAPLES = 10
STEP_DEG = 360.0 / N_STAPLES          # 36 degrees between consecutive blades
DIST = 88.5                           # bar midpoint -> assembly centre
BAR_DEG = 53.0                        # bar orientation relative to radial line
BAR_LEN = 147.0                       # length of the crown (long side)
LEG_LEN = 64.0                        # length of each leg (short sides)
BEND_R = 9.0                          # centreline radius of the rounded bends
WIRE_W = 11.0                         # wire thickness (in wire-model units)
SCALE = 2.45                          # wire-model units -> 1024 canvas pixels
CANVAS = 1024
SUPERSAMPLE = 2
BG_MARGIN = 22
BG_RADIUS = 205

# Metallic tube shading: concentric strokes from the dark rim to the highlight.
WIRE_LAYERS = [
    (1.00, (37, 47, 62, 255)),        # dark steel rim
    (0.86, (92, 106, 124, 255)),      # outer bevel
    (0.70, (158, 171, 187, 255)),     # brushed steel
    (0.52, (211, 220, 232, 255)),     # bright silver
    (0.30, (246, 249, 253, 255)),     # specular core
]


def _rot(pt, deg, cx=0.0, cy=0.0):
    a = math.radians(deg)
    c, s = math.cos(a), math.sin(a)
    x, y = pt
    return (cx + c * x - s * y, cy + s * x + c * y)


def staple_points():
    """Centreline of the canonical staple: tipA -> bend A -> bar -> bend B -> tipB."""
    th = math.radians(BAR_DEG)
    v = (math.cos(th), math.sin(th))                 # along the bar
    u = (-math.sin(th), math.cos(th))                # along both legs (inward)
    mid = (DIST, 0.0)
    a = (mid[0] - 0.5 * BAR_LEN * v[0], mid[1] - 0.5 * BAR_LEN * v[1])
    b = (mid[0] + 0.5 * BAR_LEN * v[0], mid[1] + 0.5 * BAR_LEN * v[1])
    tip_a = (a[0] + LEG_LEN * u[0], a[1] + LEG_LEN * u[1])
    tip_b = (b[0] + LEG_LEN * u[0], b[1] + LEG_LEN * u[1])
    return [tip_a, a, b, tip_b]


def _unit(p, q):
    dx, dy = q[0] - p[0], q[1] - p[1]
    n = math.hypot(dx, dy)
    return (dx / n, dy / n)


def rounded_centerline(pts, radius=BEND_R, steps=10):
    """Sample a polyline with quadratic-Bezier fillets at every interior corner."""
    out = [pts[0]]
    for i in range(1, len(pts) - 1):
        cur, prv, nxt = pts[i], pts[i - 1], pts[i + 1]
        d_in = _unit(cur, prv)      # direction from corner back to previous point
        d_out = _unit(cur, nxt)     # direction from corner to next point
        cosang = max(-1.0, min(1.0, d_in[0] * d_out[0] + d_in[1] * d_out[1]))
        ang = math.acos(cosang)
        t = radius / math.tan(ang / 2.0)
        t = min(t, 0.45 * math.hypot(prv[0] - cur[0], prv[1] - cur[1]),
                0.45 * math.hypot(nxt[0] - cur[0], nxt[1] - cur[1]))
        p_in = (cur[0] + d_in[0] * t, cur[1] + d_in[1] * t)
        p_out = (cur[0] + d_out[0] * t, cur[1] + d_out[1] * t)
        out.append(p_in)
        for j in range(1, steps + 1):
            s = j / steps
            w0, w1, w2 = (1 - s) ** 2, 2 * (1 - s) * s, s ** 2
            out.append((w0 * p_in[0] + w1 * cur[0] + w2 * p_out[0],
                        w0 * p_in[1] + w1 * cur[1] + w2 * p_out[1]))
    out.append(pts[-1])
    return out


def canonical_path():
    pts = staple_points()
    cpts = rounded_centerline(pts)
    return pts, cpts


def rotated(points, deg, cx=0.0, cy=0.0):
    return [_rot(p, deg, cx, cy) for p in points]


def svg_path_d(points, cx, cy, scale):
    """SVG path using explicit Q fillets so SVG and raster share the geometry."""
    def P(pt):
        return f'{cx + pt[0] * scale:.1f},{cy + pt[1] * scale:.1f}'

    out = [f'M {P(points[0])}']
    for i in range(1, len(points) - 1):
        cur, prv, nxt = points[i], points[i - 1], points[i + 1]
        d_in = _unit(cur, prv)
        d_out = _unit(cur, nxt)
        cosang = max(-1.0, min(1.0, d_in[0] * d_out[0] + d_in[1] * d_out[1]))
        t = BEND_R / math.tan(math.acos(cosang) / 2.0)
        p_in = (cur[0] + d_in[0] * t, cur[1] + d_in[1] * t)
        p_out = (cur[0] + d_out[0] * t, cur[1] + d_out[1] * t)
        out.append(f'L {P(p_in)} Q {P(cur)} {P(p_out)}')
    out.append(f'L {P(points[-1])}')
    return ' '.join(out)


# ---------------------------------------------------------------------------
# SVG
# ---------------------------------------------------------------------------
def make_svg():
    S = CANVAS
    center = S / 2.0
    raw = staple_points()
    d = svg_path_d(raw, center, center, SCALE)
    wpx = WIRE_W * SCALE
    out = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{S}" height="{S}" viewBox="0 0 {S} {S}">']
    out.append(f'''<defs>
  <linearGradient id="bg" x1="0" y1="0" x2="1" y2="1"><stop offset="0" stop-color="#0b1220"/><stop offset="1" stop-color="#182233"/></linearGradient>
  <linearGradient id="wire" x1="0.1" y1="0.05" x2="0.9" y2="0.95"><stop offset="0" stop-color="#ffffff"/><stop offset="0.30" stop-color="#e7edf5"/><stop offset="0.52" stop-color="#b9c5d4"/><stop offset="0.70" stop-color="#eef3f9"/><stop offset="0.88" stop-color="#9fadbe"/><stop offset="1" stop-color="#d7e0ea"/></linearGradient>
  <filter id="glow" x="-25%" y="-25%" width="150%" height="150%"><feGaussianBlur stdDeviation="{7.5 * SCALE:.1f}"/></filter>
  <filter id="soft" x="-20%" y="-20%" width="140%" height="140%"><feGaussianBlur stdDeviation="{2.6 * SCALE:.1f}"/></filter>
</defs>''')
    # rounded-square badge background
    out.append(f'<rect x="{BG_MARGIN}" y="{BG_MARGIN}" width="{S - 2 * BG_MARGIN}" height="{S - 2 * BG_MARGIN}" rx="{BG_RADIUS}" fill="url(#bg)"/>')

    # soft blue backlight behind the whole assembly
    out.append(f'<g fill="none" stroke="#8fbcff" stroke-width="{wpx + 3:.1f}" opacity="0.30" filter="url(#glow)" stroke-linejoin="round" stroke-linecap="round">')
    for k in range(N_STAPLES):
        out.append(f'  <path d="{d}" transform="rotate({k * STEP_DEG:.0f} {center:.0f} {center:.0f})"/>')
    out.append('</g>')

    # ten staples, each drawn as a separate layer: ambient contact shadow first,
    # then the bevel / brushed steel / silver / specular concentric strokes.
    # Later staples cover earlier ones at crossings, which gives clean over/under depth.
    for k in range(N_STAPLES):
        deg = k * STEP_DEG
        rot_attr = f'rotate({deg:.0f} {center:.0f} {center:.0f})'
        out.append(f'<g transform="{rot_attr}">')
        out.append(f'  <path d="{d}" fill="none" stroke="#01050c" stroke-opacity="0.58" stroke-width="{wpx + 3.0:.1f}" stroke-linejoin="round" stroke-linecap="round" filter="url(#soft)"/>')
        for frac, rgb in WIRE_LAYERS[:-1]:
            out.append(f'  <path d="{d}" fill="none" stroke="#{rgb[0]:02x}{rgb[1]:02x}{rgb[2]:02x}" stroke-width="{wpx * frac:.1f}" stroke-linejoin="round" stroke-linecap="round"/>')
        out.append(f'  <path d="{d}" fill="none" stroke="url(#wire)" stroke-width="{wpx * WIRE_LAYERS[-1][0]:.1f}" stroke-linejoin="round" stroke-linecap="round"/>')
        out.append('</g>')
    out.append('</svg>')
    with open(os.path.join(ASSETS, 'logo.svg'), 'w', encoding='utf-8', newline='\n') as fh:
        fh.write('\n'.join(out) + '\n')


# ---------------------------------------------------------------------------
# PNG (2x supersampled)
# ---------------------------------------------------------------------------
def _gradient_tile(size):
    """Diagonal navy gradient at low resolution, resized up (fast, pure Pillow)."""
    small = 96
    tile = Image.new('RGBA', (small, small))
    px = tile.load()
    c0, c1 = (11, 18, 32), (24, 34, 51)
    for y in range(small):
        for x in range(small):
            t = (x + y) / (2.0 * (small - 1))
            px[x, y] = (round(c0[0] + (c1[0] - c0[0]) * t),
                        round(c0[1] + (c1[1] - c0[1]) * t),
                        round(c0[2] + (c1[2] - c0[2]) * t), 255)
    return tile.resize((size, size), Image.BICUBIC)


def _stroke(layer, pts, color, width):
    d = ImageDraw.Draw(layer)
    d.line(pts, fill=color, width=int(width), joint='curve')
    r = width / 2.0
    for px, py in (pts[0], pts[-1]):
        d.ellipse([px - r, py - r, px + r, py + r], fill=color)
    return layer


def make_png():
    ss = SUPERSAMPLE
    size = CANVAS * ss
    center = size / 2.0
    scale = SCALE * ss
    raw = staple_points()
    cpts = rounded_centerline(raw)
    wpx = WIRE_W * scale

    # rounded-square gradient badge
    bg = _gradient_tile(size)
    mask = Image.new('L', (size, size), 0)
    ImageDraw.Draw(mask).rounded_rectangle(
        [BG_MARGIN * ss, BG_MARGIN * ss, size - BG_MARGIN * ss - 1, size - BG_MARGIN * ss - 1],
        radius=BG_RADIUS * ss, fill=255)
    bg.putalpha(mask)
    im = bg

    # blue backlight behind the whole assembly
    glow = Image.new('RGBA', (size, size), (0, 0, 0, 0))
    for k in range(N_STAPLES):
        pts = [(center + x * scale, center + y * scale) for x, y in rotated(cpts, k * STEP_DEG)]
        _stroke(glow, pts, (143, 188, 255, 112), wpx + 3 * scale)
    glow = glow.filter(ImageFilter.GaussianBlur(radius=9.0 * scale))
    im = Image.alpha_composite(im, glow)

    # ten individual staples, each with contact shadow + metallic tube shading
    for k in range(N_STAPLES):
        pts = [(center + x * scale, center + y * scale) for x, y in rotated(cpts, k * STEP_DEG)]

        shadow = Image.new('RGBA', (size, size), (0, 0, 0, 0))
        spts = [(x + 1.5 * scale, y + 2.3 * scale) for x, y in pts]
        _stroke(shadow, spts, (1, 5, 12, 170), wpx + 1.0 * scale)
        shadow = shadow.filter(ImageFilter.GaussianBlur(radius=2.3 * scale))
        im = Image.alpha_composite(im, shadow)

        wire = Image.new('RGBA', (size, size), (0, 0, 0, 0))
        for frac, color in WIRE_LAYERS:
            _stroke(wire, pts, color, wpx * frac)
        im = Image.alpha_composite(im, wire)

    final = im.resize((CANVAS, CANVAS), Image.LANCZOS)
    final.save(os.path.join(ASSETS, 'logo.png'))


# ---------------------------------------------------------------------------
# Social preview card
# ---------------------------------------------------------------------------
def make_social():
    W, H = 1280, 640
    bg = Image.new('RGB', (W, H), (8, 13, 24))
    d = ImageDraw.Draw(bg)
    for y in range(H):
        t = y / H
        d.line([(0, y), (W, y)], fill=(int(8 + 10 * t), int(13 + 15 * t), int(24 + 20 * t)))
    logo = Image.open(os.path.join(ASSETS, 'logo.png')).resize((380, 380), Image.LANCZOS)
    bg.paste(logo, (70, 130), logo)
    try:
        fb = ImageFont.truetype(r'C:\Windows\Fonts\segoeuib.ttf', 74)
        fs = ImageFont.truetype(r'C:\Windows\Fonts\segoeui.ttf', 34)
        ft = ImageFont.truetype(r'C:\Windows\Fonts\segoeui.ttf', 26)
    except Exception:
        fb = fs = ft = ImageFont.load_default()
    d.text((490, 190), 'WARP / WARPJEPA', font=fb, fill=(242, 246, 252))
    d.text((494, 300), 'Joint-Embedding Predictive Architectures', font=fs, fill=(185, 198, 216))
    d.text((494, 352), 'Vision  \u00b7  Text  \u00b7  Audio  \u00b7  Video', font=ft, fill=(132, 158, 195))
    d.text((494, 430), 'Self-supervised latent prediction  \u00b7  Open research prototype', font=ft, fill=(120, 135, 156))
    bg.save(os.path.join(ASSETS, 'social-preview.png'))


if __name__ == '__main__':
    make_svg()
    make_png()
    make_social()
    print('generated assets/logo.svg, assets/logo.png, assets/social-preview.png')
