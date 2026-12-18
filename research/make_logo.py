"""Generate the WARP wire-staple aperture logo (SVG + PNG) and social preview.

The mark is assembled from eight OPEN U-shaped, square-cornered wire staples
(unflattened staple geometry: two legs + crown, one side open), each rotated
around the centre like the hand-bent wire model. Pure stdlib + Pillow.
"""
import math, os
from PIL import Image, ImageDraw, ImageFont, ImageFilter

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ASSETS = os.path.join(ROOT, 'assets')
os.makedirs(ASSETS, exist_ok=True)

# One open square-cornered staple in unit coordinates (x right, y down).
# Path: inner leg tip -> outer crown -> long side -> short return leg.
STAPLE = [(-0.28, 0.06), (-0.34, -0.28), (-0.24, -0.36), (0.27, -0.32),
          (0.36, -0.22), (0.27, 0.25), (0.07, 0.25), (0.07, 0.08)]
ANGLES = [0, 45, 90, 135, 180, 225, 270, 315]
SCALE = 0.50


def rot(pt, deg, cx=0.0, cy=0.0):
    a = math.radians(deg); c, s = math.cos(a), math.sin(a)
    x, y = pt
    return (cx + c * x - s * y, cy + s * x + c * y)


def make_svg():
    S = 1024
    def polylines():
        out = []
        for k, ang in enumerate(ANGLES):
            pts = [rot((x * SCALE, y * SCALE), ang) for x, y in STAPLE]
            # tiny hand-assembled irregularity, deterministic
            pts = [(x * 1.0 + 0.004 * math.sin(k), y + 0.004 * math.cos(k * 1.7)) for x, y in pts]
            out.append(' '.join(f'{512 + x * 1024:.1f},{512 + y * 1024:.1f}' for x, y in pts))
        return out
    parts = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{S}" height="{S}" viewBox="0 0 {S} {S}">']
    parts.append('''<defs>
  <linearGradient id="bg" x1="0" y1="0" x2="1" y2="1"><stop offset="0" stop-color="#0b1220"/><stop offset="1" stop-color="#182233"/></linearGradient>
  <linearGradient id="wire" x1="0" y1="0" x2="1" y2="1"><stop offset="0" stop-color="#ffffff"/><stop offset="0.38" stop-color="#b8c2cf"/><stop offset="0.62" stop-color="#f1f5fa"/><stop offset="1" stop-color="#9aa6b6"/></linearGradient>
  <filter id="glow" x="-30%" y="-30%" width="160%" height="160%"><feGaussianBlur stdDeviation="6"/></filter>
</defs>''')
    parts.append(f'<rect x="22" y="22" width="{S-44}" height="{S-44}" rx="205" fill="url(#bg)"/>')
    parts.append('<g fill="none" stroke="#9fc4ff" stroke-width="20" opacity="0.35" filter="url(#glow)" stroke-linejoin="round" stroke-linecap="round">')
    for pts in polylines(): parts.append(f'<polyline points="{pts}"/>')
    parts.append('</g>')
    for stroke, width in [('#3f4a58', 25), ('#8e9bab', 17), ('url(#wire)', 11), ('#ffffff', 2.5)]:
        parts.append(f'<g fill="none" stroke="{stroke}" stroke-width="{width}" stroke-linejoin="round" stroke-linecap="round">')
        for pts in polylines(): parts.append(f'<polyline points="{pts}"/>')
        parts.append('</g>')
    parts.append('</svg>')
    open(os.path.join(ASSETS, 'logo.svg'), 'w', encoding='utf-8').write('\n'.join(parts))


def bg_tile(S):
    im = Image.new('RGBA', (S, S), (0, 0, 0, 0))
    px = im.load()
    for y in range(S):
        for x in range(S):
            t = (x + y) / (2 * S)
            px[x, y] = (int(11 + 13 * t), int(18 + 16 * t), int(32 + 20 * t), 255)
    mask = Image.new('L', (S, S), 0)
    ImageDraw.Draw(mask).rounded_rectangle([22, 22, S - 22, S - 22], radius=205, fill=255)
    im.putalpha(mask)
    return im


def wire_layer(S, color, width, glow=False):
    layer = Image.new('RGBA', (S, S), (0, 0, 0, 0)); d = ImageDraw.Draw(layer)
    for k, ang in enumerate(ANGLES):
        pts = []
        for x, y in STAPLE:
            rx, ry = rot((x * SCALE + 0.004 * math.sin(k), y * SCALE + 0.004 * math.cos(k * 1.7)), ang)
            pts.append((S / 2 + rx * S, S / 2 + ry * S))
        d.line(pts, fill=color, width=width, joint='curve')
        # round end caps
        r = width / 2
        for px, py in (pts[0], pts[-1]):
            d.ellipse([px - r, py - r, px + r, py + r], fill=color)
    return layer.filter(ImageFilter.GaussianBlur(6)) if glow else layer


def make_png():
    S = 1024
    im = bg_tile(S)
    im = Image.alpha_composite(im, wire_layer(S, (159, 196, 255, 110), 22, glow=True))
    for color, width in [((62, 73, 88, 255), 27), ((142, 156, 173, 255), 19), ((225, 232, 240, 255), 12), ((255, 255, 255, 220), 2)]:
        im = Image.alpha_composite(im, wire_layer(S, color, width))
    im.save(os.path.join(ASSETS, 'logo.png'))


def make_social():
    W, H = 1280, 640
    bg = Image.new('RGB', (W, H), (8, 13, 24)); d = ImageDraw.Draw(bg)
    for y in range(H):
        t = y / H; d.line([(0, y), (W, y)], fill=(int(8 + 10 * t), int(13 + 15 * t), int(24 + 20 * t)))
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
    d.text((494, 352), 'Vision  ·  Text  ·  Audio  ·  Video', font=ft, fill=(132, 158, 195))
    d.text((494, 430), 'Self-supervised latent prediction  ·  Open research prototype', font=ft, fill=(120, 135, 156))
    bg.save(os.path.join(ASSETS, 'social-preview.png'))


if __name__ == '__main__':
    make_svg(); make_png(); make_social()
    print('generated assets/logo.svg, assets/logo.png, assets/social-preview.png')
