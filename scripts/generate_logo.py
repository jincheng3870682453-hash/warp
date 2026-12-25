"""Generate JEPA Engine logo (hexagon J-arrow badge), SVG source, and GitHub social preview."""
import math
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parent.parent
ASSETS = ROOT / 'assets'
S = 4  # supersampling factor

HEX_PTS = [(512, 68), (898, 290), (898, 734), (512, 956), (126, 734), (126, 290)]
HEX_RADIUS = 34
C1 = (37, 99, 235)    # #2563EB
C2 = (6, 182, 212)    # #06B6D4


def sc(v):
    return int(round(v * S))


def pts_scaled(pts):
    return [(sc(x), sc(y)) for x, y in pts]


def build_logo(size=1024):
    N = size * S
    k = size / 1024.0
    yy, xx = np.mgrid[0:N, 0:N].astype(np.float32)
    t = ((xx / N) + (yy / N)) / 2.0
    grad = (np.array(C1, dtype=np.float32)[None, None, :] * (1 - t[..., None])
            + np.array(C2, dtype=np.float32)[None, None, :] * t[..., None]).astype(np.uint8)
    grad_im = Image.fromarray(np.dstack([grad, np.full(t.shape, 255, dtype=np.uint8)]), 'RGBA')

    mask = Image.new('L', (N, N), 0)
    dm = ImageDraw.Draw(mask)
    hexpts = [(x * k, y * k) for x, y in HEX_PTS]
    r_hex = HEX_RADIUS * k
    ppts = [(sc(x), sc(y)) for x, y in hexpts]
    dm.polygon(ppts, fill=255)
    dm.line(ppts + [ppts[0]], fill=255, width=sc(2 * r_hex), joint='curve')
    for x, y in hexpts:
        rr = sc(r_hex)
        dm.ellipse([sc(x) - rr, sc(y) - rr, sc(x) + rr, sc(y) + rr], fill=255)

    im = Image.new('RGBA', (N, N), (0, 0, 0, 0))
    im.paste(grad_im, (0, 0), mask)
    d = ImageDraw.Draw(im)

    # Monogram J hook with smooth bottom arc
    cx_arc, cy_arc, rad = 440 * k, 640 * k, 155 * k
    ang = [math.radians(a) for a in np.linspace(0, 180, 64)]
    hook_pts = [(cx_arc + rad * math.cos(a), cy_arc + rad * math.sin(a)) for a in ang]
    path = [(595 * k, 300 * k), (595 * k, 640 * k)] + hook_pts[1:]
    d.line([(sc(x), sc(y)) for x, y in path], fill='#FFFFFF', width=sc(112 * k), joint='curve')
    for px, py in [path[0], path[-1]]:
        rr = sc(56 * k)
        d.ellipse([sc(px) - rr, sc(py) - rr, sc(px) + rr, sc(py) + rr], fill='#FFFFFF')

    # Top bar and prediction arrowhead
    d.rounded_rectangle([sc(345 * k), sc(244 * k), sc(690 * k), sc(356 * k)],
                        radius=sc(28 * k), fill='#FFFFFF')
    d.polygon(pts_scaled([(665 * k, 196 * k), (846 * k, 300 * k), (665 * k, 404 * k)]), fill='#FFFFFF')
    return im.resize((size, size), Image.LANCZOS)


def load_font(names, size):
    for n in names:
        try:
            return ImageFont.truetype(f'C:/Windows/Fonts/{n}', size)
        except Exception:
            continue
    return ImageFont.load_default()


def build_social(logo):
    W, H = 1280, 640
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    r = np.sqrt(((xx - 380) / 700.0) ** 2 + ((yy - 320) / 420.0) ** 2)
    glow = np.clip(1.0 - r, 0, 1)[..., None]
    base = np.array([11, 18, 32], dtype=np.float32)
    tint = np.array([30, 58, 138], dtype=np.float32) * 0.55
    rgb = (base[None, None, :] * (1 - 0.6 * glow) + tint[None, None, :] * (0.6 * glow)).astype(np.uint8)
    im = Image.fromarray(np.dstack([rgb, np.full((H, W), 255, dtype=np.uint8)]), 'RGBA')

    lg = logo.resize((336, 336), Image.LANCZOS)
    im.paste(lg, (92, 152), lg)
    d = ImageDraw.Draw(im)

    f_title = load_font(['segoeuib.ttf', 'arialbd.ttf'], 88)
    f_cn = load_font(['msyhbd.ttc', 'msyh.ttc'], 46)
    f_sub = load_font(['msyh.ttc', 'segoeui.ttf'], 28)
    f_mono = load_font(['consola.ttf', 'arial.ttf'], 23)

    d.text((464, 168), 'JEPA Engine', fill='#F8FAFC', font=f_title)
    d.text((468, 290), '通用 JEPA 引擎', fill='#22D3EE', font=f_cn)
    d.text((470, 362), '研发测试阶段 · 已完成初步测试', fill='#CBD5E1', font=f_sub)
    d.text((470, 448), 'Pure-MSE  ·  Residual Dual-Stream  ·  Self-Calibration', fill='#94A3B8', font=f_mono)
    return im


def write_svg(path):
    pts = ' '.join(f'{x},{y}' for x, y in HEX_PTS)
    svg = f'''<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1024 1024" width="1024" height="1024">
  <defs>
    <linearGradient id="hexGrad" x1="0%" y1="0%" x2="100%" y2="100%">
      <stop offset="0%" stop-color="#2563EB"/>
      <stop offset="100%" stop-color="#06B6D4"/>
    </linearGradient>
  </defs>
  <polygon points="{pts}" fill="url(#hexGrad)" stroke="url(#hexGrad)" stroke-width="68" stroke-linejoin="round"/>
  <path d="M 595 300 L 595 640 A 155 155 0 0 1 285 640" fill="none" stroke="#FFFFFF" stroke-width="112" stroke-linecap="round" stroke-linejoin="round"/>
  <rect x="345" y="244" width="345" height="112" rx="28" fill="#FFFFFF"/>
  <polygon points="665,196 846,300 665,404" fill="#FFFFFF"/>
</svg>
'''
    path.write_text(svg, encoding='utf-8')


def main():
    ASSETS.mkdir(parents=True, exist_ok=True)
    logo = build_logo(1024)
    logo.save(ASSETS / 'logo.png')
    write_svg(ASSETS / 'logo.svg')
    build_social(logo).save(ASSETS / 'social-preview.png')
    print('Wrote assets/logo.png, assets/logo.svg, assets/social-preview.png')


if __name__ == '__main__':
    main()
