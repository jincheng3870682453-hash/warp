"""Generate JEPA Engine logo (hexagon J-arrow badge), SVG source, and the motion puzzle."""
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


def font(size, *, mono=False):
    names = ('consolab.ttf', 'DejaVuSansMono-Bold.ttf', 'Courier New Bold.ttf') if mono else (
        'arialbd.ttf', 'Arial Bold.ttf', 'DejaVuSans-Bold.ttf', 'LiberationSans-Bold.ttf')
    for name in names:
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            pass
    raise OSError(f'Install one of these fonts to render the launch cards: {names}')


PAPER = '#F7F5ED'
INK = '#101412'
BLUE = '#124CE5'
FIELD = '#11171D'
MARK = '#FFDC56'


def card(logo, headline):
    im = Image.new('RGB', (1280, 640), PAPER)
    draw = ImageDraw.Draw(im)
    badge = logo.convert('RGBA').resize((56, 56), Image.LANCZOS)
    im.paste(badge, (973, 38), badge)
    draw.text((1042, 66), 'JEPA Engine', font=font(29), anchor='lm', fill=INK)
    draw.text((48, 63), headline, font=font(62), anchor='lm', fill=INK)
    draw.line((50, 122, 1230, 122), fill=INK, width=2)
    return im


def clips():
    """An independent illustration from the paired video generator. No model is run."""
    from mjepa.forks import frames
    from mjepa.world import World

    world = World(seed=311608, mu=0, e=1, bg_persist=0, bg_fresh=0, vscale=1)
    video = []
    for batch in frames(world, 256, range(-2, 9), 'acceleration', paired=True):
        pixels = batch[[61, 317], 0].numpy()
        video.append([Image.fromarray(np.rint(frame * 255).astype('uint8')) for frame in pixels])
    assert [i for i, (a, b) in enumerate(video) if a.tobytes() == b.tobytes()] == [1, 2]
    return video


def panel(im, source, box, x, y, scale, reference):
    # Use the same crop and ruler in both rows. No per-frame tracking or recentering.
    l, t, r, b = box
    w, h = (r - l) * scale, (b - t) * scale
    ref = round((reference - l + 0.5) * scale)
    pic = Image.new('RGB', (w, h), FIELD)
    draw = ImageDraw.Draw(pic)
    for offset in range(0, w, scale):
        draw.line((offset, 0, offset, h), fill='#1D252E')
    draw.line((ref, 0, ref, h), fill='#7F713D', width=2)
    alpha = source.crop(box).resize((w, h), Image.BICUBIC)
    pic.paste('#FFFFFF', (0, 0, w, h), alpha)
    for edge, direction in ((0, 1), (h - 1, -1)):
        draw.polygon([(ref - 7, edge), (ref + 7, edge), (ref, edge + direction * 10)], fill=MARK)
    im.paste(pic, (x, y))


def build_social(logo, video):
    im = card(logo, 'Which ball turns back?')
    draw = ImageDraw.Draw(im)
    for col, pair in enumerate(video[:3]):
        x = 136 + col * 368
        draw.text((x + 178, 157), f'FRAME  {col + 1}', anchor='mm', font=font(26, mono=True), fill=INK)
        for row, frame in enumerate(pair):
            y = 191 + row * 201
            if col == 0:
                draw.text((76, y + 92), 'AB'[row], anchor='mm', font=font(58), fill=BLUE)
            panel(im, frame, (25, 16, 42, 25), x, y, 21, 33)
    return im


def save_replay(logo, video, dest):
    frames_out = []
    for step, pair in enumerate(video[2:]):
        im = card(logo, 'B turns back.')
        draw = ImageDraw.Draw(im)
        draw.text((881, 67), 'LAST INPUT' if step == 0 else f'+{step} FRAME' + ('S' if step > 1 else ''),
                  font=font(27, mono=True), fill=BLUE, anchor='rm')
        for row, frame in enumerate(pair):
            y = 155 + row * 234
            draw.text((76, y + 108), 'AB'[row], anchor='mm', font=font(58), fill=BLUE)
            panel(im, frame, (0, 15, 64, 28), 136, y, 17, 33)
        frames_out.append(im)
    frames_out[0].save(dest, save_all=True, append_images=frames_out[1:], loop=0,
                       duration=[750] + [260] * 7 + [1900], disposal=1)


def launch_art(logo, dest):
    video = clips()
    build_social(logo, video).save(dest / 'social-preview.png', optimize=True)
    save_replay(logo, video, dest / 'turnback.gif')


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
    launch_art(logo, ASSETS)
    print('Wrote assets/logo.png, assets/logo.svg, assets/social-preview.png, assets/turnback.gif')


if __name__ == '__main__':
    import sys

    if not __package__:
        sys.path.insert(0, str(ROOT))
    main()
