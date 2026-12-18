"""Generate the WARP aperture logo (SVG + PNG) and social preview from code.

Inspired by the hand-formed wire aperture sketch: eight overlapping rounded-rectangle
wire loops rotated around a common center. Pure stdlib + Pillow.
"""
import math, os
from PIL import Image, ImageDraw, ImageFont, ImageFilter

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ASSETS = os.path.join(ROOT, 'assets')
os.makedirs(ASSETS, exist_ok=True)


def make_svg():
    S = 1024
    parts = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{S}" height="{S}" viewBox="0 0 {S} {S}">']
    parts.append('''<defs>
  <linearGradient id="bg" x1="0" y1="0" x2="1" y2="1"><stop offset="0" stop-color="#0b1220"/><stop offset="1" stop-color="#182233"/></linearGradient>
  <linearGradient id="wire" x1="0" y1="0" x2="1" y2="1"><stop offset="0" stop-color="#f4f7fb"/><stop offset="0.45" stop-color="#aeb8c6"/><stop offset="1" stop-color="#eef2f7"/></linearGradient>
  <filter id="glow" x="-30%" y="-30%" width="160%" height="160%"><feGaussianBlur stdDeviation="7"/></filter>
</defs>''')
    parts.append(f'<rect x="24" y="24" width="{S-48}" height="{S-48}" rx="210" fill="url(#bg)"/>')
    # soft glow layer
    parts.append('<g transform="translate(512,512)" opacity="0.35" filter="url(#glow)" fill="none" stroke="#9fc4ff" stroke-width="18">')
    for k in range(8):
        ang = k * 45
        w, h = 430 - 14 * (k % 2), 352
        parts.append(f'<rect x="{-w/2:.1f}" y="{-h/2:.1f}" width="{w}" height="{h}" rx="74" transform="rotate({ang})"/>')
    parts.append('</g>')
    for layer, (stroke, width, opacity) in enumerate([('#4c5665', 22, 1), ('#aeb9c7', 13, 1), ('url(#wire)', 8, 1)]):
        parts.append(f'<g transform="translate(512,512)" fill="none" stroke="{stroke}" stroke-width="{width}" opacity="{opacity}">')
        for k in range(8):
            ang = k * 45
            w, h = 430 - 14 * (k % 2), 352
            parts.append(f'<rect x="{-w/2:.1f}" y="{-h/2:.1f}" width="{w}" height="{h}" rx="74" transform="rotate({ang})"/>')
        parts.append('</g>')
    # center subtle aperture
    parts.append('<circle cx="512" cy="512" r="118" fill="#0b1220" opacity="0.55"/>')
    parts.append('<circle cx="512" cy="512" r="118" fill="none" stroke="#8e9aab" stroke-width="5" opacity="0.75"/>')
    parts.append('</svg>')
    open(os.path.join(ASSETS, 'logo.svg'), 'w', encoding='utf-8').write('\n'.join(parts))


def rounded_gradient(size):
    im = Image.new('RGBA', (size, size), (0, 0, 0, 0))
    # subtle diagonal gradient
    px = im.load()
    for y in range(size):
        for x in range(size):
            t = (x + y) / (2 * size)
            px[x, y] = (int(11 + 13 * t), int(18 + 16 * t), int(32 + 19 * t), 255)
    mask = Image.new('L', (size, size), 0)
    ImageDraw.Draw(mask).rounded_rectangle([24, 24, size - 24, size - 24], radius=210, fill=255)
    im.putalpha(mask)
    return im


def make_png():
    S = 1024
    im = rounded_gradient(S)
    # glow layer
    glow = Image.new('RGBA', (S, S), (0, 0, 0, 0)); gd = ImageDraw.Draw(glow)
    for k in range(8):
        layer = Image.new('RGBA', (S, S), (0, 0, 0, 0)); d = ImageDraw.Draw(layer)
        w, h = 430 - 14 * (k % 2), 352
        d.rounded_rectangle([S/2 - w/2, S/2 - h/2, S/2 + w/2, S/2 + h/2], radius=74, outline=(159, 196, 255, 110), width=22)
        glow = Image.alpha_composite(glow, layer.rotate(-k * 45, resample=Image.BICUBIC, center=(S/2, S/2)))
    glow = glow.filter(ImageFilter.GaussianBlur(10)); im = Image.alpha_composite(im, glow)
    for color, width in [((76, 86, 101, 255), 24), ((174, 185, 199, 255), 14), ((235, 241, 248, 255), 8), ((255, 255, 255, 220), 2)]:
        for k in range(8):
            layer = Image.new('RGBA', (S, S), (0, 0, 0, 0)); d = ImageDraw.Draw(layer)
            w, h = 430 - 14 * (k % 2), 352
            d.rounded_rectangle([S/2 - w/2, S/2 - h/2, S/2 + w/2, S/2 + h/2], radius=74, outline=color, width=width)
            if color[0] == 255:
                d.rounded_rectangle([S/2 - w/2 + 3, S/2 - h/2 + 3, S/2 + w/2 - 3, S/2 + h/2 - 3], radius=71, outline=color, width=width)
            im = Image.alpha_composite(im, layer.rotate(-k * 45, resample=Image.BICUBIC, center=(S/2, S/2)))
    # center lens
    lens = Image.new('RGBA', (S, S), (0, 0, 0, 0)); ld = ImageDraw.Draw(lens)
    ld.ellipse([S/2 - 118, S/2 - 118, S/2 + 118, S/2 + 118], fill=(11, 18, 32, 145), outline=(142, 154, 171, 200), width=6)
    im = Image.alpha_composite(im, lens)
    im.save(os.path.join(ASSETS, 'logo.png'))


def make_social():
    W, H = 1280, 640
    bg = Image.new('RGB', (W, H), (8, 13, 24)); d = ImageDraw.Draw(bg)
    for y in range(H):
        t = y / H; d.line([(0, y), (W, y)], fill=(int(8 + 10 * t), int(13 + 15 * t), int(24 + 20 * t)))
    logo = Image.open(os.path.join(ASSETS, 'logo.png')).resize((360, 360), Image.LANCZOS)
    bg.paste(logo, (80, 140), logo)
    try:
        fb = ImageFont.truetype(r'C:\Windows\Fonts\segoeuib.ttf', 76)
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
