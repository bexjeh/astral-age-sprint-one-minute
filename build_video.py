#!/usr/bin/env python3
"""Build the Astral Age pilot video: 40 s, 1080x1920, 24 fps, 8 scenes.

Everything is drawn procedurally with numpy + PIL (no borrowed art, no stock,
no real people): nebula skies, chrome geometry, glowing sigils, crystals and
one original hooded traveller who opens the video and returns at the end.
Frames are piped as raw video to ffmpeg; the synth-pad soundtrack is generated
with numpy and muxed as AAC. Run: python3 build_video.py
Outputs: video.mp4 (in this directory).
"""
import math
import os
import subprocess
import sys
import wave

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

W, H = 1080, 1920
FPS = 24
DUR = 40
SCENE_LEN = 5
N_SCENES = 8
FADE_FRAMES = 12  # dissolve between scenes, half a second at 24 fps
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "video.mp4")
AUDIO = os.path.join(os.path.dirname(os.path.abspath(__file__)), "audio.wav")

# ---------------------------------------------------------------- helpers

def smooth_noise(rng, scale=24, blur=40):
    """Soft cloudy field in [0, 1], full frame."""
    small = rng.random((H // scale, W // scale)).astype(np.float32)
    img = Image.fromarray((small * 255).astype(np.uint8))
    img = img.resize((W, H), Image.BICUBIC).filter(ImageFilter.GaussianBlur(blur))
    return np.asarray(img).astype(np.float32) / 255.0


def vgrad(top, bottom):
    """Vertical gradient, returns float32 HxWx3 in 0..255."""
    t = np.linspace(0, 1, H, dtype=np.float32)[:, None, None]
    top = np.array(top, dtype=np.float32)
    bottom = np.array(bottom, dtype=np.float32)
    grad = top[None, None, :] * (1 - t) + bottom[None, None, :] * t
    return np.repeat(grad, W, axis=1)


def add_blob(base, cx, cy, r, color, strength=1.0):
    """Add a soft radial glow blob to a float32 HxWx3 image."""
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    d2 = ((xx - cx) / r) ** 2 + ((yy - cy) / (r * 1.4)) ** 2
    fall = np.exp(-d2 * 2.2)[..., None]
    return base + fall * np.array(color, dtype=np.float32)[None, None, :] * strength


def nebula_bg(rng, top, bottom, blobs):
    """Sky: vertical gradient + coloured nebula blobs + dark vignette."""
    base = vgrad(top, bottom)
    for (cx, cy, r, color, s) in blobs:
        base = add_blob(base, cx, cy, r, color, s)
    clouds = smooth_noise(rng, scale=18, blur=60)
    tint = np.array([150, 90, 190], dtype=np.float32)[None, None, :]
    base = base * 0.82 + clouds[..., None] * tint * 0.35
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    vig = 1.0 - 0.28 * (((xx - W / 2) / (W / 2)) ** 2 + ((yy - H / 2) / (H / 2)) ** 2)
    return np.clip(base * np.clip(vig, 0.55, 1.0)[..., None], 0, 255)


def star_layer(rng, n, bright=1.0):
    """Transparent RGBA star layer as a float32 HxWx4 array."""
    layer = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    d = ImageDraw.Draw(layer)
    for _ in range(n):
        x = float(rng.integers(0, W))
        y = float(rng.integers(0, H * 3 // 4))
        r = float(rng.choice([1, 1, 1, 2, 2, 3]))
        a = int(rng.integers(120, 255) * bright)
        warm = rng.random() < 0.25
        col = (255, 220, 170, a) if warm else (210, 230, 255, a)
        d.ellipse([x - r, y - r, x + r, y + r], fill=col)
        if r >= 2.5:
            d.line([x - r * 3, y, x + r * 3, y], fill=(255, 255, 255, a // 2), width=1)
            d.line([x, y - r * 3, x, y + r * 3], fill=(255, 255, 255, a // 2), width=1)
    return np.asarray(layer).astype(np.float32)


def blend_over(base, overlay):
    """Alpha-composite a float32 RGBA overlay onto a float32 RGB base."""
    a = (overlay[..., 3:4] / 255.0)
    return base * (1 - a) + overlay[..., :3] * a


def draw_traveller(cx, feet_y, scale, cloak, rim, staff=True, orb=(140, 240, 255)):
    """Original hooded traveller silhouette on a transparent RGBA layer.

    cx: centre x, feet_y: ground y, scale: figure height in px.
    Returns an RGBA PIL image the size of the frame.
    """
    layer = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    d = ImageDraw.Draw(layer)
    h = float(scale)
    shoulder_y = feet_y - h * 0.82
    head_y = feet_y - h * 0.94
    # cloak: flared robe
    d.polygon([
        (cx - h * 0.10, shoulder_y), (cx + h * 0.10, shoulder_y),
        (cx + h * 0.30, feet_y), (cx - h * 0.30, feet_y),
    ], fill=cloak)
    # shoulders / arms hint
    d.ellipse([cx - h * 0.13, shoulder_y - h * 0.05,
               cx + h * 0.13, shoulder_y + h * 0.10], fill=cloak)
    # hood: pointed cowl
    d.polygon([
        (cx - h * 0.085, head_y + h * 0.06), (cx + h * 0.085, head_y + h * 0.06),
        (cx, head_y - h * 0.13),
    ], fill=cloak)
    d.ellipse([cx - h * 0.075, head_y - h * 0.03,
               cx + h * 0.075, head_y + h * 0.09], fill=cloak)
    # face shadow with two faint glowing eyes
    d.ellipse([cx - h * 0.045, head_y, cx + h * 0.045, head_y + h * 0.055],
              fill=(5, 5, 12, 255))
    for dx in (-0.02, 0.02):
        d.ellipse([cx + dx * h - 3, head_y + h * 0.022,
                   cx + dx * h + 3, head_y + h * 0.028], fill=(170, 240, 255, 255))
    # rim light on the cloak edge
    d.line([cx + h * 0.10, shoulder_y, cx + h * 0.30, feet_y],
           fill=rim, width=4)
    d.line([cx - h * 0.085, head_y + h * 0.06, cx, head_y - h * 0.13],
           fill=rim, width=3)
    if staff:
        sx = cx + h * 0.24
        d.line([sx, feet_y - h * 1.02, sx, feet_y], fill=(30, 20, 45, 255), width=7)
        d.ellipse([sx - h * 0.045, feet_y - h * 1.10, sx + h * 0.045, feet_y - h * 1.01],
                  fill=orb + (255,))
        glow = Image.new("RGBA", (W, H), (0, 0, 0, 0))
        gd = ImageDraw.Draw(glow)
        gd.ellipse([sx - h * 0.11, feet_y - h * 1.17, sx + h * 0.11, feet_y - h * 0.94],
                   fill=orb + (90,))
        layer = Image.alpha_composite(glow.filter(ImageFilter.GaussianBlur(18)), layer)
    return layer


def chrome_poly(draw, pts, base_col, hi_col):
    """Flat chrome polygon with a bright top edge."""
    draw.polygon(pts, fill=base_col)
    draw.line(pts + [pts[0]], fill=hi_col, width=3)


def sigil_layer(size, color, rings=3):
    """Glowing rune circle (concentric rings, ticks, glyph bars) on RGBA."""
    img = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    d = ImageDraw.Draw(img)
    c = size // 2
    for k in range(rings):
        r = size * (0.48 - k * 0.13)
        d.ellipse([c - r, c - r, c + r, c + r], outline=color + (230,), width=5)
    for k in range(24):
        ang = 2 * math.pi * k / 24
        r0 = size * 0.36
        r1 = size * 0.48 if k % 3 == 0 else size * 0.42
        d.line([c + r0 * math.cos(ang), c + r0 * math.sin(ang),
                c + r1 * math.cos(ang), c + r1 * math.sin(ang)],
               fill=color + (200,), width=4)
    for k in range(8):
        ang = 2 * math.pi * k / 8 + 0.4
        r = size * 0.24
        x0, y0 = c + r * math.cos(ang), c + r * math.sin(ang)
        d.line([x0 - 14, y0, x0 + 14, y0], fill=color + (220,), width=5)
        d.line([x0, y0 - 14, x0, y0 + 14], fill=color + (220,), width=5)
    return img


def crystal(draw, cx, cy, w, h, col, hi):
    """Faceted crystal: tall polygon with a bright facet line."""
    pts = [(cx, cy - h), (cx + w, cy - h * 0.25), (cx + w * 0.55, cy + h * 0.55),
           (cx - w * 0.55, cy + h * 0.55), (cx - w, cy - h * 0.25)]
    draw.polygon(pts, fill=col)
    draw.polygon([(cx, cy - h), (cx + w, cy - h * 0.25),
                  (cx + w * 0.55, cy + h * 0.55), (cx, cy + h * 0.35)], fill=hi)
    draw.line(pts + [pts[0]], fill=(255, 255, 255, 160), width=2)


# ---------------------------------------------------------------- scenes
# Each scene returns (base_rgb_float32, stars_a, stars_b, overlay_pil, motion)
# motion(frame_index_in_scene, pil_frame) -> pil_frame, applied per frame.

def scene_planet(rng):
    base = nebula_bg(rng, (8, 6, 34), (48, 16, 72), [
        (760, 420, 420, (190, 70, 150), 0.85),
        (220, 900, 380, (60, 90, 200), 0.7),
        (540, 1500, 420, (150, 60, 140), 0.55),
    ])
    # ringed planet, upper third
    layer = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    d = ImageDraw.Draw(layer)
    px, py, pr = 700, 430, 210
    d.ellipse([px - pr, py - pr, px + pr, py + pr], fill=(235, 190, 160, 255))
    d.ellipse([px - pr, py - pr, px + pr, py + pr], outline=(255, 230, 200, 255), width=4)
    for k, a in enumerate([70, 55, 40]):
        d.arc([px - pr - 90 - k * 26, py - 60 - k * 10, px + pr + 90 + k * 26, py + 60 + k * 10],
              start=195, end=345, fill=(255, 210, 170, a + 120), width=10)
    base = blend_over(base, np.asarray(layer).astype(np.float32))
    # ridge ground
    g = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    gd = ImageDraw.Draw(g)
    gd.polygon([(0, 1920), (0, 1560), (300, 1480), (620, 1560), (900, 1500), (1080, 1580), (1080, 1920)],
               fill=(12, 8, 30, 255))
    base = blend_over(base, np.asarray(g).astype(np.float32))
    trav = draw_traveller(540, 1620, 620, (10, 8, 26, 255), (150, 220, 255, 220))
    base = blend_over(base, np.asarray(trav).astype(np.float32))
    sig = sigil_layer(420, (255, 200, 120))
    return base, star_layer(rng, 500), star_layer(rng, 500), sig, ("sigil_sky", sig)


def scene_bridge(rng):
    base = nebula_bg(rng, (6, 8, 40), (30, 10, 60), [
        (540, 300, 460, (90, 60, 190), 0.8),
        (150, 1300, 380, (200, 70, 120), 0.55),
        (950, 1100, 340, (50, 140, 190), 0.6),
    ])
    layer = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    d = ImageDraw.Draw(layer)
    # chrome bridge: perspective slabs
    for k in range(7):
        y0 = 900 + k * 130
        w0 = 120 + k * 90
        chrome_poly(d, [(540 - w0, y0), (540 + w0, y0),
                        (540 + w0 + 60, y0 + 90), (540 - w0 - 60, y0 + 90)],
                    (70, 75, 110, 255), (200, 220, 255, 255))
    d.polygon([(0, 1920), (0, 1700), (1080, 1700), (1080, 1920)], fill=(10, 8, 28, 255))
    base = blend_over(base, np.asarray(layer).astype(np.float32))
    trav = draw_traveller(540, 1180, 430, (10, 8, 26, 255), (150, 220, 255, 220))
    base = blend_over(base, np.asarray(trav).astype(np.float32))
    return base, star_layer(rng, 650), star_layer(rng, 650), None, ("none", None)


def scene_portal(rng):
    base = nebula_bg(rng, (20, 6, 44), (60, 18, 80), [
        (540, 900, 520, (220, 90, 170), 0.9),
        (200, 300, 360, (80, 80, 210), 0.6),
        (900, 1600, 380, (60, 160, 190), 0.5),
    ])
    sig = sigil_layer(900, (255, 190, 110))
    sig_big = sig.resize((900, 900))
    glow = sig_big.filter(ImageFilter.GaussianBlur(24))
    glow_full = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    glow_full.paste(glow, (90, 480), glow)
    base = blend_over(base, np.asarray(glow_full).astype(np.float32) * 0.5)
    layer = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    layer.paste(sig_big, (90, 480), sig_big)
    base = blend_over(base, np.asarray(layer).astype(np.float32))
    trav = draw_traveller(540, 1560, 520, (10, 8, 26, 255), (255, 200, 120, 230))
    base = blend_over(base, np.asarray(trav).astype(np.float32))
    return base, star_layer(rng, 450), star_layer(rng, 450), sig_big, ("sigil_spin", sig_big)


def scene_crystals(rng):
    base = nebula_bg(rng, (10, 8, 46), (52, 14, 66), [
        (300, 500, 420, (200, 60, 160), 0.8),
        (820, 900, 420, (40, 150, 200), 0.8),
        (540, 1600, 460, (140, 60, 170), 0.5),
    ])
    layer = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    d = ImageDraw.Draw(layer)
    for (cx, cy, w, h, col, hi) in [
            (220, 1500, 130, 420, (150, 60, 170, 255), (230, 120, 220, 200)),
            (430, 1620, 100, 300, (60, 120, 200, 255), (140, 200, 255, 200)),
            (760, 1560, 150, 480, (200, 70, 150, 255), (255, 140, 210, 200)),
            (920, 1680, 90, 260, (50, 140, 190, 255), (120, 210, 255, 200))]:
        crystal(d, cx, cy, w, h, col, hi)
    d.polygon([(0, 1920), (0, 1740), (1080, 1740), (1080, 1920)], fill=(12, 8, 30, 255))
    base = blend_over(base, np.asarray(layer).astype(np.float32))
    trav = draw_traveller(540, 1740, 470, (10, 8, 26, 255), (255, 160, 220, 220))
    base = blend_over(base, np.asarray(trav).astype(np.float32))
    return base, star_layer(rng, 500), star_layer(rng, 500), None, ("none", None)


def scene_orb(rng):
    base = nebula_bg(rng, (8, 6, 36), (44, 16, 70), [
        (540, 700, 480, (90, 120, 220), 0.85),
        (200, 1500, 380, (190, 70, 150), 0.5),
        (900, 300, 320, (60, 160, 200), 0.55),
    ])
    base = add_blob(base, 540, 1080, 420, (90, 190, 230), 0.55)
    trav = draw_traveller(540, 1420, 950, (10, 8, 26, 255), (170, 230, 255, 240),
                          staff=False)
    base = blend_over(base, np.asarray(trav).astype(np.float32))
    # cupped glowing orb in front of the figure
    layer = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    d = ImageDraw.Draw(layer)
    d.ellipse([440, 980, 640, 1180], fill=(140, 240, 255, 255))
    d.ellipse([470, 1010, 610, 1150], fill=(220, 250, 255, 255))
    glow = layer.filter(ImageFilter.GaussianBlur(30))
    base = blend_over(base, np.asarray(glow).astype(np.float32) * 0.7)
    base = blend_over(base, np.asarray(layer).astype(np.float32))
    return base, star_layer(rng, 550), star_layer(rng, 550), None, ("none", None)


def scene_monolith(rng):
    base = nebula_bg(rng, (10, 8, 42), (40, 18, 74), [
        (540, 400, 460, (200, 80, 160), 0.75),
        (150, 1200, 380, (70, 100, 210), 0.6),
        (930, 1400, 360, (50, 150, 190), 0.55),
    ])
    layer = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    d = ImageDraw.Draw(layer)
    # chrome pyramid monolith
    chrome_poly(d, [(540, 620), (820, 1420), (260, 1420)], (90, 95, 130, 255),
                (220, 235, 255, 255))
    d.polygon([(540, 620), (820, 1420), (540, 1420)], fill=(140, 150, 185, 255))
    d.line([(540, 620), (540, 1420)], fill=(240, 245, 255, 255), width=4)
    # aurora bands
    for k in range(3):
        y = 500 + k * 130
        pts = [(x, y + 60 * math.sin(x / 180.0 + k * 2.1)) for x in range(0, 1081, 60)]
        d.line(pts, fill=(90, 220, 190, 110), width=26)
    d.polygon([(0, 1920), (0, 1560), (1080, 1560), (1080, 1920)], fill=(12, 8, 30, 255))
    base = blend_over(base, np.asarray(layer).astype(np.float32))
    trav = draw_traveller(300, 1620, 420, (10, 8, 26, 255), (150, 220, 255, 220))
    base = blend_over(base, np.asarray(trav).astype(np.float32))
    return base, star_layer(rng, 600), star_layer(rng, 600), None, ("none", None)


def scene_galaxy(rng):
    base = nebula_bg(rng, (6, 6, 38), (50, 16, 70), [
        (540, 480, 480, (200, 90, 170), 0.9),
        (250, 1300, 380, (60, 110, 200), 0.6),
        (900, 1500, 360, (150, 70, 170), 0.5),
    ])
    # spiral galaxy: concentric arcs of stars
    layer = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    d = ImageDraw.Draw(layer)
    gx, gy = 540, 520
    for arm in range(2):
        for k in range(90):
            t = k / 90.0
            ang = arm * math.pi + t * 4.6
            r = 30 + t * 300
            x = gx + r * math.cos(ang)
            y = gy + r * math.sin(ang) * 0.42
            s = 1 + 3 * (1 - t)
            d.ellipse([x - s, y - s, x + s, y + s], fill=(255, 230, 200, 200))
    d.ellipse([gx - 70, gy - 34, gx + 70, gy + 34], fill=(255, 240, 210, 255))
    base = blend_over(base, np.asarray(layer.filter(ImageFilter.GaussianBlur(2))).astype(np.float32))
    # comet
    d.line([(880, 240), (700, 420)], fill=(255, 255, 255, 230), width=5)
    d.ellipse([690, 410, 720, 440], fill=(255, 255, 255, 255))
    base = blend_over(base, np.asarray(layer).astype(np.float32))
    # cliff
    g = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    gd = ImageDraw.Draw(g)
    gd.polygon([(0, 1920), (0, 1620), (420, 1560), (700, 1640), (1080, 1580), (1080, 1920)],
               fill=(12, 8, 30, 255))
    base = blend_over(base, np.asarray(g).astype(np.float32))
    trav = draw_traveller(430, 1640, 560, (10, 8, 26, 255), (150, 220, 255, 220))
    base = blend_over(base, np.asarray(trav).astype(np.float32))
    return base, star_layer(rng, 550), star_layer(rng, 550), None, ("none", None)


def scene_dawn(rng):
    base = nebula_bg(rng, (30, 10, 50), (90, 40, 90), [
        (540, 500, 500, (255, 150, 110), 0.9),
        (200, 1100, 400, (200, 90, 170), 0.6),
        (900, 1300, 380, (90, 140, 220), 0.55),
    ])
    # sun-rise glow on the horizon
    base = add_blob(base, 540, 1560, 520, (255, 170, 100), 0.8)
    g = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    gd = ImageDraw.Draw(g)
    gd.polygon([(0, 1920), (0, 1560), (300, 1480), (620, 1560), (900, 1500), (1080, 1580), (1080, 1920)],
               fill=(14, 10, 34, 255))
    base = blend_over(base, np.asarray(g).astype(np.float32))
    trav = draw_traveller(540, 1620, 640, (10, 8, 26, 255), (255, 210, 150, 240))
    base = blend_over(base, np.asarray(trav).astype(np.float32))
    sig = sigil_layer(460, (255, 205, 130))
    halo = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    halo.paste(sig, (310, 700), sig)
    base = blend_over(base, np.asarray(halo.filter(ImageFilter.GaussianBlur(6))).astype(np.float32))
    return base, star_layer(rng, 450), star_layer(rng, 450), sig, ("sigil_sky", sig)


SCENES = [scene_planet, scene_bridge, scene_portal, scene_crystals,
          scene_orb, scene_monolith, scene_galaxy, scene_dawn]

# ---------------------------------------------------------------- audio

def make_audio(path, dur=DUR, sr=44100):
    """Original synth-pad soundtrack: slow chords + pentatonic plucks."""
    t = np.arange(int(sr * dur), dtype=np.float32) / sr
    chords = [
        [110.00, 164.81, 220.00, 261.63, 329.63],   # Am9
        [87.31, 130.81, 174.61, 220.00, 261.63],   # Fmaj7
        [130.81, 164.81, 196.00, 246.94, 329.63],  # Cmaj7
        [98.00, 146.83, 196.00, 246.94, 293.66],   # Gadd9
    ]
    sig = np.zeros_like(t)
    seg = dur / len(chords)
    for ci, freqs in enumerate(chords):
        start = int(ci * seg * sr)
        end = int(min(dur, (ci + 1) * seg + 2.0) * sr)
        tt = t[start:end] - ci * seg
        env = np.minimum(1.0, tt / 2.5) * np.minimum(1.0, np.maximum(0.0, (seg + 2.0 - tt) / 2.5))
        for fi, f in enumerate(freqs):
            det = 1.0 + (0.0015 if fi % 2 else -0.0015)
            sig[start:end] += (0.16 / len(freqs)) * np.sin(2 * np.pi * f * det * tt) * env
            sig[start:end] += (0.05 / len(freqs)) * np.sin(2 * np.pi * f * 2.0 * tt) * env
    # gentle pentatonic plucks, one every ~1.6 s
    pent = [440.00, 523.25, 587.33, 659.25, 783.99, 880.00]
    rng = np.random.default_rng(7)
    for k in range(int(dur / 1.6)):
        at = int((0.8 + k * 1.6 + rng.random() * 0.5) * sr)
        f = pent[int(rng.integers(0, len(pent)))]
        ln = int(1.4 * sr)
        tt = np.arange(ln, dtype=np.float32) / sr
        pluck = 0.11 * np.sin(2 * np.pi * f * tt) * np.exp(-3.0 * tt)
        pluck += 0.04 * np.sin(2 * np.pi * f * 2.0 * tt) * np.exp(-5.0 * tt)
        take = min(ln, len(sig) - at)
        sig[at:at + take] += pluck[:take]
    # soft shimmer noise
    noise = rng.standard_normal(t.shape).astype(np.float32)
    noise = np.convolve(noise, np.ones(64, dtype=np.float32) / 64, mode="same")
    sig += 0.012 * noise
    sig = sig / (np.max(np.abs(sig)) + 1e-9) * 0.85
    stereo = np.stack([sig, sig * 0.97], axis=1)
    pcm = (np.clip(stereo, -1, 1) * 32767).astype(np.int16)
    with wave.open(path, "wb") as wf:
        wf.setnchannels(2)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(pcm.tobytes())
    return path


# ---------------------------------------------------------------- render

def render_frame(base, stars_a, stars_b, tw, zoom):
    """One frame: slow zoom + twinkling stars + breathing glow."""
    scale = 1.0 + 0.07 * zoom
    cw, ch = int(W / scale), int(H / scale)
    x0, y0 = (W - cw) // 2, (H - ch) // 2
    img = Image.fromarray(np.clip(base, 0, 255).astype(np.uint8))
    img = img.crop((x0, y0, x0 + cw, y0 + ch)).resize((W, H), Image.BICUBIC)
    arr = np.asarray(img).astype(np.float32)
    a = 0.5 + 0.5 * math.sin(tw)
    arr = blend_over(arr, stars_a * a)
    arr = blend_over(arr, stars_b * (1 - a))
    pulse = 1.0 + 0.05 * math.sin(tw * 0.7)
    arr = arr * pulse
    return Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8))


def main():
    rng = np.random.default_rng(20261207)
    make_audio(AUDIO)
    cmd = ["ffmpeg", "-v", "error", "-y",
           "-framerate", str(FPS), "-f", "rawvideo", "-pix_fmt", "rgb24",
           "-s", f"{W}x{H}", "-i", "-",
           "-i", AUDIO, "-c:v", "libx264", "-pix_fmt", "yuv420p",
           "-crf", "20", "-preset", "medium",
           "-c:a", "aac", "-b:a", "128k", "-shortest",
           "-movflags", "+faststart", OUT]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    total = FPS * DUR
    prev = None
    for si, fn in enumerate(SCENES):
        base, sa, sb, overlay, (kind, obj) = fn(rng)
        frames_in_scene = FPS * SCENE_LEN
        for fi in range(frames_in_scene):
            u = fi / frames_in_scene
            frame = render_frame(base, sa, sb, u * math.pi * 2 + si, u)
            if kind == "sigil_spin" and obj is not None:
                rot = obj.rotate(-u * 40, resample=Image.BICUBIC, center=(450, 450))
                frame.paste(rot, (90, 480), rot)
            if prev is not None and fi < FADE_FRAMES:
                w = 1.0 - fi / FADE_FRAMES
                frame = Image.blend(frame, prev, w)
            prev = frame
            proc.stdin.write(frame.convert("RGB").tobytes())
    proc.stdin.close()
    rc = proc.wait()
    if rc != 0:
        print("ffmpeg failed", file=sys.stderr)
        sys.exit(1)
    print(OUT)


if __name__ == "__main__":
    main()
