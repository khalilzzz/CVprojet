"""we made this file to draw the frames of the demo video, so that whoever watches it sees what each
method does instead of only reading numbers. each output frame is 1920 x 1080 pixels. at the top,
the real clip on the left and the generated clip on the right, with the method of the current
chapter drawn over them: matched points and epipolar lines, three-view errors, the map of texture
change, or the noise and its spectrum. at the bottom, the title and the explanation of the
chapter, and a table with the four values of both clips, the gap in percent and their curve over
the clip. the last line shows which clip the three rules of src/demo/verdict.py call generated with
the frames seen so far, and that clip gets a gold frame. the last chapter shows the final
decision with the ratio of each rule. nothing is measured here,
everything comes from src/demo/measure.py and this file only draws.
colours: night blue background, light blue for the real clip, gold for the generated clip, red
for the points that the methods use"""
from __future__ import annotations

from functools import lru_cache

import cv2
import numpy as np
from matplotlib import font_manager
from PIL import Image, ImageDraw, ImageFont

from src.demo.measure import INDICATORS

W, H = 1920, 1080                      # size of an output frame
PW, PH = 960, 540                      # one clip panel
S = 16                                 # opencv draws in sixteenths of a pixel, 16 = 2^4

# colours, written in bgr because opencv uses that order
BG = (42, 27, 14)                      # night blue
PANEL = (58, 40, 24)                   # boxes drawn on the background
ROW_HL = (72, 50, 31)                  # row of the current chapter
LINE = (92, 70, 52)                    # thin rules and outlines
RED = (66, 72, 238)                    # points used by the methods
TRACK = (60, 60, 170)                  # their motion
GREY = (170, 165, 160)                 # points rejected by ransac
EPI = (235, 235, 235)                  # epipolar lines, white with a dark edge
ERR = (240, 215, 90)                   # three-view errors, cyan with a dark edge
REAL_C = (226, 178, 118)               # light blue, the real clip
FAKE_C = (92, 178, 222)                # gold, the generated clip
TEXT = (244, 240, 236)
DIM = (165, 150, 136)


# colour map of the texture change and of the spectrum: night blue, steel blue, gold, cream
def _lut() -> np.ndarray:
    stops = [(0.0, (14, 27, 42)), (0.4, (40, 92, 128)), (0.72, (222, 178, 92)), (1.0, (255, 246, 226))]   # rgb
    x = np.linspace(0, 1, 256)
    rgb_ = np.stack([np.interp(x, [s for s, _ in stops], [c[k] for _, c in stops]) for k in range(3)], 1)
    return rgb_[:, ::-1].round().astype(np.uint8)        # bgr


LUT = _lut()

# for each chapter: its title, the explanation shown under the clips, and the short name of its button.
# french texts, used with python demo.py REAL FAKE --lang fr
CHAPTERS = {
    "title": ("Réel ou IA ? Les méthodes du cours, image par image",
              "Chaque valeur est recalculée sur chaque image par notre code. Tout en bas : la vidéo que nos trois règles "
              "désignent comme générée, mise à jour à chaque image.", "Titre"),
    "v1": ("Mouvement de la caméra et géométrie épipolaire",
           "Points SIFT appariés entre t−10 et t. Rouge : compatibles avec la matrice fondamentale F "
           "(RANSAC + 8 points normalisé), gris : rejetés. Blanc : droites épipolaires de F, qui se coupent "
           "à l'épipôle. Valeur : déplacement médian des points. Toutes les erreurs grandissent avec lui, "
           "donc les deux vidéos sont comparées à mouvement égal.", "Épipolaire"),
    "tv": ("Test à trois vues : la scène est-elle rigide ?",
           "Points suivis sur t−24, t−12 et t (trait rouge), triangulés depuis les deux premières vues ; "
           "la caméra de la 3e vue est estimée par DLT + RANSAC. Cyan : erreur de reprojection ×20, gris : "
           "rejetés. Règle : la vidéo générée a l'erreur la plus grande.", "Trois vues"),
    "v3": ("La texture change-t-elle d'une image à l'autre ?",
           "Flot optique de Farnebäck : l'image t−1 est recalée sur t. Couleur : détail fin qui change malgré "
           "la compensation du mouvement. Blanc : flot incohérent (occlusion). Règle : la vidéo générée "
           "change le plus.", "Texture"),
    "i1": ("Le bruit est-il celui d'un capteur ?",
           "Fond : résidu de bruit (image − filtre médian). Encart : son spectre de Fourier, hors du cercle "
           "la haute fréquence. Un capteur y met beaucoup d'énergie, un générateur moins. Règle : la vidéo "
           "générée a la part la plus faible.", "Bruit"),
    "summary": ("Bilan · médiane sur tout le clip",
                "Même scène, même traitement. Chaque règle compare les deux vidéos à mouvement égal ; la vidéo "
                "désignée par au moins deux règles sur trois est déclarée générée.", "Bilan"),
}

# the same texts in english, the default
CHAPTERS_EN = {
    "title": ("Real or AI? The course methods, frame by frame",
              "Every value is computed again on every frame by our code. At the bottom: the clip that our three "
              "rules call generated, updated at every frame.", "Title"),
    "v1": ("Camera motion and epipolar geometry",
           "SIFT points matched between t−10 and t. Red: consistent with the fundamental matrix F "
           "(RANSAC + normalized 8-point), grey: rejected. White: epipolar lines of F, which meet at the "
           "epipole. Value: median displacement of the points. All errors grow with it, so the two clips are "
           "compared at equal motion.", "Epipolar"),
    "tv": ("Three-view test: is the scene rigid?",
           "Points tracked over t−24, t−12 and t (red line), triangulated from the first two views; the camera "
           "of the 3rd view is estimated by DLT + RANSAC. Cyan: reprojection error ×20, grey: rejected. "
           "Rule: the generated clip has the larger error.", "Three views"),
    "v3": ("Does the texture change from one frame to the next?",
           "Farnebäck optical flow: frame t−1 is brought onto frame t. Colour: fine detail that changes despite "
           "the motion compensation. White: inconsistent flow (occlusion). Rule: the generated clip changes "
           "more.", "Texture"),
    "i1": ("Is the noise that of a sensor?",
           "Background: noise residual (image − median filter). Inset: its Fourier spectrum, high frequency "
           "outside the circle. A sensor puts much energy there, a generator less. Rule: the generated clip "
           "has the smaller share.", "Noise"),
    "summary": ("Summary · median over the whole clip",
                "Same scene, same processing. Each rule compares the two clips at equal motion; the clip named "
                "by at least two of the three rules is called generated.", "Summary"),
}
INDICATORS_FR = dict(v1_motion="Mouvement de la caméra entre t−10 et t (px)", tv_err="Erreur à trois vues (px)",
                     v3_hf="Changement de texture après compensation", i1_hf="Part du bruit en haute fréquence")
SHORT_FR = dict(tv_err="Trois vues", v3_hf="Texture", i1_hf="Bruit")
LANG = "en"


# chooses the language of the texts drawn on the frames, "en" or "fr"
def set_lang(lang: str) -> None:
    global LANG
    LANG = lang


# the french text, or the english one when the language is "en"
def L(fr: str, en: str) -> str:
    return en if LANG == "en" else fr


def _chapters() -> dict:
    return CHAPTERS_EN if LANG == "en" else CHAPTERS


# ---------------------------------------------------------------- helpers
# the dejavu sans font that comes with matplotlib. we write the texts with pil because opencv cannot draw accents
@lru_cache(maxsize=None)
def font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont:
    path = font_manager.findfont(font_manager.FontProperties(family="DejaVu Sans",
                                                             weight="bold" if bold else "normal"))
    return ImageFont.truetype(path, size)


# opencv colours are bgr, pil colours are rgb
def rgb(c):
    return (c[2], c[1], c[0])


# a number with d decimals, with a comma in french, a dash when it is not measured
def fmt(v: float, d: int) -> str:
    if not np.isfinite(v):
        return "—"
    return f"{v:.{d}f}".replace(".", ",") if LANG == "fr" else f"{v:.{d}f}"


# scales an image into a w x h panel and fills the rest with black bars, so portrait clips fit
# too. it also returns the scale, the offsets and the new size, to place the drawings
def fit_frame(img: np.ndarray, w: int = PW, h: int = PH):
    if img.ndim == 2:
        img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    ih, iw = img.shape[:2]
    s = min(w / iw, h / ih)
    nw, nh = int(round(iw * s)), int(round(ih * s))
    out = np.zeros((h, w, 3), np.uint8)
    ox, oy = (w - nw) // 2, (h - nh) // 2
    out[oy:oy + nh, ox:ox + nw] = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_AREA)
    return out, (s, ox, oy), (nw, nh)


# moves an image point into the panel. the result is in sixteenths of a pixel because opencv draws
# smoother lines that way
def _p(pt, g) -> tuple[int, int]:
    s, ox, oy = g
    return int(round((pt[0] * s + ox) * S)), int(round((pt[1] * s + oy) * S))


# keeps at most n indices, evenly spread, so that the drawing stays readable
def _subsample(idx: np.ndarray, n: int) -> np.ndarray:
    return idx if len(idx) <= n else idx[np.linspace(0, len(idx) - 1, n).round().astype(int)]


# a rectangle with rounded corners, filled (thickness -1) or outlined, in plain pixels
def rrect(img, x0: int, y0: int, x1: int, y1: int, r: int, colour, thickness: int = -1) -> None:
    r = int(max(0, min(r, (x1 - x0) // 2, (y1 - y0) // 2)))
    if thickness < 0:
        cv2.rectangle(img, (x0 + r, y0), (x1 - r, y1), colour, -1)
        cv2.rectangle(img, (x0, y0 + r), (x1, y1 - r), colour, -1)
        for cx, cy in ((x0 + r, y0 + r), (x1 - r, y0 + r), (x0 + r, y1 - r), (x1 - r, y1 - r)):
            cv2.circle(img, (cx, cy), r, colour, -1, cv2.LINE_AA)
        return
    for a, b in (((x0 + r, y0), (x1 - r, y0)), ((x0 + r, y1), (x1 - r, y1)),
                 ((x0, y0 + r), (x0, y1 - r)), ((x1, y0 + r), (x1, y1 - r))):
        cv2.line(img, a, b, colour, thickness, cv2.LINE_AA)
    for (cx, cy), ang in (((x0 + r, y0 + r), 180), ((x1 - r, y0 + r), 270), ((x1 - r, y1 - r), 0), ((x0 + r, y1 - r), 90)):
        cv2.ellipse(img, (cx, cy), (r, r), ang, 0, 90, colour, thickness, cv2.LINE_AA)


# a line with a thin dark edge, so that it stays visible on the sky as well as on the ground
def edged_line(img, a, b, colour, width: int = 1) -> None:
    cv2.line(img, a, b, (20, 20, 20), width + 1, cv2.LINE_AA, shift=4)
    cv2.line(img, a, b, colour, width, cv2.LINE_AA, shift=4)


# a label in a rounded box, centred on (x, y); the box is drawn now, the text later with pil
def pill(img, labels: list, x: int, y: int, text: str, size: int, fill, colour, bold: bool = True,
         edge=None, pad: int = 14) -> int:
    w = int(font(size, bold).getlength(text)) + 2 * pad
    h = size + 16
    rrect(img, x - w // 2, y - h // 2, x + w // 2, y + h // 2, h // 2, fill, -1)
    if edge is not None:
        rrect(img, x - w // 2, y - h // 2, x + w // 2, y + h // 2, h // 2, edge, 2)
    labels.append(((x, y), text, size, colour, bold, "mm"))
    return w


# two points far outside the image on the line a u + b v + c = 0, to draw the whole line
def _line_ends(l: np.ndarray, iw: int, ih: int):
    a, b, c = l
    if abs(b) > abs(a):
        return (-iw, -(a * -iw + c) / b), (2 * iw, -(a * 2 * iw + c) / b)
    return (-(b * -ih + c) / a, -ih), (-(b * 2 * ih + c) / a, 2 * ih)


# ---------------------------------------------------------------- overlays of the methods
# chapter v1: the matches between t - 10 and t, red when they fit F and a grey cross when ransac
# rejected them, and a few epipolar lines of F in white, which all meet at the epipole
def draw_v1(img, m: dict, g, shape, d: dict) -> None:
    v = m.get("v1")
    if not v or v.get("F") is None:
        return
    x, xp, mask, F = v["x"], v["xp"], v["mask"], v["F"]
    ih, iw = shape
    inl = np.flatnonzero(mask)
    # a few epipolar lines in frame t, the line of a point x is F x
    for j in _subsample(inl[np.argsort(xp[inl, 0])], int(d["n_epipolar_lines"])):
        p, q = _line_ends(F @ np.r_[x[j], 1.0], iw, ih)
        ok, a, b = cv2.clipLine((0, 0, PW * S, PH * S), _p(p, g), _p(q, g))
        if ok:
            edged_line(img, a, b, EPI, 2)
    for j in _subsample(np.flatnonzero(~mask), int(d["max_drawn_matches"]) // 3):
        u, w = _p(xp[j], g)
        cv2.drawMarker(img, (u // S, w // S), GREY, cv2.MARKER_TILTED_CROSS, 6, 1, cv2.LINE_AA)
    for j in _subsample(inl, int(d["max_drawn_matches"])):
        cv2.line(img, _p(x[j], g), _p(xp[j], g), TRACK, 1, cv2.LINE_AA, shift=4)
        cv2.circle(img, _p(xp[j], g), 3 * S, RED, -1, cv2.LINE_AA, shift=4)


# chapter three views: the track of each point over the three frames in red, and its reprojection
# error in frame t in cyan, drawn 20 times longer. grey crosses are points rejected by ransac
def draw_three_view(img, m: dict, g, d: dict) -> None:
    tv = m.get("tv")
    if not tv:
        return
    k = float(d["error_magnify"])
    inl = np.asarray(tv["inliers"], bool)
    for j in _subsample(np.flatnonzero(~inl), int(d["max_drawn_matches"]) // 3):
        u, w = _p(tv["a3"][j], g)
        cv2.drawMarker(img, (u // S, w // S), GREY, cv2.MARKER_TILTED_CROSS, 6, 1, cv2.LINE_AA)
    for j in _subsample(np.flatnonzero(inl), int(d["max_drawn_matches"]) * 2 // 3):
        a1, a2, a3, pr = tv["a1"][j], tv["a2"][j], tv["a3"][j], tv["proj"][j]
        cv2.polylines(img, [np.array([_p(a1, g), _p(a2, g), _p(a3, g)], np.int32)], False,
                      TRACK, 1, cv2.LINE_AA, shift=4)
        e = (pr - a3) * k
        if np.all(np.isfinite(e)):
            edged_line(img, _p(a3, g), _p(a3 + e, g), ERR, 2)
        cv2.circle(img, _p(a3, g), 3 * S, RED, -1, cv2.LINE_AA, shift=4)


# chapter v3: heat map of the texture change after flow compensation, white where the flow failed
def draw_v3(img, m: dict, g, size) -> None:
    v = m.get("v3")
    if not v:
        return
    s, ox, oy = g
    nw, nh = size
    region = img[oy:oy + nh, ox:ox + nw]
    heat = LUT[cv2.resize(v["hres"], (nw, nh))]
    out = cv2.addWeighted(region, 0.30, heat, 0.85, 0)
    bad = cv2.resize(v["bad"], (nw, nh)) > 127
    out[bad] = (0.4 * out[bad] + 0.6 * 255).astype(np.uint8)
    region[:] = out


# chapter i1: the noise residual of the frame as background, and its spectrum in a corner with
# the circle f = 0.25, everything outside it is high frequency
def draw_i1(img, gray: np.ndarray, s1: dict, g, size, labels: list) -> None:
    s, ox, oy = g
    nw, nh = size
    r = np.abs(gray.astype(np.float32) - cv2.medianBlur(gray, 3).astype(np.float32))
    r = cv2.resize(np.clip(r * 12, 0, 255).astype(np.uint8), (nw, nh), interpolation=cv2.INTER_AREA)
    region = img[oy:oy + nh, ox:ox + nw]
    region[:] = cv2.addWeighted(region, 0.25, cv2.cvtColor(r, cv2.COLOR_GRAY2BGR), 0.9, 0)
    # the spectrum goes in the bottom right corner. it spans -0.5 to 0.5, so f = 0.25 is a quarter of its width
    sz = 200
    title = L("spectre FFT du résidu", "FFT spectrum of the noise")
    half = max(sz // 2 + 8, int(font(15).getlength(title)) // 2 + 12)    # the box is as wide as its title
    x0, y0 = ox + nw - sz // 2 - half - 16, oy + nh - sz - 16
    cx = x0 + sz // 2
    rrect(img, cx - half, y0 - 34, cx + half, y0 + sz + 8, 10, BG, -1)
    img[y0:y0 + sz, x0:x0 + sz] = LUT[cv2.resize(s1["inset"], (sz, sz))]
    cv2.circle(img, (cx, y0 + sz // 2), sz // 4, TEXT, 1, cv2.LINE_AA)
    labels.append(((cx, y0 - 17), title, 15, TEXT, False, "mm"))


# ---------------------------------------------------------------- whole frame
# builds the frames of the demo video of one real / generated pair
class Renderer:

    def __init__(self, names: tuple[str, str], frames: tuple[list, list], meas: tuple[dict, dict],
                 series: tuple[dict, dict], fps: float, d: dict, chapter_keys: list[str],
                 intervals: list | None = None, verdict_cfg: dict | None = None):
        from src.demo.verdict import live
        self.names, self.frames, self.meas, self.series = names, frames, meas, series
        self.intervals = intervals                               # src/demo/verdict.intervals, shown in the summary
        self.n = min(len(frames[0]), len(frames[1]))
        self.live = live(series[0], series[1], verdict_cfg)     # decision of the three rules at every frame
        self.fps, self.d, self.chapter_keys = fps, d, chapter_keys
        self.grays = tuple([cv2.cvtColor(f, cv2.COLOR_BGR2GRAY) for f in fr[: self.n]] for fr in frames)
        self.ranges = {}                                         # y range of each curve, shared by both clips
        for key, *_ in INDICATORS:
            v = np.concatenate([series[0][key][0][: self.n], series[1][key][0][: self.n]])
            v = v[np.isfinite(v)]
            if len(v):
                lo, hi = np.percentile(v, [2, 98])
                pad = 0.1 * (hi - lo) if hi > lo else max(abs(hi), 1e-3) * 0.1
                self.ranges[key] = (lo - pad, hi + pad)

    # one clip panel with the overlay of the chapter
    def panel(self, side: int, t: int, chapter: str, labels: list) -> np.ndarray:
        frame = self.frames[side][t]
        img, g, size = fit_frame(frame)
        m = self.meas[side]["frames"][t]
        shape = frame.shape[:2]
        if chapter == "v1":
            draw_v1(img, m, g, shape, self.d)
        elif chapter == "tv":
            draw_three_view(img, m, g, self.d)
        elif chapter == "v3":
            draw_v3(img, m, g, size)
        elif chapter == "i1":
            sub = []
            draw_i1(img, self.grays[side][t], self.meas[side]["i1"][t], g, size, sub)
            labels += [((x + side * PW, y), *rest) for (x, y), *rest in sub]
        elif chapter in ("title", "summary"):                   # clips faded into the background
            img[:] = (0.38 * img + 0.62 * np.array(BG, np.float32)).astype(np.uint8)
        return img

    # the whole output frame for source frame t during chapter `chapter`
    def frame(self, t: int, chapter: str) -> np.ndarray:
        t = int(np.clip(t, 0, self.n - 1))
        tv = self.n - 1 if chapter == "summary" else t          # the summary shows the final values
        canvas = np.full((H, W, 3), BG, np.uint8)
        labels: list = []                                       # each text is drawn later from its position, size, colour and anchor
        for side in (0, 1):
            canvas[:PH, side * PW:(side + 1) * PW] = self.panel(side, t, chapter, labels)
        cv2.line(canvas, (PW, 0), (PW, PH), BG, 4)
        dec = self.live[tv]["decision"]
        if dec is not None and chapter != "title":            # gold frame around the clip that the rules call generated
            x0 = dec * PW
            cv2.rectangle(canvas, (x0 + 4, 4), (x0 + PW - 5, PH - 5), FAKE_C, 5)
            pill(canvas, labels, x0 + PW - 136, 34, L("IA selon nos règles", "AI by our rules"), 18,
                 BG, FAKE_C, True, edge=FAKE_C)
        for side, (tag, col) in enumerate(((L("réel", "real"), REAL_C), (L("IA", "AI"), FAKE_C))):
            pill(canvas, labels, side * PW + PW // 2, 34, f"{tag}  ·  {self.names[side]}", 19, col, BG, True)
        if chapter == "title":
            labels += [((W // 2, PH // 2 - 52), L("Réel ou IA ?", "Real or AI?"), 72, TEXT, True, "mm"),
                       ((W // 2, PH // 2 + 20), L("Une vidéo générée respecte-t-elle la géométrie d'une caméra ?",
                                                  "Do generated videos respect the geometry of a camera?"), 30,
                        TEXT, False, "mm"),
                       ((W // 2, PH // 2 + 68), L("Même scène, même traitement · chaque valeur est mesurée par notre code sur chaque image",
                                                  "Same scene, same processing · every value is measured by our code on every frame"),
                        20, DIM, False, "mm")]
        if chapter == "summary":
            self._verdict(canvas, labels)
        self._bottom(canvas, t, tv, chapter, labels)
        return self._text(canvas, labels)

    # bottom half: chapter title and text, chapter chips, and the table of values with their curves
    def _bottom(self, canvas, t: int, tv: int, chapter: str, labels: list) -> None:
        title, desc, _ = _chapters()[chapter]
        labels.append(((W // 2, 576), title, 30, TEXT, True, "mm"))
        labels.append(((W - 48, 576), f"t = {fmt(t / self.fps, 2)} s", 18, DIM, False, "rm"))
        y = 610
        for line in _wrap(desc, font(18), W - 96):
            labels.append(((W // 2, y), line, 18, DIM, False, "mm"))
            y += 24
        # chapter chips, centred, the current one filled in gold
        names = [_chapters()[key][2] for key in self.chapter_keys]
        widths = [int(font(15, True).getlength(nm)) + 28 for nm in names]
        x = (W - (sum(widths) + 10 * (len(widths) - 1))) // 2
        for key, nm, wd in zip(self.chapter_keys, names, widths):
            cur = key == chapter
            if cur:
                rrect(canvas, x, 660, x + wd, 688, 14, FAKE_C, -1)
            else:
                rrect(canvas, x, 660, x + wd, 688, 14, LINE, 1)
            labels.append(((x + wd // 2, 674), nm, 15, BG if cur else DIM, cur, "mm"))
            x += wd + 10
        # table
        y0, rh = 718, 68
        cols = dict(real=930, fake=1060, gap=1185, sx0=1225, sx1=W - 56)
        labels += [((56, y0), L("mesure", "measure"), 15, DIM, False, "lm"),
                   ((cols["real"], y0), L("réel", "real"), 15, REAL_C, True, "rm"),
                   ((cols["fake"], y0), L("IA", "AI"), 15, FAKE_C, True, "rm"),
                   ((cols["gap"], y0), L("écart IA", "AI gap"), 15, DIM, False, "rm"),
                   ((cols["sx0"], y0), L("valeur image par image au fil du clip", "value frame by frame over the clip"),
                    15, DIM, False, "lm")]
        for r, (key, label, chap, dec) in enumerate(INDICATORS):
            yc = y0 + 22 + r * rh + rh // 2
            cur = chap == chapter or chapter == "summary"
            if cur:
                rrect(canvas, 36, yc - rh // 2 + 4, W - 36, yc + rh // 2 - 4, 12, ROW_HL, -1)
            elif r < len(INDICATORS) - 1:
                cv2.line(canvas, (56, yc + rh // 2), (W - 56, yc + rh // 2), PANEL, 1)
            vr, vf = self.series[0][key][1][tv], self.series[1][key][1][tv]
            labels += [((56, yc), L(INDICATORS_FR[key], label), 22, TEXT if cur else DIM, False, "lm"),
                       ((cols["real"], yc), fmt(vr, dec), 26, REAL_C if cur else DIM, cur, "rm"),
                       ((cols["fake"], yc), fmt(vf, dec), 26, FAKE_C if cur else DIM, cur, "rm")]
            if np.isfinite(vr) and np.isfinite(vf) and abs(vr) > 1e-9:
                labels.append(((cols["gap"], yc), f"{(vf - vr) / abs(vr) * 100:+.0f} %", 21,
                               TEXT if cur else DIM, False, "rm"))
            self._spark(canvas, key, tv, yc, rh, cols["sx0"], cols["sx1"], cur)
        self._decision_bar(canvas, tv, labels)

    # last line of the frame: the clip that the three rules call generated with the frames seen so
    # far, and the vote of each rule, so the viewer sees when the decision changes. it is centred
    def _decision_bar(self, canvas, t: int, labels: list) -> None:
        from src.demo.verdict import SHORT
        d = self.live[t]
        y0, y1 = 1020, 1068
        yc = (y0 + y1) // 2
        rrect(canvas, 36, y0, W - 36, y1, 16, PANEL, -1)
        head = L("Vidéo générée selon nos 3 règles :", "Generated clip by our 3 rules:")
        if d["decision"] is None:
            waiting = all(v["status"] == "wait" for v in d["votes"].values())
            text, col = (L("en attente, pas encore assez d'images", "waiting, not enough frames yet") if waiting
                         else L("pas de décision", "no decision")), GREY
        else:
            text, col = f"{self.names[d['decision']]}  ({d['count'][d['decision']]} {L('règles sur 3', 'rules of 3')})", FAKE_C
        chips = []
        for key, v in d["votes"].items():                      # one small chip per rule
            if v["status"] == "vote":
                txt, c = f"{L(SHORT_FR[key], SHORT[key])} → {self.names[v['vote']]}", TEXT
            else:
                txt = {"wait": "…", "small": L("écart < 5 %", "gap < 5 %"),
                       "not_comparable": L("non comparable", "not comparable")}[v["status"]]
                txt, c = f"{L(SHORT_FR[key], SHORT[key])}{L(' : ', ': ')}{txt}", DIM
            chips.append((txt, c, int(font(16).getlength(txt)) + 24))
        w_head, w_text = int(font(20).getlength(head)), int(font(24, True).getlength(text))
        total = w_head + 14 + w_text + 40 + sum(w for *_, w in chips) + 10 * (len(chips) - 1)
        x = (W - total) // 2
        labels.append(((x, yc), head, 20, DIM, False, "lm"))
        x += w_head + 14
        labels.append(((x, yc), text, 24, col, True, "lm"))
        x += w_text + 40
        for txt, c, wd in chips:
            rrect(canvas, x, yc - 15, x + wd, yc + 15, 15, LINE, 1)
            labels.append(((x + wd // 2, yc), txt, 16, c, False, "mm"))
            x += wd + 10

    # verdict box drawn over the two faded clips in the last chapter
    def _verdict(self, canvas, labels: list) -> None:
        from src.demo.verdict import RULES
        d = self.live[-1]
        names = self.names
        colour = FAKE_C if d["decision"] is not None else GREY
        x0, x1, y0, y1 = 170, W - 170, 96, 470
        rrect(canvas, x0, y0, x1, y1, 22, PANEL, -1)
        rrect(canvas, x0, y0, x1, y1, 22, colour, 2)
        if d["decision"] is None:
            head = L("Pas de décision : les règles ne désignent pas la même vidéo",
                     "No decision: the rules do not name the same clip")
        else:
            head = L(f"Selon nos règles, la vidéo générée est {names[d['decision']]}",
                     f"According to our rules, the generated clip is {names[d['decision']]}")
        labels += [((W // 2, y0 + 40), "VERDICT", 20, DIM, True, "mm"),
                   ((W // 2, y0 + 92), head, 36, colour, True, "mm")]
        cv2.line(canvas, (W // 2 - 220, y0 + 132), (W // 2 + 220, y0 + 132), LINE, 1, cv2.LINE_AA)
        ci = {r["key"]: r for r in self.intervals or []}         # 95 % intervals, shown only, they do not vote
        y = y0 + 170
        rule_text = dict(tv_err=L("Trois vues, la vidéo générée a la plus grande erreur",
                                  "Three views, the generated clip has the larger error"),
                         v3_hf=L("Texture, la vidéo générée change le plus", "Texture, the generated clip changes more"),
                         i1_hf=L("Bruit, la vidéo générée a le moins de haute fréquence",
                                 "Noise, the generated clip has less high frequency"))
        for key in RULES:
            v = d["votes"][key]
            line = f"{rule_text[key]}{L(' : ', ': ')}"
            if np.isfinite(v["ratio"]):
                line += f"{names[1]} = {fmt(v['ratio'], 2)} × {names[0]}"
                r = ci.get(key)
                if r is not None and np.isfinite(r["lo"]):
                    line += f" [{fmt(r['lo'], 2)}{L(' ; ', '; ')}{fmt(r['hi'], 2)}]"
            named = names[v['vote']] if v['vote'] is not None else ''
            line += {"vote": f"  →  {L('désigne', 'names')} {named}",
                     "small": L("  →  écart < 5 %, ne vote pas", "  →  gap < 5 %, no vote"),
                     "not_comparable": L("  →  mouvements trop différents, ne vote pas",
                                         "  →  motions too different, no vote"),
                     "wait": L("  →  trop peu d'images", "  →  too few frames")}[v["status"]]
            labels.append(((W // 2, y), line, 21, TEXT if v["status"] == "vote" else DIM, False, "mm"))
            y += 42
        labels.append(((W // 2, y1 - 56), L("Chaque rapport est calculé à mouvement égal ; entre crochets, "
                                            "l'intervalle à 95 % par bootstrap.",
                                            "Each ratio is computed at equal motion; in brackets, the 95 % "
                                            "bootstrap interval."), 16, DIM, False, "mm"))
        labels.append(((W // 2, y1 - 30), L("Comparaison de deux vidéos de la même scène, pas un détecteur.",
                                            "Comparison of two clips of the same scene, not a detector."),
                       16, DIM, False, "mm"))

    # small curve of one value over the clip up to frame t, light blue for the real clip and gold for the generated one
    def _spark(self, canvas, key, t, yc, rh, x0, x1, cur) -> None:
        if key not in self.ranges:
            return
        lo, hi = self.ranges[key]
        top, bot = yc - rh // 2 + 10, yc + rh // 2 - 10
        cv2.line(canvas, (x0, bot), (x1, bot), LINE, 1)
        for side, col in ((0, REAL_C), (1, FAKE_C)):
            c = self.series[side][key][0][: t + 1]
            xs = x0 + np.arange(len(c)) * (x1 - x0) / max(self.n - 1, 1)
            ys = bot - (np.clip(c, lo, hi) - lo) / (hi - lo) * (bot - top)
            colour = col if cur else tuple(int(0.45 * v + 0.55 * b) for v, b in zip(col, BG))
            ok = np.isfinite(ys)
            # draw each run of finite values as one polyline
            for run in np.split(np.arange(len(c)), np.flatnonzero(np.diff(ok.astype(int))) + 1):
                if len(run) and ok[run[0]]:
                    pts = np.stack([xs[run], ys[run]], 1)
                    cv2.polylines(canvas, [(pts * S).round().astype(np.int32)], False, colour,
                                  2 if cur else 1, cv2.LINE_AA, shift=4)
            if len(c) and ok[-1] and cur:
                cv2.circle(canvas, (int(xs[-1] * S), int(ys[-1] * S)), 4 * S, colour, -1, cv2.LINE_AA, shift=4)

    # writes all the texts at once at the end, with pil, which handles accents and nice fonts
    @staticmethod
    def _text(canvas: np.ndarray, labels: list) -> np.ndarray:
        im = Image.fromarray(canvas[..., ::-1])
        dr = ImageDraw.Draw(im)
        for (x, y), text, size, colour, bold, anchor in labels:
            dr.text((x, y), text, font=font(size, bold), fill=rgb(colour), anchor=anchor)
        return np.asarray(im)[..., ::-1].copy()


# cuts a text into lines no wider than `width` pixels
def _wrap(text: str, f: ImageFont.FreeTypeFont, width: int) -> list[str]:
    lines, cur = [], ""
    for word in text.split():
        trial = f"{cur} {word}".strip()
        if f.getlength(trial) <= width:
            cur = trial
        else:
            lines.append(cur)
            cur = word
    return lines + [cur] if cur else lines
