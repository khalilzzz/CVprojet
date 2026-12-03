# Cours : Sessions 1-7 : dessin des méthodes sur les images de la démo (points, droites épipolaires, trois vues, flot, spectre)
"""we made this file to draw the frames of the demo video, so that whoever watches it sees what each
method does instead of only reading numbers. each output frame is 1920 x 1080 pixels. at the top,
the real clip on the left and the generated clip on the right, with the method of the current
chapter drawn over them: matched points and epipolar lines, three-view errors, the map of texture
change, or the noise and its spectrum. at the bottom, the title and the explanation of the
chapter, and a table with the four values of both clips, the gap in percent and their curve over
the clip. the last line shows which clip the three rules of src/demo/verdict.py call generated with
the frames seen so far, and that clip gets an orange frame. the last chapter shows the final
decision with the ratio of each rule. nothing is measured here,
everything comes from src/demo/measure.py and this file only draws"""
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
BG = (23, 19, 16)
ROW_HL = (52, 42, 34)
RED = (45, 45, 240)
GREY = (150, 150, 150)
EPI = (110, 230, 110)
YELLOW = (40, 220, 255)
REAL_C = (232, 150, 60)                # blue
FAKE_C = (40, 145, 250)                # orange
TEXT = (240, 240, 240)
DIM = (140, 136, 130)

# for each chapter: its title, the explanation shown under the clips, and the short name of its button
CHAPTERS = {
    "title": ("Réel ou IA ? Les méthodes du cours, image par image",
              "À gauche la vidéo réelle, à droite la vidéo générée à partir de ses images. Chaque valeur est "
              "recalculée sur chaque image par notre code. Tout en bas : la vidéo que nos trois règles "
              "désignent comme générée, mise à jour à chaque image.", "Titre"),
    "v1": ("Mouvement de la caméra et géométrie épipolaire",
           "Points SIFT appariés entre t−10 et t. Rouge : compatibles avec la matrice fondamentale F "
           "(RANSAC + 8 points normalisé), gris : rejetés. Vert : droites épipolaires de F, qui se coupent "
           "à l'épipôle. Valeur : déplacement médian des points. Toutes les erreurs grandissent avec lui, "
           "donc les deux vidéos sont comparées à mouvement égal.", "Épipolaire"),
    "tv": ("Test à trois vues : la scène est-elle rigide ?",
           "Points suivis sur t−24, t−12 et t (trait rouge), triangulés depuis les deux premières vues ; "
           "la caméra de la 3e vue est estimée par DLT + RANSAC. Jaune : erreur de reprojection ×20, gris : "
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


# a number with d decimals and a french comma, a dash when it is not measured
def fmt(v: float, d: int) -> str:
    return "—" if not np.isfinite(v) else f"{v:.{d}f}".replace(".", ",")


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


# two points far outside the image on the line a u + b v + c = 0, to draw the whole line
def _line_ends(l: np.ndarray, iw: int, ih: int):
    a, b, c = l
    if abs(b) > abs(a):
        return (-iw, -(a * -iw + c) / b), (2 * iw, -(a * 2 * iw + c) / b)
    return (-(b * -ih + c) / a, -ih), (-(b * 2 * ih + c) / a, 2 * ih)


# ---------------------------------------------------------------- overlays of the methods
# chapter v1: the matches between t - 10 and t, red when they fit F and a grey cross when ransac
# rejected them, and a few epipolar lines of F in green, which all meet at the epipole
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
            cv2.line(img, a, b, EPI, 1, cv2.LINE_AA, shift=4)
    for j in _subsample(np.flatnonzero(~mask), int(d["max_drawn_matches"]) // 3):
        u, w = _p(xp[j], g)
        cv2.drawMarker(img, (u // S, w // S), GREY, cv2.MARKER_TILTED_CROSS, 6, 1, cv2.LINE_AA)
    for j in _subsample(inl, int(d["max_drawn_matches"])):
        cv2.line(img, _p(x[j], g), _p(xp[j], g), (60, 60, 200), 1, cv2.LINE_AA, shift=4)
        cv2.circle(img, _p(xp[j], g), 3 * S, RED, -1, cv2.LINE_AA, shift=4)


# chapter three views: the track of each point over the three frames in red, and its reprojection
# error in frame t in yellow, drawn 20 times longer. grey crosses are points rejected by ransac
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
                      (70, 70, 210), 1, cv2.LINE_AA, shift=4)
        e = (pr - a3) * k
        if np.all(np.isfinite(e)):
            cv2.line(img, _p(a3, g), _p(a3 + e, g), YELLOW, 2, cv2.LINE_AA, shift=4)
        cv2.circle(img, _p(a3, g), 3 * S, RED, -1, cv2.LINE_AA, shift=4)


# chapter v3: heat map of the texture change after flow compensation, white where the flow failed
def draw_v3(img, m: dict, g, size) -> None:
    v = m.get("v3")
    if not v:
        return
    s, ox, oy = g
    nw, nh = size
    region = img[oy:oy + nh, ox:ox + nw]
    heat = cv2.applyColorMap(cv2.resize(v["hres"], (nw, nh)), cv2.COLORMAP_INFERNO)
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
    x0, y0 = ox + nw - sz - 12, oy + nh - sz - 12
    img[y0:y0 + sz, x0:x0 + sz] = cv2.applyColorMap(cv2.resize(s1["inset"], (sz, sz)), cv2.COLORMAP_MAGMA)
    cv2.circle(img, (x0 + sz // 2, y0 + sz // 2), sz // 4, (120, 230, 120), 1, cv2.LINE_AA)
    cv2.rectangle(img, (x0 - 1, y0 - 1), (x0 + sz, y0 + sz), TEXT, 1)
    cv2.rectangle(img, (x0 - 1, y0 - 26), (x0 + sz, y0 - 1), (30, 30, 30), -1)
    labels.append(((x0 + sz // 2, y0 - 13), "spectre FFT du résidu", 15, TEXT, False, "mm"))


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
        elif chapter in ("title", "summary"):
            img[:] = (img * 0.45).astype(np.uint8)
        return img

    # the whole output frame for source frame t during chapter `chapter`
    def frame(self, t: int, chapter: str) -> np.ndarray:
        t = int(np.clip(t, 0, self.n - 1))
        tv = self.n - 1 if chapter == "summary" else t          # the summary shows the final values
        canvas = np.full((H, W, 3), BG, np.uint8)
        labels: list = []                                       # each text is drawn later from its position, size, colour and anchor
        for side in (0, 1):
            canvas[:PH, side * PW:(side + 1) * PW] = self.panel(side, t, chapter, labels)
        cv2.line(canvas, (PW, 0), (PW, PH), (0, 0, 0), 3)
        for side, (tag, col) in enumerate((("RÉEL", REAL_C), ("IA", FAKE_C))):
            x0 = side * PW + 16
            cv2.rectangle(canvas, (x0, 14), (x0 + 74, 50), col, -1)
            labels += [((x0 + 37, 32), tag, 22, (255, 255, 255), True, "mm"),
                       ((x0 + 88, 32), self.names[side], 19, TEXT, False, "lm")]
        dec = self.live[tv]["decision"]
        if dec is not None and chapter != "title":            # frame around the clip that the rules call generated
            x0 = dec * PW
            cv2.rectangle(canvas, (x0 + 3, 3), (x0 + PW - 4, PH - 4), FAKE_C, 5)
            cv2.rectangle(canvas, (x0 + PW - 250, 14), (x0 + PW - 16, 50), FAKE_C, -1)
            labels.append(((x0 + PW - 133, 32), "IA selon nos règles", 18, (255, 255, 255), True, "mm"))
        if chapter == "title":
            labels += [((W // 2, PH // 2 - 30), "Réel ou IA ?", 64, (255, 255, 255), True, "mm"),
                       ((W // 2, PH // 2 + 36), "Les méthodes du cours appliquées image par image", 28,
                        (230, 230, 230), False, "mm")]
        if chapter == "summary":
            self._verdict(canvas, labels)
        self._bottom(canvas, t, tv, chapter, labels)
        return self._text(canvas, labels)

    # bottom half: chapter title and text, chapter chips, and the table of values with their curves
    def _bottom(self, canvas, t: int, tv: int, chapter: str, labels: list) -> None:
        title, desc, _ = CHAPTERS[chapter]
        labels.append(((40, 572), title, 30, TEXT, True, "lm"))
        labels.append(((W - 40, 572), f"t = {fmt(t / self.fps, 2)} s", 20, DIM, False, "rm"))
        y = 606
        for line in _wrap(desc, font(18), W - 80):
            labels.append(((40, y), line, 18, (200, 200, 200), False, "lm"))
            y += 24
        # chapter chips
        x = 40
        for key in self.chapter_keys:
            name = CHAPTERS[key][2]
            wtxt = font(15).getlength(name)
            cur = key == chapter
            cv2.rectangle(canvas, (x, 650), (int(x + wtxt + 20), 674), TEXT if cur else (70, 66, 62),
                          -1 if cur else 1, cv2.LINE_AA)
            labels.append(((int(x + 10), 662), name, 15, BG if cur else DIM, cur, "lm"))
            x = int(x + wtxt + 32)
        # table
        y0, rh = 700, 72
        cols = dict(real=930, fake=1060, gap=1185, sx0=1225, sx1=W - 40)
        labels += [((40, y0), "mesure", 15, DIM, False, "lm"),
                   ((cols["real"], y0), "réel", 15, REAL_C, True, "rm"),
                   ((cols["fake"], y0), "IA", 15, FAKE_C, True, "rm"),
                   ((cols["gap"], y0), "écart IA", 15, DIM, False, "rm"),
                   ((cols["sx0"], y0), "valeur image par image au fil du clip", 15, DIM, False, "lm")]
        for r, (key, label, chap, dec) in enumerate(INDICATORS):
            yc = y0 + 22 + r * rh + rh // 2
            cur = chap == chapter or chapter == "summary"
            if cur:
                cv2.rectangle(canvas, (24, yc - rh // 2 + 2), (W - 24, yc + rh // 2 - 2), ROW_HL, -1)
            vr, vf = self.series[0][key][1][tv], self.series[1][key][1][tv]
            labels += [((40, yc), label, 22, TEXT if cur else DIM, False, "lm"),
                       ((cols["real"], yc), fmt(vr, dec), 26, REAL_C if cur else DIM, cur, "rm"),
                       ((cols["fake"], yc), fmt(vf, dec), 26, FAKE_C if cur else DIM, cur, "rm")]
            if np.isfinite(vr) and np.isfinite(vf) and abs(vr) > 1e-9:
                labels.append(((cols["gap"], yc), f"{(vf - vr) / abs(vr) * 100:+.0f} %", 21,
                               TEXT if cur else DIM, False, "rm"))
            self._spark(canvas, key, tv, yc, rh, cols["sx0"], cols["sx1"], cur)
        self._decision_bar(canvas, tv, labels)

    # last line of the frame: the clip that the three rules call generated with the frames seen so
    # far, and the vote of each rule, so the viewer sees when the decision changes
    def _decision_bar(self, canvas, t: int, labels: list) -> None:
        from src.demo.verdict import SHORT
        d = self.live[t]
        y0, y1 = 1018, 1070
        yc = (y0 + y1) // 2
        cv2.rectangle(canvas, (24, y0), (W - 24, y1), (34, 29, 25), -1)
        labels.append(((40, yc), "Vidéo générée selon nos 3 règles :", 20, DIM, False, "lm"))
        if d["decision"] is None:
            waiting = all(v["status"] == "wait" for v in d["votes"].values())
            text, col = ("en attente, pas encore assez d'images" if waiting else "pas de décision"), GREY
        else:
            text, col = f"{self.names[d['decision']]}  ({d['count'][d['decision']]} règles sur 3)", FAKE_C
        labels.append(((390, yc), text, 24, col, True, "lm"))
        x = 1010
        for key, v in d["votes"].items():                      # one small chip per rule
            if v["status"] == "vote":
                txt, c = f"{SHORT[key]} → {self.names[v['vote']]}", TEXT
            else:
                txt = {"wait": "…", "small": "écart < 5 %", "not_comparable": "non comparable"}[v["status"]]
                txt, c = f"{SHORT[key]} : {txt}", DIM
            wtxt = font(16).getlength(txt)
            cv2.rectangle(canvas, (x, yc - 15), (int(x + wtxt + 20), yc + 15), (70, 66, 62), 1, cv2.LINE_AA)
            labels.append(((x + 10, yc), txt, 16, c, False, "lm"))
            x = int(x + wtxt + 32)

    # verdict box drawn over the two darkened clips in the last chapter
    def _verdict(self, canvas, labels: list) -> None:
        from src.demo.verdict import RULES
        d = self.live[-1]
        names = self.names
        colour = FAKE_C if d["decision"] is not None else GREY
        x0, x1, y0, y1 = 150, W - 150, 110, 450
        cv2.rectangle(canvas, (x0, y0), (x1, y1), (32, 27, 23), -1)
        cv2.rectangle(canvas, (x0, y0), (x1, y1), colour, 3, cv2.LINE_AA)
        if d["decision"] is None:
            head = "Pas de décision : les règles ne désignent pas la même vidéo"
        else:
            head = f"Selon nos règles, la vidéo générée est {names[d['decision']]}"
        labels += [((W // 2, y0 + 38), "VERDICT", 22, DIM, True, "mm"),
                   ((W // 2, y0 + 92), head, 36, colour, True, "mm")]
        ci = {r["key"]: r for r in self.intervals or []}         # 95 % intervals, shown only, they do not vote
        y = y0 + 150
        rule_text = dict(tv_err="Trois vues, la vidéo générée a la plus grande erreur",
                         v3_hf="Texture, la vidéo générée change le plus",
                         i1_hf="Bruit, la vidéo générée a le moins de haute fréquence")
        for key in RULES:
            v = d["votes"][key]
            line = f"{rule_text[key]} : "
            if np.isfinite(v["ratio"]):
                line += f"{names[1]} = {fmt(v['ratio'], 2)} × {names[0]}"
                r = ci.get(key)
                if r is not None and np.isfinite(r["lo"]):
                    line += f" [{fmt(r['lo'], 2)} ; {fmt(r['hi'], 2)}]"
            line += {"vote": f"  →  désigne {names[v['vote']] if v['vote'] is not None else ''}",
                     "small": "  →  écart < 5 %, ne vote pas",
                     "not_comparable": "  →  mouvements trop différents, ne vote pas",
                     "wait": "  →  trop peu d'images"}[v["status"]]
            labels.append(((W // 2, y), line, 21, TEXT if v["status"] == "vote" else DIM, False, "mm"))
            y += 40
        labels.append(((W // 2, y1 - 52), "Chaque rapport est calculé à mouvement égal ; entre crochets, "
                       "l'intervalle à 95 % par bootstrap.", 16, DIM, False, "mm"))
        labels.append(((W // 2, y1 - 26), "Comparaison de deux vidéos de la même scène, pas un détecteur.",
                       16, DIM, False, "mm"))

    # small curve of one value over the clip up to frame t, blue for the real clip and orange for the generated one
    def _spark(self, canvas, key, t, yc, rh, x0, x1, cur) -> None:
        if key not in self.ranges:
            return
        lo, hi = self.ranges[key]
        top, bot = yc - rh // 2 + 6, yc + rh // 2 - 6
        cv2.line(canvas, (x0, bot), (x1, bot), (60, 56, 52), 1)
        for side, col in ((0, REAL_C), (1, FAKE_C)):
            c = self.series[side][key][0][: t + 1]
            xs = x0 + np.arange(len(c)) * (x1 - x0) / max(self.n - 1, 1)
            ys = bot - (np.clip(c, lo, hi) - lo) / (hi - lo) * (bot - top)
            colour = col if cur else tuple(int(0.5 * v) for v in col)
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
