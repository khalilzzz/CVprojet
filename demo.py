"""we made this file to show everything the project does on one pair of videos, a real clip and a
generated clip of the same scene. it is the command to run to test the project:
    python demo.py data/raw/videos/real/vid6.mp4 data/raw/videos/fake/vid6fake.mp4
    python demo.py REAL FAKE --no-window          # only writes the mp4
    python demo.py REAL FAKE --no-video           # only the verdict and the csv, fast once the clips are measured
    python demo.py REAL FAKE --speed 0.5          # fixed slow motion, the clip loops if it is too short
    python demo.py REAL FAKE --lang fr            # texts on the frames in french
first both clips are normalized the same way by src/data/normalize.py, so they have the same fps,
the same size and the same encoding. then every frame of both clips is measured by
src/demo/measure.py, which takes about 1 s per frame and per clip and keeps the result in
results/demo/cache/. src/demo/verdict.py then applies our three rules at equal motion: the
generated clip has the larger three-view error, the larger texture change and the smaller share of
high frequency noise, and the clip named by at least two rules is called generated. src/demo/render.py
draws a 15 s video where the two clips play side by side, one method is drawn per chapter, the values
are in a table, the decision of the rules is updated at every frame and the verdict comes at the end.
the video goes to results/demo/<real>_vs_<fake>.mp4, the values and the verdict go to a csv next to
it, and the video plays in a window.
in the window, space pauses, the left and right arrows or a and d move one frame, the keys 1 to 6
jump to a chapter, f switches to full screen, and q or esc quits. the video restarts at the end"""
from __future__ import annotations

import argparse
import csv
import sys
import time
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:                          # so that "src" can be imported from anywhere
    sys.path.insert(0, str(ROOT))

from src.data.normalize import normalize_video  # noqa: E402
from src.demo import measure, render, verdict  # noqa: E402
from src.utils.config import load_config  # noqa: E402

OUT = ROOT / "results" / "demo"                       # where the videos and csv files go


# plans the output video: for each output frame, which source frame to show and in which chapter
# speed "auto" stretches the clip so that it lasts exactly as long as all the chapters together
def timeline(n: int, fps_src: float, chapters: list[dict], fps_out: float, speed) -> list[tuple[int, str]]:
    bounds = np.cumsum([0.0] + [float(c["seconds"]) for c in chapters])   # start time of each chapter
    n_out = int(round(bounds[-1] * fps_out))
    out = []
    for k in range(n_out):
        tau = k / fps_out
        c = chapters[min(int(np.searchsorted(bounds, tau, side="right")) - 1, len(chapters) - 1)]["key"]
        src = min(n - 1, k * n // n_out) if speed == "auto" else int(tau * float(speed) * fps_src) % n
        out.append((src, c))
    return out


# writes the frames to an h.264 mp4 with the ffmpeg of imageio-ffmpeg, printing the progress
def write_mp4(path: Path, frames_iter, fps: float, n: int) -> None:
    import imageio_ffmpeg
    w = imageio_ffmpeg.write_frames(str(path), (render.W, render.H), fps=fps, codec="libx264",
                                    quality=None, output_params=["-crf", "18", "-preset", "medium"],
                                    macro_block_size=8, pix_fmt_in="rgb24")
    w.send(None)
    t0 = time.time()
    for k, img in enumerate(frames_iter):
        w.send(np.ascontiguousarray(img[..., ::-1]))      # opencv works in bgr and ffmpeg expects rgb
        if (k + 1) % 48 == 0 or k + 1 == n:
            print(f"\r[render] {k + 1}/{n} frames ({time.time() - t0:.0f} s)", end="", flush=True)
    w.close()
    print()


# plays the mp4 in a window at its frame rate, with the keys listed at the top of this file
def play(path: Path, fps: float, chapter_starts: list[int]) -> None:
    name = "Real vs AI - demo (space: pause, arrows: one frame, 1-6: chapter, f: full screen, q: quit)"
    cap = cv2.VideoCapture(str(path))
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    cv2.namedWindow(name, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(name, 1600, 900)
    idx, paused, full, seek = 0, False, False, True
    frame = None
    while True:
        t0 = time.time()
        if seek:
            cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
            seek = False
        if not paused or frame is None:
            ok, frame = cap.read()
            if not ok:                                   # end: start again
                idx, seek, frame = 0, True, None
                continue
            idx += 1
        cv2.imshow(name, frame)
        wait = max(1, int(1000 / fps - (time.time() - t0) * 1000))   # keep the real frame rate
        key = cv2.waitKeyEx(wait)
        if key in (ord("q"), 27) or cv2.getWindowProperty(name, cv2.WND_PROP_VISIBLE) < 1:
            break
        if key == ord(" "):
            paused = not paused
        elif key in (2424832, ord("a")):                 # left arrow
            idx, seek, paused, frame = max(0, idx - 2), True, True, None
        elif key in (2555904, ord("d")):                 # right arrow
            seek, paused, frame = True, True, None
        elif ord("1") <= key <= ord("9") and key - ord("1") < len(chapter_starts):   # jump to a chapter
            idx, seek, frame = chapter_starts[key - ord("1")], True, None
        elif key == ord("f"):                            # full screen on / off
            full = not full
            cv2.setWindowProperty(name, cv2.WND_PROP_FULLSCREEN,
                                  cv2.WINDOW_FULLSCREEN if full else cv2.WINDOW_NORMAL)
        idx = min(idx, n - 1)
    cap.release()
    cv2.destroyAllWindows()


# writes to one csv the medians over the clip, the vote of each rule, the decision and the
# 95 % interval of each ratio
def write_csv(path: Path, ids: list[str], series: list[dict], n: int, ints: list[dict], vcfg: dict) -> None:
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["section", "indicator", "real", "generated", "gap_pct", "ci_low", "ci_high",
                    "motion_overlap", "call", "real_id", "generated_id"])
        for key, label, *_ in measure.INDICATORS:
            vr, vf = series[0][key][1][n - 1], series[1][key][1][n - 1]
            ok = np.isfinite(vr) and np.isfinite(vf) and abs(vr) > 1e-9
            w.writerow(["median", key, vr, vf, (vf - vr) / abs(vr) * 100 if ok else np.nan,
                        "", "", "", "", ids[0], ids[1]])
        dec = verdict.decide(series[0], series[1], vcfg)
        for key, v in dec["votes"].items():
            w.writerow(["rule", key, "", v["ratio"], "", "", "", "", v["status"] if v["vote"] is None
                        else ids[v["vote"]], ids[0], ids[1]])
        w.writerow(["decision", "", "", "", "", "", "", "",
                    "" if dec["decision"] is None else ids[dec["decision"]], ids[0], ids[1]])
        for r in verdict.rows(ints):                    # 95 % intervals, shown only, they do not vote
            w.writerow(["interval", r["indicator"], "", r["ratio_at_equal_motion"], "",
                        r["ci_low"], r["ci_high"], r["motion_overlap"], r["call"], ids[0], ids[1]])


# reads the options, normalizes and measures the two clips, writes the csv and the video, plays it
def main() -> None:
    ap = argparse.ArgumentParser(description="Side-by-side demo of the course methods on a real and a generated clip.")
    ap.add_argument("real", help="real video")
    ap.add_argument("fake", help="generated video")
    ap.add_argument("--config", default="configs/demo.yaml")
    ap.add_argument("--speed", help="playback speed of the clips (default: auto, fills the chapters)")
    ap.add_argument("--out", help="output MP4 (default results/demo/<real>_vs_<fake>.mp4)")
    ap.add_argument("--workers", type=int)
    ap.add_argument("--lang", choices=("en", "fr"), default="en", help="language of the texts drawn on the frames")
    ap.add_argument("--force", action="store_true", help="recompute the measurements")
    ap.add_argument("--no-window", action="store_true", help="only write the MP4")
    ap.add_argument("--no-video", action="store_true",
                    help="no MP4 and no window: print the verdict and write the CSV only")
    args = ap.parse_args()
    for stream in (sys.stdout, sys.stderr):              # windows consoles are not utf-8 by default
        try:
            stream.reconfigure(errors="replace")
        except AttributeError:
            pass

    render.set_lang(args.lang)
    dcfg = load_config(args.config)                      # demo settings, the chapters and the verdict
    cfg = load_config(dcfg["pipeline_config"])           # measure settings, the normalization, v1 and i1
    cfg["demo"] = dcfg["demo"]
    chapters = dcfg["chapters"]
    speed = args.speed or cfg["demo"].get("speed", "auto")
    workers = args.workers or int(cfg["demo"].get("workers", 6))

    paths = [Path(args.real), Path(args.fake)]
    ids = [p.stem for p in paths]
    if ids[0] == ids[1]:                                 # two files with the same name
        ids = [ids[0] + "_real", ids[1] + "_fake"]
    t0 = time.time()
    norm = [normalize_video(p, cfg["normalize"], name=i) for p, i in zip(paths, ids)]
    colour, fps = zip(*[measure.read_clip(p, cfg["frames"]) for p in norm])
    if min(colour[0][0].shape[:2]) != min(colour[1][0].shape[:2]):   # a clip smaller than 1080p is never enlarged
        print(f"[demo] warning: the two clips do not have the same size after normalization "
              f"({colour[0][0].shape[1]}x{colour[0][0].shape[0]} and {colour[1][0].shape[1]}x"
              f"{colour[1][0].shape[0]}), the pixel values are not comparable", flush=True)
    n = min(len(c) for c in colour)                      # both clips cut to the same length
    colour = [list(c[:n]) for c in colour]
    print(f"[demo] {ids[0]} vs {ids[1]}: {n} frames each ({n / fps[0]:.1f} s at {fps[0]:.0f} fps), "
          f"{colour[0][0].shape[1]}x{colour[0][0].shape[0]} after normalization", flush=True)
    grays = [[cv2.cvtColor(f, cv2.COLOR_BGR2GRAY) for f in c] for c in colour]
    meas = measure.measure_clips([(i, p, g) for i, p, g in zip(ids, norm, grays)], cfg,
                                 workers=workers, force=args.force,
                                 log=lambda s: print(s, flush=True))
    meas = [meas[i] for i in ids]
    series = [measure.indicator_series(m) for m in meas]
    print(f"[demo] measurements ready ({time.time() - t0:.0f} s)", flush=True)
    vcfg = dict(dcfg.get("verdict") or {}, seed=cfg.get("seed", 0))
    ints = verdict.intervals(series[0], series[1], vcfg)  # 95 % intervals of the three ratios, shown only
    out = Path(args.out) if args.out else OUT / f"{ids[0]}_vs_{ids[1]}.mp4"
    out.parent.mkdir(parents=True, exist_ok=True)
    write_csv(out.with_suffix(".csv"), ids, series, n, ints, vcfg)

    fps_out = float(cfg["demo"].get("fps_out", 24))
    tl = timeline(n, fps[0], chapters, fps_out, speed)   # which frame in which chapter
    if not args.no_video:
        rend = render.Renderer((paths[0].stem, paths[1].stem), tuple(colour),
                               tuple(meas), tuple(series), fps[0], cfg["demo"], [c["key"] for c in chapters],
                               intervals=ints, verdict_cfg=vcfg)
        write_mp4(out, (rend.frame(src, ch) for src, ch in tl), fps_out, len(tl))
        print(f"[demo] {len(tl) / fps_out:.1f} s of video -> {out}")

    print("\nmedian over the clip            real        generated")    # summary in the terminal
    for key, label, *_ in measure.INDICATORS:
        vr, vf = series[0][key][1][n - 1], series[1][key][1][n - 1]
        print(f"  {label.replace('−', '-')[:52]:52s} {vr:9.3f}   {vf:9.3f}")
    dec = verdict.decide(series[0], series[1], vcfg)
    name = "no decision" if dec["decision"] is None else ids[dec["decision"]]
    print(f"\nGENERATED CLIP ACCORDING TO THE THREE RULES: {name}")
    for r in ints:                                       # one line per rule, all three vote
        v = dec["votes"][r["key"]]
        who = ids[v["vote"]] if v["vote"] is not None else v["status"]
        print(f"  {verdict.describe(r)}, motion overlap {r['overlap']:.0%} -> {who}")
    print(f"[demo] values and verdict -> {out.with_suffix('.csv')}")
    if not args.no_window and not args.no_video:
        starts, k = [], 0                                # first frame of each chapter, for the keys 1-6
        for c in chapters:
            starts.append(int(round(k * fps_out)))
            k += float(c["seconds"])
        play(out, fps_out, starts)


if __name__ == "__main__":
    main()
