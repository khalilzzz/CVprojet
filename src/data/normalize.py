# Cours : Sessions 1-2 (rééchantillonnage) : protocole de normalisation des vidéos (CLAUDE.md section 6)
"""we use normalize.py to make the comparison between a real clip and a generated clip fair. the two
files rarely come out the same way: a phone films at 30 fps while a generator gives 24 fps, one
is 1080 px high and the other 1088 px, each has its own encoder and quality, and some have sound.
all of this changes the pixels, so it would change our measures for reasons that have nothing to
do with the camera. so every clip, real or generated, is re-encoded the same way, with the same
frame rate, the same size, the same H.264 quality and no sound. a clip is only made smaller, never
bigger, because enlarging it would invent detail. ffmpeg comes with the pip package
imageio-ffmpeg, so there is nothing to install by hand. the original files in data/raw/ are only
read. the result goes to data/processed/videos/<name>.mp4, next to a small <name>.json that
remembers the source and the settings, so a clip is only encoded again when one of them changes"""
from __future__ import annotations

import json
import subprocess
from pathlib import Path

from src.utils.config import REPO_ROOT

PROCESSED = REPO_ROOT / "data" / "processed" / "videos"       # default output folder


# path of the ffmpeg program shipped with imageio-ffmpeg
def _ffmpeg() -> str:
    import imageio_ffmpeg
    return imageio_ffmpeg.get_ffmpeg_exe()


# what identifies one encoding: the name, size and date of the source file, and the settings
def _stamp(src: Path, cfg: dict) -> dict:
    st = src.stat()
    return dict(source=src.name, size=st.st_size, mtime=int(st.st_mtime), params=cfg)


# re-encodes one video with the fps, size, quality and speed given in cfg, and returns the path of
# the normalized file. the file is called `name`, or like the source file when no name is given
# nothing is done if the same source was already encoded with the same settings
def normalize_video(src: Path, cfg: dict, out_dir: Path = PROCESSED, force: bool = False,
                    name: str | None = None) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    name = name or src.stem
    dst, side = out_dir / f"{name}.mp4", out_dir / f"{name}.json"
    stamp = _stamp(src, cfg)
    if not force and dst.exists() and side.exists() and json.loads(side.read_text()) == stamp:
        return dst                                             # already done with these settings
    s = int(cfg["short_side"])
    # brings the short side down to s pixels but never up, and -2 keeps the aspect ratio with an even size
    scale = (f"scale=w='if(gt(iw,ih),-2,min(iw,{s}))':h='if(gt(iw,ih),min(ih,{s}),-2)'"
             ":flags=area")
    cmd = [_ffmpeg(), "-y", "-loglevel", "error", "-i", str(src), "-an",          # -an: drop the audio
           "-vf", f"fps={cfg['fps']},{scale}",                                    # same frame rate and size
           "-c:v", "libx264", "-crf", str(cfg["crf"]), "-preset", str(cfg["preset"]),   # same encoder and quality
           "-pix_fmt", "yuv420p", str(dst)]
    done = subprocess.run(cmd, capture_output=True, text=True)
    if done.returncode != 0 or not dst.exists():
        raise RuntimeError(f"ffmpeg failed on {src.name}: {done.stderr.strip()[-400:]}")
    side.write_text(json.dumps(stamp))                         # remember what was done
    return dst
