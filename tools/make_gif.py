"""렌더링한 프레임(H×W×3 uint8 목록)을 README용 고화질 GIF로 만든다. 모든 과제의 영상 스크립트가 함께 쓴다.

    from make_gif import frames_to_gif
    frames_to_gif(frames, "figures/videos/x.gif", fps=30, width=480)
"""
from __future__ import annotations

import subprocess
from pathlib import Path

import numpy as np


def ffmpeg_exe() -> str:
    import imageio_ffmpeg

    return imageio_ffmpeg.get_ffmpeg_exe()


def frames_to_gif(frames, out_path, fps: float = 30, width: int = 480, loop: int = 0, dither: str = "sierra2_4a",
                  colors: int = 256) -> Path:
    """dither: sierra2_4a(기본, 가장 부드러움) 또는 bayer(바닥 무늬처럼 화면 전체가 움직이는 영상에서 파일이 훨씬 작다)."""
    frames = [np.ascontiguousarray(f[..., :3], dtype=np.uint8) for f in frames]
    if not frames:
        raise ValueError("프레임이 없다")
    h, w = frames[0].shape[:2]
    if any(f.shape[:2] != (h, w) for f in frames):
        raise ValueError("프레임 크기가 서로 다르다")
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    width = min(width, w) // 2 * 2
    vf = (f"scale={width}:-2:flags=lanczos,split[a][b];"
          f"[a]palettegen=max_colors={colors}:stats_mode=diff[p];"
          f"[b][p]paletteuse=dither={'bayer:bayer_scale=3' if dither == 'bayer' else dither}:diff_mode=rectangle")
    cmd = [ffmpeg_exe(), "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{w}x{h}",
           "-r", str(fps), "-i", "-", "-filter_complex", vf, "-loop", str(loop), str(out)]
    proc = subprocess.run(cmd, input=b"".join(f.tobytes() for f in frames), capture_output=True)
    if proc.returncode != 0:
        raise RuntimeError(proc.stderr.decode(errors="replace")[-2000:])
    return out


if __name__ == "__main__":  # 자체 시험: 움직이는 원 2초
    import sys

    yy, xx = np.mgrid[0:240, 0:320]
    frames = []
    for t in range(60):
        cx, cy = 60 + 3 * t, 120 + 60 * np.sin(t / 8)
        img = np.full((240, 320, 3), 245, np.uint8)
        img[(xx - cx) ** 2 + (yy - cy) ** 2 < 400] = (42, 120, 214)
        frames.append(img)
    p = frames_to_gif(frames, sys.argv[1] if len(sys.argv) > 1 else "/tmp/make_gif_test.gif", fps=30, width=320)
    print(p, p.stat().st_size, "bytes")
