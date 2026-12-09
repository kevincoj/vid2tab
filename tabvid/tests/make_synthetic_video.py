"""Make the small synthetic TAB video the Windows smoke test runs (committed: tabvid/tests/data/synthetic-tab.mp4).

    .venv/bin/python tabvid/tests/make_synthetic_video.py [OUT.mp4]

A title card, then three pages of a 6-line TAB staff with four measures each (12 measures, numbered 1, 5, 9
over each page's first measure), each page held 4 s, at 10 fps. Drawn with OpenCV and encoded with the
pinned imageio-ffmpeg, so it is the same video every time it is made on the same machine. Not a real video:
no YouTube download is ever needed to test with it."""
import sys
from pathlib import Path

import cv2
import numpy as np

OUT = Path(__file__).parent / 'data' / 'synthetic-tab.mp4'
W, H, FPS, HOLD = 960, 304, 10, 4
SP, TOP, LEFT, MEASURE, PER_PAGE = 18, 110, 40, 220, 4
LINES = [TOP + i * SP for i in range(6)]
PAGES = 3


def title_card():
    image = np.full((H, W, 3), 250, np.uint8)
    cv2.putText(image, 'Synthetic TAB', (300, 160), cv2.FONT_HERSHEY_SIMPLEX, 1.4, (30, 30, 30), 2, cv2.LINE_AA)
    return image


def page(k):
    """Page k (0-based): staff, barlines, four fret digits per measure, the first measure's number above."""
    image = np.full((H, W, 3), 250, np.uint8)
    right = LEFT + PER_PAGE * MEASURE
    for y in LINES:
        cv2.line(image, (LEFT, y), (right, y), (120, 120, 120), 1)
    for b in range(PER_PAGE + 1):
        x = LEFT + b * MEASURE
        cv2.line(image, (x, LINES[0]), (x, LINES[-1]), (0, 0, 0), 2)
    rng = np.random.default_rng(k + 1)
    for m in range(PER_PAGE):
        for slot in range(4):
            line = int(rng.integers(0, 6))
            x, y = LEFT + m * MEASURE + 30 + slot * 45, LINES[line]
            text = str(int(rng.integers(0, 13)))
            (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, .5, 1)
            image[y - th // 2 - 2:y + th // 2 + 3, x - 2:x + tw + 2] = 250      # digits sit on a gap in the line
            cv2.putText(image, text, (x, y + th // 2), cv2.FONT_HERSHEY_SIMPLEX, .5, (0, 0, 0), 1, cv2.LINE_AA)
    cv2.putText(image, str(1 + k * PER_PAGE), (LEFT + 4, TOP - 14), cv2.FONT_HERSHEY_SIMPLEX, .55, (0, 0, 0), 1,
                cv2.LINE_AA)
    return image


def frames():
    yield from [title_card()] * FPS
    for k in range(PAGES):
        yield from [page(k)] * (HOLD * FPS)


def main(out=OUT):
    import imageio_ffmpeg
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    writer = imageio_ffmpeg.write_frames(str(out), (W, H), fps=FPS, codec='libx264', quality=None,
                                         output_params=['-crf', '28', '-preset', 'veryslow', '-g', str(FPS * HOLD)],
                                         pix_fmt_out='yuv420p', macro_block_size=8, ffmpeg_log_level='error')
    writer.send(None)
    for image in frames():
        writer.send(np.ascontiguousarray(cv2.cvtColor(image, cv2.COLOR_BGR2RGB)))
    writer.close()
    print(f'{out}: {out.stat().st_size // 1024} KB')


if __name__ == '__main__':
    main(*sys.argv[1:])
