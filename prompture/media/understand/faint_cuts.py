"""Tell faint camera cuts from flashes and fast motion.

ffmpeg's scene score is the average brightness change between two frames, so a
cut between two dark shots scores low: 0.03 to 0.2, where a bright film's cuts
score 0.2 and up. Lowering the threshold alone finds them, and also every
lightning flash and whip pan. A faint score is a cut only when both hold:

* it stands out from the scores of the frames around it (motion raises them all);
* the picture itself changed. Frames are compared by the *order* of their
  brightness, which a flash or a fade keeps and a different shot does not.

Plain Python on purpose: the ``media`` extra does not need numpy, and only the
few frames with a faint score are compared.
"""

from __future__ import annotations

from collections import Counter, deque
from collections.abc import Sequence
from itertools import accumulate
from math import sqrt
from operator import mul
from statistics import median

#: Size of the grey frames that are compared.
FRAME_W, FRAME_H = 64, 36
#: Share of the height that is compared: a wide film in a 16:9 file has black bars
#: above and below, and bars look alike in every shot.
PICTURE_HEIGHT = 0.72
#: Two frames more alike than this (rank correlation, 1 = the same) are one shot.
SAME_PICTURE = 0.6
#: How far a faint score must stand out: score / typical score around it, times how
#: different the pictures are.
STANDS_OUT = 4.0
#: Frames looked at on each side for the typical score, and the score of a still image.
AROUND = 12
STILL = 0.004


def _ranks(frame: bytes) -> list[float]:
    """Each pixel's place in the frame's brightness order; equal pixels share one."""
    count = Counter(frame)
    levels = sorted(count)
    below = accumulate((count[v] for v in levels), initial=0)
    rank = {v: b + count[v] / 2 for v, b in zip(levels, below, strict=False)}
    return [rank[v] for v in frame]


def similarity(a: bytes, b: bytes) -> float:
    """Rank correlation of two grey frames: 1 for the same picture at any brightness,
    around 0 for unrelated ones. A frame of one flat colour is like no other."""
    n = len(a)
    if a == b:
        return 1.0
    ra, rb = _ranks(a), _ranks(b)
    mid = n * n * n / 4  # n times the squared mean rank, n / 2
    va, vb = sum(map(mul, ra, ra)) - mid, sum(map(mul, rb, rb)) - mid
    if va <= 0 or vb <= 0:
        return 0.0
    return (sum(map(mul, ra, rb)) - mid) / sqrt(va * vb)


class FaintScores:
    """Scores and grey frames of one ffmpeg pass, in whatever order they arrive.

    Frames are kept only until their score is known; a faint one is compared with
    the frame before it on the spot.
    """

    def __init__(self, faint: float, threshold: float) -> None:
        self.faint, self.threshold = faint, threshold
        self.scores: dict[int, tuple[float, float]] = {}  # frame number -> time, score
        self.alike: dict[int, float] = {}  # frame number -> similarity to the one before
        self._waiting: deque[tuple[int, bytes]] = deque()
        self._last: tuple[int, bytes] | None = None
        self._next = 0

    def add_frame(self, frame: bytes) -> None:
        self._waiting.append((self._next, frame))
        self._next += 1
        self.compare()

    def compare(self, finished: bool = False) -> None:
        """Go through the frames whose score has arrived (all of them when *finished*)."""
        while self._waiting and (finished or self._waiting[0][0] in self.scores):
            n, frame = self._waiting.popleft()
            score = self.scores.get(n, (0.0, 0.0))[1]
            if self._last is not None and self.faint <= score <= self.threshold:
                self.alike[n] = similarity(self._last[1], frame)
            self._last = (n, frame)

    def cuts(self, min_shot: float) -> list[float]:
        order = sorted(self.scores)
        return pick_cuts(
            [self.scores[n][0] for n in order],
            [self.scores[n][1] for n in order],
            [self.alike.get(n, 1.0) for n in order],
            threshold=self.threshold,
            min_shot=min_shot,
        )


def pick_cuts(
    times: Sequence[float],
    scores: Sequence[float],
    alike: Sequence[float],
    *,
    threshold: float,
    min_shot: float,
) -> list[float]:
    """The times that are cuts: every score above *threshold*, plus the faint ones
    that stand out. *alike* is 1 for a frame that was not worth comparing.

    A faint cut must be the highest score within *min_shot* on both sides, so it
    never takes the place of a clear cut right after it.
    """
    out = []
    for i, (t, score) in enumerate(zip(times, scores, strict=True)):
        if score > threshold:
            out.append(t)
        elif alike[i] <= SAME_PICTURE and _highest(times, scores, i, min_shot):
            around = [*scores[max(0, i - AROUND) : i], *scores[i + 1 : i + 1 + AROUND]]
            typical = median(around) if around else 0.0
            if score / (typical + STILL) * (1 - alike[i]) >= STANDS_OUT:
                out.append(t)
    return out


def _highest(times: Sequence[float], scores: Sequence[float], i: int, reach: float) -> bool:
    j = i - 1
    while j >= 0 and times[i] - times[j] < reach:
        if scores[j] >= scores[i]:
            return False
        j -= 1
    j = i + 1
    while j < len(times) and times[j] - times[i] < reach:
        if scores[j] > scores[i]:
            return False
        j += 1
    return True
