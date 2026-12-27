"""Tests for faint camera cuts (prompture.media.understand.faint_cuts).

The real-ffmpeg tests build a dark clip: three different pictures at an eighth of
their brightness, two seconds each, with a lightning flash inside the second.
"""

from __future__ import annotations

import shutil
import subprocess
import tempfile
import threading
from pathlib import Path

import pytest

from prompture.media.understand import faint_cuts as fc
from prompture.media.understand import frames as fr

HAVE_FFMPEG = shutil.which("ffmpeg") is not None and shutil.which("ffprobe") is not None
needs_ffmpeg = pytest.mark.skipif(not HAVE_FFMPEG, reason="ffmpeg/ffprobe not installed")

PICTURE = bytes((x * 7 + y * 13) % 200 for y in range(fc.FRAME_H) for x in range(fc.FRAME_W))
OTHER = bytes((x * x + y * 5) % 200 for y in range(fc.FRAME_H) for x in range(fc.FRAME_W))


@pytest.fixture(scope="module")
def dark_shots(tmp_path_factory) -> Path:
    out = tmp_path_factory.mktemp("dark") / "dark.mkv"
    dark = "lutyuv=y='16+(val-16)/8':u='128+(val-128)/8':v='128+(val-128)/8'"
    flash = "lutyuv=y='16+(val-16)*2':enable='between(t,1,1.1)'"
    size = "s=320x180:r=24:d=2"
    subprocess.run(
        ["ffmpeg", "-v", "error", "-y",
         "-f", "lavfi", "-i", f"testsrc2={size}",
         "-f", "lavfi", "-i", f"smptebars={size}",
         "-f", "lavfi", "-i", f"testsrc={size}",
         "-filter_complex",
         f"[0:v]format=yuv420p,{dark}[a];[1:v]format=yuv420p,{dark},{flash}[b];[2:v]format=yuv420p,{dark}[c];"
         "[a][b][c]concat=n=3:v=1:a=0[v]",
         "-map", "[v]", "-c:v", "ffv1", str(out)],
        check=True,
    )  # fmt: skip
    return out


def starts(shots: list[fr.Shot]) -> list[float]:
    return [round(s.start, 1) for s in shots]


@needs_ffmpeg
def test_cuts_between_dark_shots_are_found_and_a_flash_is_not(dark_shots):
    # the scores of these cuts are far below the threshold a bright film needs
    assert starts(fr.detect_shots(dark_shots, method="ffmpeg", threshold=0.2)) == [0.0]
    # a lower threshold alone finds them, together with the flash
    assert starts(fr.detect_shots(dark_shots, method="ffmpeg", threshold=0.03)) == [0.0, 2.0, 3.0, 4.0]
    shots = fr.detect_shots(dark_shots, method="ffmpeg", threshold=0.2, faint_threshold=0.03)
    assert starts(shots) == [0.0, 2.0, 4.0]


@needs_ffmpeg
def test_faint_cuts_in_a_range_and_in_pieces(dark_shots, monkeypatch):
    part = fr.detect_shots(dark_shots, start=1.0, end=5.0, method="ffmpeg", threshold=0.2, faint_threshold=0.03)
    assert starts(part) == [1.0, 2.0, 4.0]
    monkeypatch.setattr(fr, "MIN_PIECE", 1.0)
    seen: list[float] = []
    pieces = fr.detect_shots(dark_shots, method="ffmpeg", threshold=0.2, faint_threshold=0.03,
                             workers=3, progress=seen.append)  # fmt: skip
    assert starts(pieces) == [0.0, 2.0, 4.0]
    assert all(0 <= t <= 6.5 for t in seen)


@needs_ffmpeg
def test_a_file_that_cannot_be_read_is_an_error(tmp_path):
    bad = tmp_path / "bad.mkv"
    bad.write_bytes(b"not a video")
    with pytest.raises(fr.MediaProcessingError, match="ffmpeg shot detection failed"):
        fr.detect_shots(bad, end=5.0, method="ffmpeg", threshold=0.2, faint_threshold=0.03)


def test_the_faint_pass_can_be_cancelled(monkeypatch):
    killed = []

    class Hung:
        pid = -1  # no such process
        returncode = stdout = stderr = None

        def __init__(self, *a, **k):
            pass

        def poll(self):
            return -9 if killed else None

        def wait(self, timeout=None):
            if killed:
                return -9
            raise subprocess.TimeoutExpired("ffmpeg", timeout)

        def kill(self):
            killed.append(True)

    monkeypatch.setattr(fr, "tool_path", lambda name: name)
    monkeypatch.setattr(fr.subprocess, "Popen", Hung)
    stop = threading.Event()
    stop.set()
    with pytest.raises(fr.ShotDetectionCancelled):
        fr.detect_shots("film.mkv", end=10.0, method="ffmpeg", threshold=0.2, faint_threshold=0.03, cancel=stop)
    assert killed


@needs_ffmpeg
@pytest.mark.parametrize("faint", [None, 0.03])
def test_a_stopped_pass_leaves_nothing_behind(tmp_path, monkeypatch, faint):
    # With a launcher as ffmpeg (Chocolatey on Windows) the real one used to live on and
    # hold cuts.txt: removing the temp folder then failed and hid the reason for the stop.
    clip, temp = tmp_path / "long.mkv", tmp_path / "temp"
    temp.mkdir()
    subprocess.run(["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "testsrc2=s=64x36:r=24:d=900", "-c:v", "mpeg4",
                    str(clip)], check=True)  # fmt: skip
    monkeypatch.setattr(tempfile, "tempdir", str(temp))
    stop = threading.Event()
    stop.set()
    before = set(threading.enumerate())
    with pytest.raises(fr.ShotDetectionCancelled):  # the height keeps ffmpeg busy for minutes
        fr.detect_shots(clip, method="ffmpeg", height=3000, threshold=0.2, faint_threshold=faint, cancel=stop)
    assert list(temp.iterdir()) == []
    assert set(threading.enumerate()) <= before  # nobody holds the pipes, so ffmpeg is gone


def test_a_failed_hardware_pass_with_faint_cuts_runs_again_in_software(monkeypatch):
    calls = []

    def fake(path, start, end, threshold, height, timeout, cancel, progress, hwaccel, *, faint, min_shot):
        calls.append((hwaccel, faint))
        if hwaccel:
            raise fr.MediaProcessingError("no such device")
        return [2.0]

    monkeypatch.setattr(fr, "_ffmpeg_cuts_faint", fake)
    shots = fr.detect_shots("film.mkv", method="ffmpeg", end=6.0, threshold=0.2, faint_threshold=0.03, hwaccel="cuda")
    assert calls == [("cuda", 0.03), (None, 0.03)] and starts(shots) == [0.0, 2.0]


def test_similarity_ignores_brightness_but_not_the_picture():
    assert fc.similarity(PICTURE, PICTURE) == 1.0
    brighter = bytes(min(255, v + 40) for v in PICTURE)
    assert fc.similarity(PICTURE, brighter) == pytest.approx(1.0)
    assert fc.similarity(PICTURE, OTHER) < 0.3
    assert fc.similarity(PICTURE, bytes(len(PICTURE))) == 0.0  # a black frame


def pick(scores, alike, min_shot=0.4):
    times = [i / 24 for i in range(len(scores))]
    return [round(t * 24) for t in fc.pick_cuts(times, scores, alike, threshold=0.2, min_shot=min_shot)]


def test_a_faint_score_must_stand_out_and_change_the_picture():
    still = [0.001] * 20
    one = [1.0] * 20 + [0.1] + [1.0] * 20
    assert pick([*still, 0.08, *still], one) == [20]
    assert pick([*still, 0.08, *still], [1.0] * 20 + [0.9] + [1.0] * 20) == []  # a flash
    busy = [0.05, 0.07] * 10
    assert pick([*busy, 0.09, *busy], one) == []  # fast motion: everything around scores too


def test_a_faint_score_never_replaces_a_clear_cut_beside_it():
    still = [0.001] * 20
    scores = [*still, 0.08, 0.001, 0.001, 0.5, *still]
    alike = [1.0] * 20 + [0.1] + [1.0] * 23
    assert pick(scores, alike) == [23]


def test_frames_and_scores_may_arrive_in_any_order():
    frames = [PICTURE, PICTURE, OTHER, OTHER]
    scores = {0: (0.0, 0.0), 1: (0.5, 0.001), 2: (1.0, 0.08), 3: (1.5, 0.001)}
    late = fc.FaintScores(0.03, 0.2)
    for f in frames:
        late.add_frame(f)
    late.scores.update(scores)
    late.compare(finished=True)
    early = fc.FaintScores(0.03, 0.2)
    early.scores.update(scores)
    for f in frames:
        early.add_frame(f)
    assert late.alike == early.alike and list(late.alike) == [2]
    assert late.cuts(0.4) == early.cuts(0.4) == [1.0]
