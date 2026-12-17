from __future__ import annotations

import sys
from io import BytesIO
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from score_frozen_speaker_lines import Line, line_clips, read_lines, score_batch  # noqa: E402


def test_manifest_rejects_speech_and_duplicate_line_numbers():
    with pytest.raises(ValueError, match="only number, start and end"):
        list(read_lines(['{"number": 1, "start": 1.0, "end": 2.0, "text": "example"}']))

    interval = '{"number": 3, "start": 4.0, "end": 5.0}'
    with pytest.raises(ValueError, match="increasing line numbers"):
        list(read_lines([interval, interval]))


def test_reads_only_the_frozen_interval_and_abstains_on_short_lines():
    rate = 16_000
    audio = np.repeat(np.arange(9, dtype=np.float32), rate)
    buffer = BytesIO()
    sf.write(buffer, audio, rate, format="WAV", subtype="FLOAT")
    buffer.seek(0)
    with sf.SoundFile(buffer) as recording:
        clips = line_clips(recording, Line(1, 1.0, 7.0))
        assert [len(clip) for clip in clips] == [3 * rate, 3 * rate]
        np.testing.assert_array_equal(np.concatenate(clips), audio[rate : 7 * rate])
        assert line_clips(recording, Line(2, 1.0, 1.99)) == []
        assert len(line_clips(recording, Line(3, 7.12, 8.12))[0]) == rate


def test_scores_all_roster_candidates_before_applying_the_abstention_gates():
    class FixedScores:
        def embed(self, clips):
            assert len(clips) == 4
            return np.array([[0.9, 0.2, 0.3], [0.3, 0.2, 0.5], [0.6, 0.65, 0.4], [0.3, 0, 0.1]])

    window = np.zeros(1)
    batch = [(1, [window, window]), (2, [window]), (3, [window]), (4, [])]
    assert list(score_batch(FixedScores(), np.eye(3), ["a", "b", "c"], batch)) == [
        (1, "a", "0.200000", 0),
        (2, "b", "0.050000", 1),
        (3, "a", "0.200000", 1),
        (4, "", "", 1),
    ]
