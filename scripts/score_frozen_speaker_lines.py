#!/usr/bin/env python3
"""Score frozen line intervals against isolated ZIP tracks with cached TitaNet on CUDA."""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import re
import sys
from contextlib import redirect_stdout
from dataclasses import dataclass
from pathlib import Path
from time import perf_counter
from zipfile import ZipFile

import numpy as np
import soundfile as sf
from scipy.signal import resample_poly

SAMPLE_RATE = 16_000
WINDOW_SECONDS = 3
MIN_SECONDS = 1
MIN_COSINE = 0.40
MIN_MARGIN = 0.15
ENROLLMENT_BLOCK_SECONDS = 90
ENROLLMENT_SCAN_BLOCKS = 30
ENROLLMENT_CLIPS = 8


@dataclass(frozen=True)
class Line:
    number: int
    start: float
    end: float


def read_lines(stream):
    previous = 0
    for raw in stream:
        row = json.loads(raw)
        if set(row) != {"number", "start", "end"}:
            raise ValueError("Expected JSONL with only number, start and end")
        line = Line(**row)
        if (
            type(line.number) is not int
            or line.number <= previous
            or not 0 <= line.start <= line.end < math.inf
        ):
            raise ValueError("Expected increasing line numbers and finite, ordered timestamps")
        previous = line.number
        yield line


def unit(vectors):
    norms = np.linalg.norm(vectors, axis=-1, keepdims=True)
    if np.any(~np.isfinite(norms) | (norms <= 0)):
        raise ValueError("Invalid speaker embedding")
    return vectors / norms


def resample(wave, source_rate):
    divisor = math.gcd(SAMPLE_RATE, source_rate)
    return resample_poly(wave, SAMPLE_RATE // divisor, source_rate // divisor)


def enrollment_clips(track):
    rate = track.samplerate
    window = WINDOW_SECONDS * rate
    frame = rate // 20
    selected = 0
    for _ in range(ENROLLMENT_SCAN_BLOCKS):
        block = track.read(ENROLLMENT_BLOCK_SECONDS * rate, dtype="float32", always_2d=True)
        usable = len(block) // window * window
        if not usable:
            break
        clips = block[:usable].mean(axis=1).reshape(-1, window)
        frames = clips[:, : window // frame * frame].reshape(len(clips), -1, frame)
        active = (np.mean(frames**2, axis=2) >= 0.008**2).mean(axis=1)
        best = int(active.argmax())
        if active[best] >= 0.5:
            yield resample(clips[best], rate)
            selected += 1
            if selected == ENROLLMENT_CLIPS:
                break


def enrollment_members(archive, speakers):
    members = {}
    for speaker in speakers:
        pattern = re.compile(rf"(?:\d+-)?{re.escape(speaker)}(?:_\d+)?", re.IGNORECASE)
        matches = [
            name
            for name in archive.namelist()
            if Path(name).suffix.lower() in {".ogg", ".flac", ".wav"}
            and pattern.fullmatch(Path(name).stem)
        ]
        if len(matches) != 1:
            raise ValueError(f"Expected one isolated track for {speaker} in {archive.filename}")
        members[speaker] = matches[0]
    return members


class TitaNet:
    def __init__(self, model_path):
        os.environ["HF_HUB_OFFLINE"] = "1"
        os.environ["TRANSFORMERS_OFFLINE"] = "1"
        os.environ["WANDB_MODE"] = "disabled"
        import torch
        from nemo.collections.asr.models import EncDecSpeakerLabelModel
        from nemo.utils import logging as nemo_logging

        if not torch.cuda.is_available():
            raise RuntimeError("Frozen-line scoring requires CUDA")
        nemo_logging.set_verbosity(nemo_logging.ERROR)
        self.torch = torch
        self.model = EncDecSpeakerLabelModel.restore_from(
            str(model_path), map_location="cuda"
        ).eval()

    def embed(self, clips):
        vectors = []
        for offset in range(0, len(clips), 24):
            batch = clips[offset : offset + 24]
            lengths = [len(clip) for clip in batch]
            waveforms = np.zeros((len(batch), max(lengths)), dtype=np.float32)
            for index, clip in enumerate(batch):
                waveforms[index, : lengths[index]] = clip
            with self.torch.inference_mode():
                _, embeddings = self.model(
                    input_signal=self.torch.from_numpy(waveforms).cuda(),
                    input_signal_length=self.torch.tensor(lengths, device="cuda"),
                )
            vectors.append(unit(embeddings.cpu().numpy()))
        return np.concatenate(vectors)


def enroll(model, archives, speakers):
    session_profiles = []
    for source in archives:
        with ZipFile(source) as archive:
            members = enrollment_members(archive, speakers)
            profiles = []
            for speaker in speakers:
                with archive.open(members[speaker]) as member, sf.SoundFile(member) as track:
                    clips = list(enrollment_clips(track))
                if len(clips) < 4:
                    raise ValueError(f"Fewer than four active enrollment clips for {speaker}")
                profiles.append(unit(model.embed(clips).mean(axis=0)))
                print(f"Enrollment {source.name} {speaker} clips={len(clips)}", file=sys.stderr)
            session_profiles.append(profiles)
    return unit(np.mean(session_profiles, axis=0))


def line_clips(recording, line):
    rate = recording.samplerate
    start, end = round(line.start * rate), round(line.end * rate)
    if end > recording.frames:
        raise ValueError(f"Line {line.number} extends beyond the recording")
    duration = end - start
    if line.end - line.start + 1e-9 < MIN_SECONDS:
        return []
    recording.seek(start)
    wave = recording.read(duration, dtype="float32", always_2d=True).mean(axis=1)
    if len(wave) != duration:
        raise ValueError(f"Could not read all audio for line {line.number}")
    count = math.ceil(duration / (WINDOW_SECONDS * rate))
    return [resample(clip, rate) for clip in np.array_split(wave, count)]


def score_batch(model, profiles, speakers, batch):
    clips = [clip for _, windows in batch for clip in windows]
    scores = iter(model.embed(clips) @ profiles.T) if clips else iter(())
    for number, windows in batch:
        if not windows:
            yield number, "", "", 1
            continue
        mean_scores = np.mean([next(scores) for _ in windows], axis=0)
        runner_up, winner = mean_scores.argsort()[-2:]
        margin = float(mean_scores[winner] - mean_scores[runner_up])
        abstained = mean_scores[winner] < MIN_COSINE or margin < MIN_MARGIN
        yield number, speakers[winner], f"{margin:.6f}", int(abstained)


def score(model, profiles, speakers, recording, lines):
    batch = []
    for line in lines:
        batch.append((line.number, line_clips(recording, line)))
        if len(batch) == 24:
            yield from score_batch(model, profiles, speakers, batch)
            batch.clear()
    if batch:
        yield from score_batch(model, profiles, speakers, batch)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True, help="Cached TitaNet-small .nemo file")
    parser.add_argument("--audio", type=Path, required=True)
    parser.add_argument("--enrollment", type=Path, action="append", required=True)
    parser.add_argument("--speaker", action="append", required=True)
    args = parser.parse_args()
    if len(args.speaker) < 2 or len({name.casefold() for name in args.speaker}) != len(
        args.speaker
    ):
        parser.error("provide at least two distinct speaker handles")
    for path in [args.model, args.audio, *args.enrollment]:
        if not path.is_file():
            parser.error(f"missing local input {path}")

    lines = list(read_lines(sys.stdin))
    if not lines:
        parser.error("provide at least one line on stdin")
    started = perf_counter()
    with redirect_stdout(sys.stderr):
        model = TitaNet(args.model)
        loaded = perf_counter()
        profiles = enroll(model, args.enrollment, args.speaker)
    enrolled = perf_counter()
    # Batch before writing so a failed read or score cannot leave a partial result table.
    with sf.SoundFile(args.audio) as recording, redirect_stdout(sys.stderr):
        rows = list(score(model, profiles, args.speaker, recording, lines))
    finished = perf_counter()
    writer = csv.writer(sys.stdout, delimiter="\t", lineterminator="\n")
    writer.writerow(["line_number", "proposed_speaker", "margin", "abstained"])
    writer.writerows(rows)
    print(
        f"Timing model={loaded - started:.2f}s enrollment={enrolled - loaded:.2f}s "
        f"scoring={finished - enrolled:.2f}s lines={len(rows)}",
        file=sys.stderr,
    )


if __name__ == "__main__":
    main()
