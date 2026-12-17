# Frozen-line speaker scoring

`scripts/score_frozen_speaker_lines.py` measures whether an independent acoustic matcher can
identify the owners of already transcribed lines. Run it on the WSL CUDA workstation with the
existing transcriber Python runtime, NeMo ASR, SoundFile, SciPy, and a cached TitaNet-small
`.nemo` checkpoint. Keep recordings and the checkpoint on the workstation.

Feed one JSON object per line on stdin with `number` (the original one-based line number), `start`,
and `end` (the original subsecond times in seconds). Line numbers must increase. Join the released
TXT to its timed export before selecting the test rows. Keep released labels, expected identities,
and transcript text out of the scorer input. Pass a handle for every candidate and a multitrack ZIP
for each enrollment session. Each ZIP must contain exactly one OGG, FLAC, or WAV track for every
handle. Standard track names such as `2-player_b_0.ogg` are accepted.

From the worktree, use SSH to run the script with the workstation's existing Python. This example
streams only the script and the interval manifest to WSL. Set the example paths for that workstation.
The Linux network namespace prevents the scoring process from reaching external services.

```bash
python3 -c '
import shlex, subprocess, sys
from pathlib import Path

command = ["unshare", "-Urn", "/path/to/cuda/bin/python", "-B", "-c",
           Path("scripts/score_frozen_speaker_lines.py").read_text(), *sys.argv[1:]]
raise SystemExit(subprocess.call(["ssh", "codex-wsl", shlex.join(command)]))
' --model /path/to/titanet-small.nemo --audio /path/to/mixed.ogg \
  --enrollment /path/to/previous.zip --enrollment /path/to/next.zip \
  --speaker player_a --speaker player_b < intervals.jsonl > scores.tsv
```

Enrollment reads tracks directly from the ZIP. It scans up to 45 minutes per track and chooses up
to eight three-second clips, at most one per 90-second block. A clip is eligible when at least half
its 50 ms frames have RMS amplitude of at least 0.008 on the normalized waveform scale. The scorer
requires four or more clips per track. It averages unit-normalized clip embeddings by session, then
gives each session equal weight in the final normalized speaker profile.

The scorer uses only the released interval, splits it into equal-length windows of at most three
seconds, and averages each candidate's cosine scores across the windows. It accepts a proposal with
at least one second of audio, top cosine of at least 0.40, and a top-two cosine margin of at least
0.15. These are fixed pilot cutoffs. The TSV gives the line number, proposed handle, cosine margin,
and abstention flag (`1` for abstained). Subsecond lines have blank proposal and margin. Enrollment
counts and timing go to stderr. The scorer reads the release audio and enrollment tracks in place
and emits no transcripts or embeddings.

Use known-owner lines and known-correct controls to check both coverage and wrong flips before
scoring an entire session. Overlapping speech can make a high-margin proposal identify the louder
voice. Treat margins as similarities and leave the release intact during the measurement.
