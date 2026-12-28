"""Follow the chords of a song: which one sounds, from when to when."""
import json
import os
import warnings

import librosa
import numpy as np

HOP = 512
NAMES = ["C", "C#", "D", "Eb", "E", "F", "F#", "G", "Ab", "A", "Bb", "B"]     # as chord sheets write them
TRIADS = {"": (0, 4, 7), "m": (0, 3, 7)}
SEVENTHS = {"7": (0, 4, 7, 10), "maj7": (0, 4, 7, 11), "m7": (0, 3, 7, 10)}
QUALITY = {"": "major", "m": "minor", "7": "dominant seventh", "maj7": "major seventh", "m7": "minor seventh"}
OVERTONES = ((0, 1.0), (7, 0.25), (4, 0.08))      # one key also sounds a little of its fifth and its third
QUIET_DB = 45       # this far below the loud parts there is only room noise or a tail


def _templates(sevenths):
    kinds, rows = {**TRIADS, **(SEVENTHS if sevenths else {})}, []
    for ending, steps in kinds.items():
        shape = np.zeros(12)
        for step in steps:
            for up, share in OVERTONES:
                shape[(step + up) % 12] += share
        shape /= np.linalg.norm(shape)
        rows += [(root, ending, np.roll(shape, root)) for root in range(12)]
    return rows


def _notes(y, rate):
    """How strongly each of the twelve notes sounds over time, without the drums, and how loud it is."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)      # a short recording is padded for the lowest notes
        spectrum = np.abs(librosa.cqt(y, sr=rate, hop_length=HOP, fmin=librosa.note_to_hz("C2"),
                                      n_bins=5 * 36, bins_per_octave=36))
    harmonic, _ = librosa.decompose.hpss(spectrum)
    chroma = librosa.feature.chroma_cqt(C=harmonic, sr=rate, hop_length=HOP, bins_per_octave=36, norm=None)
    return chroma, np.sqrt((harmonic ** 2).sum(axis=0))


def find(y, rate, sevenths=False, shortest=0.5):
    """The chords in order as (start, end, root, ending); root is None where no chord sounds."""
    chroma, loud = _notes(y, rate)
    kinds = _templates(sevenths)
    chroma = np.sqrt(chroma)        # loud notes count less, so that a soft seventh is heard next to them
    level = chroma / np.maximum(np.linalg.norm(chroma, axis=0), 1e-9)
    fit = np.array([shape for _, _, shape in kinds]) @ level
    quiet = loud < max(np.percentile(loud, 95) * 10 ** (-QUIET_DB / 20), 1e-6)
    fit[:, quiet] = 0
    # A row for "no chord", which wins in pauses and where nothing fits, such as a drum solo.
    fit = np.vstack([fit, np.where(quiet, 1.0, 0.62)])
    chance = np.exp(18 * fit)
    chance /= chance.sum(axis=0)
    # A chord goes on unless the notes clearly change. The shorter chords may be, the easier a change is.
    stay = float(np.exp(-HOP / rate / max(shortest, 0.05) / 4))
    path = librosa.sequence.viterbi_discriminative(chance, librosa.sequence.transition_loop(len(fit), stay))
    edges = [0, *(np.flatnonzero(np.diff(path)) + 1).tolist(), len(path)]
    parts = [[a, b, int(path[a])] for a, b in zip(edges, edges[1:])]
    least = shortest * rate / HOP
    while len(parts) > 1:           # what is still too short belongs to the neighbour that fits it better
        at = min(range(len(parts)), key=lambda i: parts[i][1] - parts[i][0])
        a, b, _ = parts[at]
        if b - a >= least:
            break
        near = [i for i in (at - 1, at + 1) if 0 <= i < len(parts)]
        best = max(near, key=lambda i: fit[parts[i][2], a:b].mean())
        parts[best] = [min(a, parts[best][0]), max(b, parts[best][1]), parts[best][2]]
        del parts[at]
        parts = [p for i, p in enumerate(parts) if not i or p[2] != parts[i - 1][2] or _join(parts, i)]
    end = len(y) / rate
    return [(min(a * HOP / rate, end), end if b == len(path) else b * HOP / rate,
             *(kinds[k][:2] if k < len(kinds) else (None, ""))) for a, b, k in parts]


def _join(parts, i):
    """Two pieces of one chord that now touch become one: the first takes the time of the second."""
    parts[i - 1][1] = parts[i][1]
    parts[i][0] = parts[i - 1][0]
    return False


def _clock(seconds):
    return f"{int(seconds) // 60}:{seconds % 60:04.1f}"


def write(y, rate, sevenths, shortest, out_dir):
    found, rows, time = find(y, rate, sevenths, shortest), [], {}
    for start, end, root, ending in found:
        name = "none" if root is None else NAMES[root] + ending
        row = {"start": round(start, 2), "end": round(end, 2), "chord": name}
        if root is not None:
            steps = {**TRIADS, **SEVENTHS}[ending]
            row.update(root=NAMES[root], quality=QUALITY[ending], notes=[NAMES[(root + step) % 12] for step in steps])
            time[name] = time.get(name, 0) + end - start
        rows.append(row)
    if not time:
        raise ValueError("no chords found. Speech, drums and single notes have none; choose a recording with chords")
    used = [{"chord": name, "seconds": round(sec, 2)} for name, sec in sorted(time.items(), key=lambda t: -t[1])]
    report = os.path.join(out_dir, "chords.json")
    with open(report, "w", encoding="utf-8") as f:
        json.dump({"chords": rows, "used": used, "duration_sec": round(len(y) / rate, 3)}, f, indent=2)
    sheet, cells = os.path.join(out_dir, "chords.txt"), [f"{_clock(r['start']):>7} {r['chord']:<6}" for r in rows]
    with open(sheet, "w", encoding="utf-8", newline="\n") as f:
        f.write("\n".join("  ".join(cells[i:i + 4]).rstrip() for i in range(0, len(cells), 4)) + "\n")
    return {"chords": {"path": report, "format": "json", "props": {"changes": len(rows), "different": len(used)}},
            "sheet": {"path": sheet, "format": "txt", "props": {"bytes": os.path.getsize(sheet)}}}
