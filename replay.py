"""Offline solver benchmark. Only the public GestureFlow JSON samples are read."""
import json
from pathlib import Path
from time import perf_counter
from zipfile import ZipFile

import numpy as np

from solver import ROOT, Solver, aperture, wrist_frame
from tracking import Session

KEYS = ['WRIST', 'THUMB_CMC', 'THUMB_MCP', 'THUMB_IP', 'THUMB_TIP'] + [
    f'{digit}_{joint}' for digit in ('INDEX_FINGER', 'MIDDLE_FINGER', 'RING_FINGER', 'PINKY')
    for joint in ('MCP', 'PIP', 'DIP', 'TIP')]


def recordings():
    with ZipFile(ROOT / 'GestureFlow.zip') as archive:
        for name in sorted(archive.namelist()):
            if '/data/raw/' not in name or not name.endswith('.json'):
                continue
            gesture, person = Path(name).stem.split('_')
            samples = []
            for item in json.loads(archive.read(name))['result']:
                hand, = item.values()
                samples.append([[hand[k][v] for v in 'xyz'] for k in KEYS])
            yield gesture, person, np.asarray(samples)


def benchmark(mode):
    solver = Solver(mode)
    ms, distances, flexion = [], {}, {}
    ready = {}
    rejected = 0
    for gesture, person, frames in recordings():
        session = Session(solver)
        for i, points in enumerate(frames):
            start = perf_counter()
            # GestureFlow captured a mirrored RGB image. Undo that reflection first.
            # Dataset has no raw pixels; use an orthographic proxy only for this replay.
            session.update(wrist_frame(points * [-1, 1, 1], 'Right'), 'Right', i/30., aperture(points[:,:2]))
            ms.append((perf_counter()-start)*1000)
            if session.q is None:
                rejected += 1
                continue
            if session.ready:
                ready.setdefault(gesture, set()).add(person)
            if not ((session.q >= solver.limits[:, 0]) & (session.q <= solver.limits[:, 1])).all():
                raise ValueError('Joint bounds violated')
            xyz = solver.skeleton(session.q)
            distances.setdefault(gesture, []).append(np.linalg.norm(xyz[0, -1] - xyz[3, -1]))
            flexion.setdefault(gesture, []).append(session.q[[2, 6, 10]])
    return dict(samples=len(ms), rejected=rejected, p50_ms=float(np.median(ms)),
                p95_ms=float(np.percentile(ms, 95)), ready_sequences={k:len(v) for k,v in ready.items()},
                mean_tip_gap_mm={k:float(np.mean(v)) for k,v in distances.items()},
                median_pip_deg={k:np.median(v, axis=0).round(1).tolist() for k,v in flexion.items()})


if __name__ == '__main__':
    report = {mode: benchmark(mode) for mode in ('vector', 'dexpilot')}
    print(json.dumps(report, indent=2))
    (ROOT / 'benchmark.json').write_text(json.dumps(report, indent=2) + '\n', encoding='utf-8')
