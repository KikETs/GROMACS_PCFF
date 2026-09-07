#!/usr/bin/env python3
"""Compare uninterrupted and restarted exact-r-RESPA runs sharing a checkpoint.

Requires NumPy and a TPR that writes full-precision positions and velocities at
both the requested split step and final step. This diagnoses restart-specific
changes separately from an independent full/first/resumed comparison.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import struct
import subprocess
import xml.etree.ElementTree as ET

import numpy as np


def read_trr(path):
    data = path.read_bytes()
    pos = 0
    frames = {}

    def unpack(fmt):
        nonlocal pos
        size = struct.calcsize(fmt)
        values = struct.unpack_from(fmt, data, pos)
        pos += size
        return values[0] if len(values) == 1 else values

    while pos < len(data):
        assert unpack('>i') == 1993, 'Invalid TRR magic'
        unpack('>i')
        length = unpack('>I')
        assert data[pos:pos + length] == b'GMX_trn_file'
        pos += (length + 3) // 4 * 4
        sizes = unpack('>10i')
        natoms, step, _ = unpack('>3i')
        width = sizes[2] // 9
        assert width in (4, 8)
        time = unpack('>d' if width == 8 else '>f')
        unpack('>d' if width == 8 else '>f')
        arrays = {}
        for name, size in zip(('ir', 'e', 'box', 'vir', 'pres', 'top', 'sym', 'x', 'v', 'f'), sizes):
            if name in ('x', 'v') and size:
                assert size == natoms * 3 * width
                arrays[name] = np.frombuffer(data, dtype='>f' + str(width),
                                            count=size // width, offset=pos).astype(float)
            pos += size
        assert all(np.isfinite(a).all() for a in arrays.values())
        frames[step] = {'time': time, **arrays}
    assert pos == len(data)
    return frames


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--gmx', required=True, type=Path)
    parser.add_argument('--tpr', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--backend', choices=('cpu', 'gpu'), default='cpu')
    parser.add_argument('--split-step', type=int, default=200)
    parser.add_argument('--tolerance', type=float, default=2e-4)
    args = parser.parse_args()
    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=False)
    shutil.copy2(args.tpr, out / 'full.tpr')
    env = dict(os.environ)
    env.update(GMX_DISABLE_MODULAR_SIMULATOR='1', OMP_NUM_THREADS='1')
    settings = {k: v for k, v in env.items() if k.startswith(('GMX_', 'OMP_'))}
    common = ['-ntmpi', '1', '-ntomp', '1', '-nb', args.backend,
              '-pme', args.backend, '-bonded', args.backend, '-update', 'cpu',
              '-pin', 'off', '-notunepme']
    if args.backend == 'cpu':
        common += ['-reprod']
    for label in ('full', 'resume0', 'resume1'):
        cmd = [str(args.gmx.resolve()), 'mdrun', '-s', 'full.tpr', '-deffnm', label, *common]
        if label == 'full':
            cmd += ['-cpt', '0', '-cpnum']
        else:
            checkpoint = out / f'full_step{args.split_step}.cpt'
            assert checkpoint.is_file(), 'Requested split checkpoint not produced'
            cmd += ['-cpi', str(checkpoint), '-noappend']
        (out / f'{label}.command.json').write_text(json.dumps(
            {'command': cmd, 'environment': settings}, indent=2))
        with (out / f'{label}.stdout.log').open('w') as log:
            subprocess.run(cmd, cwd=out, env=env, stdout=log, stderr=subprocess.STDOUT, check=True)
    frames = {n: read_trr(out / f'{n}.trr')
              for n in ('full', 'resume0.part0002', 'resume1.part0002')}
    rows = []
    for left, right in (('full', 'resume0.part0002'), ('full', 'resume1.part0002'),
                        ('resume0.part0002', 'resume1.part0002')):
        shared = sorted(frames[left].keys() & frames[right].keys())
        assert args.split_step in shared
        assert max(frames[left]) == max(frames[right])
        for step in shared:
            a, b = frames[left][step], frames[right][step]
            assert a['time'] == b['time']
            row = {'left': left, 'right': right, 'step': step, 'time_ps': a['time']}
            row.update({key + '_max': float(np.max(np.abs(a[key] - b[key]))) for key in ('x', 'v')})
            row['passed'] = row['x_max'] < args.tolerance and row['v_max'] < args.tolerance
            rows.append(row)
    (out / 'results.json').write_text(json.dumps(rows, indent=2))
    hashes = {str(p): hashlib.sha256(p.read_bytes()).hexdigest()
              for p in (args.gmx.resolve(), args.tpr.resolve(), out / f'full_step{args.split_step}.cpt')}
    (out / 'hashes.json').write_text(json.dumps(hashes, indent=2))
    root = ET.Element('testsuite', name='SharedPrefixRestart', tests=str(len(rows)),
                      failures=str(sum(not row['passed'] for row in rows)))
    for row in rows:
        case = ET.SubElement(root, 'testcase', name=f"{row['left']}_{row['right']}_step{row['step']}")
        if not row['passed']:
            ET.SubElement(case, 'failure', message='Original component tolerance exceeded').text = json.dumps(row)
    ET.ElementTree(root).write(out / 'results.xml', encoding='utf-8', xml_declaration=True)
    print(json.dumps({'comparisons': len(rows), 'failed': sum(not r['passed'] for r in rows),
                      'max_x': max(r['x_max'] for r in rows), 'max_v': max(r['v_max'] for r in rows)}))
    return int(any(not r['passed'] for r in rows))


if __name__ == '__main__':
    raise SystemExit(main())
