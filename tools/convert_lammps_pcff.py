#!/usr/bin/env python3
"""Convert a LAMMPS Class2 (PCFF) data file into GROMACS input files.

The data file must contain the Class2 coefficient sections inline, as written by
LUNAR or by LAMMPS ``write_data``. A data file does not record the pair mixing
rule or ``special_bonds``; the conversion assumes sixth-power mixing and
``special_bonds lj/coul 0.0 0.0 1.0``.

This script is a command-line wrapper around
``tools/lunar_gromacs_pcff_converter/lunar_data_converter.convert_lunar_data_text``
and does not change the conversion itself.

Example::

    python tools/convert_lammps_pcff.py system.data -o converted

writes ``converted/topol.top``, ``converted/conf.gro`` and
``converted/typed_system.json``.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

CONVERTER_DIR = Path(__file__).resolve().parent / "lunar_gromacs_pcff_converter"
if str(CONVERTER_DIR) not in sys.path:
    sys.path.insert(0, str(CONVERTER_DIR))

from lunar_data_converter import convert_lunar_data_text  # noqa: E402

# The converter adds tools/pcff_fixture_bridge to sys.path on import.
from common import BridgeError  # noqa: E402

OUTPUT_NAMES = ("topol.top", "conf.gro", "typed_system.json")
ANGSTROM_TO_NM = 0.1


def render_simulation_gro(parsed_data: dict, title: str) -> str:
    """Write coordinates in the original periodic box of the data file.

    The GRO text returned by ``convert_lunar_data_text`` is meant for a grompp smoke
    test and uses an enlarged, shifted box. This function keeps the atom order and
    names of that file but uses the box of the data file, translated so that its
    lower corner is at the origin. Image flags are not applied; GROMACS makes
    molecules whole at the start of mdrun.
    """
    lo = {axis: parsed_data["box"][axis]["lo"] for axis in "xyz"}
    lengths = {axis: (parsed_data["box"][axis]["hi"] - lo[axis]) * ANGSTROM_TO_NM for axis in "xyz"}

    local_names = {}
    atoms_by_molecule: dict[int, list[dict]] = {}
    for atom in parsed_data["atoms"]:
        atoms_by_molecule.setdefault(atom["molecule_id"], []).append(atom)
    for atoms in atoms_by_molecule.values():
        for index, atom in enumerate(sorted(atoms, key=lambda item: item["id"]), start=1):
            local_names[atom["id"]] = f"A{index}"

    lines = [title, f"{len(parsed_data['atoms']):>5d}"]
    for atom in parsed_data["atoms"]:
        coords = [(atom[f"{axis}_angstrom"] - lo[axis]) * ANGSTROM_TO_NM for axis in "xyz"]
        lines.append(
            f"{atom['molecule_id'] % 100000:>5d}{'POL':<5s}{local_names[atom['id']]:>5s}{atom['id'] % 100000:>5d}"
            + "".join(f"{value:15.7f}" for value in coords)
        )
    lines.append("".join(f"{lengths[axis]:15.7f}" for axis in "xyz"))
    return "\n".join(lines) + "\n"


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Convert a LAMMPS Class2 (PCFF) data file with inline coefficients "
        "into GROMACS topol.top, conf.gro and a traceable typed_system.json."
    )
    parser.add_argument("data_file", type=Path, help="LAMMPS data file (atom_style full, Class2 coefficients inline).")
    parser.add_argument("-o", "--out-dir", type=Path, default=Path("converted"), help="Output directory (default: converted).")
    parser.add_argument("--name", default=None, help="System name written to the topology (default: data file name without extension).")
    parser.add_argument("--force", action="store_true", help="Overwrite existing output files.")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    data_file = args.data_file
    if not data_file.is_file():
        print(f"convert_lammps_pcff: data file not found: {data_file}", file=sys.stderr)
        return 1

    out_dir = args.out_dir
    existing = [name for name in OUTPUT_NAMES if (out_dir / name).exists()]
    if existing and not args.force:
        print(
            f"convert_lammps_pcff: {out_dir} already contains {', '.join(existing)}; use --force to overwrite",
            file=sys.stderr,
        )
        return 1

    try:
        parsed_data, typed_ir, topol_text, _ = convert_lunar_data_text(data_file, system_id=args.name or data_file.stem)
    except BridgeError as error:
        print(f"convert_lammps_pcff: {error}", file=sys.stderr)
        return 1
    gro_text = render_simulation_gro(parsed_data, f"Converted from {data_file.name} by convert_lammps_pcff.py")

    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "topol.top").write_text(topol_text, encoding="utf-8")
    (out_dir / "conf.gro").write_text(gro_text, encoding="utf-8")
    (out_dir / "typed_system.json").write_text(json.dumps(typed_ir, indent=1) + "\n", encoding="utf-8")

    gro_lines = gro_text.splitlines()
    n_atoms = int(gro_lines[1])
    box = " x ".join(f"{float(value):.4f}" for value in gro_lines[-1].split())
    n_moltypes = sum(1 for line in topol_text.splitlines() if line.strip().startswith("[ moleculetype ]"))
    print(f"Converted {data_file}: {n_atoms} atoms, {n_moltypes} molecule types, box {box} nm")
    print(f"Wrote {out_dir / 'topol.top'}, {out_dir / 'conf.gro'}, {out_dir / 'typed_system.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
