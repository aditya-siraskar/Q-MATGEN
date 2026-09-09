"""
Automated Quantum ESPRESSO (QE) job launcher.
Generates SCF and bands input files, submits calculations, and parses results.
"""

import subprocess
from pathlib import Path
from typing import Dict, Optional

from pymatgen.core import Structure
from pymatgen.io.pwscf import PWInput, PWOutput


class QuantumESPRESSORunner:

    PSEUDO_MAP = {
        "C":  "C.pbe-n-kjpaw_psl.1.0.0.UPF",
        "Si": "Si.pbe-n-kjpaw_psl.1.0.0.UPF",
        "N":  "N.pbe-n-kjpaw_psl.1.0.0.UPF",
        "B":  "B.pbe-n-kjpaw_psl.1.0.0.UPF",
        "H":  "H.pbe-kjpaw_psl.1.0.0.UPF",
        "Al": "Al.pbe-n-kjpaw_psl.1.0.0.UPF",
        "Ga": "Ga.pbe-dn-kjpaw_psl.1.0.0.UPF",
        "P":  "P.pbe-n-kjpaw_psl.1.0.0.UPF",
    }

    def __init__(
        self,
        qe_bin: str = "pw.x",
        pseudo_dir: str = "/opt/qe/pseudopotentials/pbe",
        work_dir: str = "dft_jobs/runs",
        n_cores: int = 8,
    ):
        self.qe_bin    = qe_bin
        self.pseudo_dir = Path(pseudo_dir)
        self.work_dir  = Path(work_dir)
        self.n_cores   = n_cores
        self.work_dir.mkdir(parents=True, exist_ok=True)

    def _get_pseudos(self, structure: Structure) -> Dict[str, str]:
        pseudos = {}
        for site in structure:
            sym = str(site.specie)
            if sym not in self.PSEUDO_MAP:
                raise ValueError(f"No pseudopotential for element {sym}. "
                                 f"Add to PSEUDO_MAP in qe_runner.py")
            pseudos[sym] = self.PSEUDO_MAP[sym]
        return pseudos

    def generate_scf_input(
        self,
        structure: Structure,
        material_id: str,
        ecutwfc: float = 60.0,
        kpoints: Optional[list] = None,
    ) -> Path:
        kpoints = kpoints or [8, 8, 8]
        run_dir = self.work_dir / material_id
        run_dir.mkdir(exist_ok=True)

        pw_input = PWInput(
            structure=structure,
            pseudo=self._get_pseudos(structure),
            control={
                "calculation": "scf",
                "outdir": str(run_dir / "out"),
                "pseudo_dir": str(self.pseudo_dir),
                "prefix": material_id,
                "verbosity": "high",
            },
            system={
                "ecutwfc": ecutwfc,
                "ecutrho": ecutwfc * 8,
                "occupations": "smearing",
                "smearing": "mv",
                "degauss": 0.01,
            },
            electrons={
                "conv_thr": 1.0e-8,
                "mixing_beta": 0.3,
            },
            kpoints_grid=kpoints,
        )

        input_path = run_dir / "scf.in"
        pw_input.write_file(str(input_path))
        print(f"[QE] SCF input → {input_path}")
        return input_path

    def generate_nscf_input(
        self,
        structure: Structure,
        material_id: str,
        ecutwfc: float = 60.0,
        kpoints: Optional[list] = None,
        nbnd: Optional[int] = None,
    ) -> Path:
        """
        Non-self-consistent run on a denser k-mesh, reusing the SCF charge density.

        This is the step that actually produces eigenvalues; without it there is
        no band structure to extract a gap from.
        """
        kpoints = kpoints or [12, 12, 12]
        run_dir = self.work_dir / material_id
        run_dir.mkdir(exist_ok=True)

        system = {
            "ecutwfc": ecutwfc,
            "ecutrho": ecutwfc * 8,
            "occupations": "smearing",
            "smearing": "mv",
            "degauss": 0.01,
        }
        if nbnd:
            system["nbnd"] = int(nbnd)

        pw_input = PWInput(
            structure=structure,
            pseudo=self._get_pseudos(structure),
            control={
                "calculation": "nscf",
                "outdir": str(run_dir / "out"),
                "pseudo_dir": str(self.pseudo_dir),
                "prefix": material_id,
                "verbosity": "high",
            },
            system=system,
            electrons={"conv_thr": 1.0e-8, "diago_full_acc": True},
            kpoints_grid=kpoints,
        )

        input_path = run_dir / "nscf.in"
        pw_input.write_file(str(input_path))
        print(f"[QE] NSCF input → {input_path}")
        return input_path

    def _run_pw(self, material_id: str, stem_in: str, stem_out: str) -> Path:
        run_dir = self.work_dir / material_id
        input_path = run_dir / stem_in
        output_path = run_dir / stem_out

        cmd = (f"mpirun -np {self.n_cores} {self.qe_bin} "
               f"< {input_path} > {output_path}")
        print(f"[QE] Running: {cmd}")

        result = subprocess.run(cmd, shell=True, capture_output=True, text=True)
        if result.returncode != 0:
            tail = ""
            if output_path.exists():
                tail = "\n".join(output_path.read_text().splitlines()[-25:])
            raise RuntimeError(
                f"QE {stem_in} failed (exit {result.returncode}):\n"
                f"{result.stderr[-2000:]}\n--- {stem_out} tail ---\n{tail}"
            )
        return output_path

    def run_scf(self, material_id: str) -> dict:
        output_path = self._run_pw(material_id, "scf.in", "scf.out")

        total_energy = None
        with open(output_path) as f:
            for line in f:
                if "!    total energy" in line:
                    total_energy = float(line.split("=")[1].strip().split()[0])

        print(f"[QE] {material_id}: E_total = {total_energy} Ry")
        return {"material_id": material_id, "total_energy_ry": total_energy}

    def run_nscf(self, material_id: str) -> Path:
        """Run the NSCF step. Writes `bands.out`, which the analyser parses."""
        return self._run_pw(material_id, "nscf.in", "bands.out")
