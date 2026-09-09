"""
Phonon stability analysis using ASE + Quantum ESPRESSO ph.x.

A crystal structure is dynamically stable only if all phonon frequencies
are positive. Imaginary frequencies indicate a structural instability —
these candidates are rejected before synthesis.
"""

import subprocess
import numpy as np
from pathlib import Path
from pymatgen.core import Structure
from pymatgen.io.ase import AseAtomsAdaptor


class PhononAnalyzer:
    """
    Checks dynamic stability by computing phonon frequencies at Γ (q=0).

    The ph.x module of Quantum ESPRESSO computes the dynamical matrix.
    We parse the output for imaginary frequencies and flag unstable structures.
    """

    def __init__(
        self,
        ph_bin: str = "ph.x",
        work_dir: str = "dft_jobs/runs",
        n_cores: int = 8,
    ):
        self.ph_bin   = ph_bin
        self.work_dir = Path(work_dir)
        self.n_cores  = n_cores

    def generate_ph_input(self, material_id: str) -> Path:
        """Generate ph.x input file for Γ-point phonon calculation."""
        run_dir = self.work_dir / material_id
        run_dir.mkdir(exist_ok=True)

        # Two deliberate omissions:
        #   amass  - left unset so ph.x uses the true isotopic masses from the
        #            pseudopotentials. Hardcoding amass(1)=1.0 scaled every
        #            frequency by sqrt(m_true/1 amu) (~3.5x for C, ~5.3x for Si),
        #            making the stability verdict meaningless.
        #   epsil  - dielectric response requires an insulating, unsmeared
        #            ground state; the SCF here uses Marzari-Vanderbilt smearing,
        #            so ph.x aborts if epsil is on.
        ph_input = f"""phonon calculation at Gamma
 &inputph
  tr2_ph = 1.0d-14,
  prefix = '{material_id}',
  outdir = '{run_dir}/out',
  trans = .true.,
  asr = 'simple',
  fildyn = '{run_dir}/dyn',
 /
0.0 0.0 0.0
"""
        path = run_dir / "ph.in"
        path.write_text(ph_input)
        print(f"[Phonon] ph.x input → {path}")
        return path

    def run_phonon(self, material_id: str) -> dict:
        run_dir = self.work_dir / material_id
        ph_in   = run_dir / "ph.in"
        ph_out  = run_dir / "ph.out"

        cmd = (f"mpirun -np {self.n_cores} {self.ph_bin} "
               f"< {ph_in} > {ph_out}")
        result = subprocess.run(cmd, shell=True, capture_output=True, text=True)
        if result.returncode != 0:
            raise RuntimeError(f"ph.x failed:\n{result.stderr}")

        return self.parse_phonon_output(str(ph_out))

    def parse_phonon_output(self, output_path: str) -> dict:
        """
        Parse ph.x output for phonon frequencies at Γ.

        Returns:
            dict with 'frequencies_cm1', 'has_imaginary', 'min_frequency'
        """
        frequencies = []
        with open(output_path) as f:
            for line in f:
                if "freq (" in line and "=" in line:
                    parts = line.split("=")
                    if len(parts) >= 2:
                        freq_str = parts[-1].strip().split()[0]
                        try:
                            frequencies.append(float(freq_str))
                        except ValueError:
                            pass

        if not frequencies:
            return {"frequencies_cm1": [], "has_imaginary": None, "min_frequency": None}

        freqs = np.array(frequencies)
        has_imaginary = bool((freqs < -10.0).any())   # threshold: -10 cm⁻¹
        min_freq = freqs.min()

        print(f"[Phonon] {output_path}: min freq = {min_freq:.1f} cm⁻¹ | "
              f"{'UNSTABLE' if has_imaginary else 'STABLE'}")

        return {
            "frequencies_cm1": freqs.tolist(),
            "has_imaginary": has_imaginary,
            "min_frequency": float(min_freq),
            "is_stable": not has_imaginary,
        }

    def check_stability(self, material_id: str) -> bool:
        """Returns True if the structure is dynamically stable."""
        try:
            result = self.run_phonon(material_id)
            return result.get("is_stable", False)
        except Exception as e:
            print(f"[Phonon] Warning: phonon check failed for {material_id}: {e}")
            return False
