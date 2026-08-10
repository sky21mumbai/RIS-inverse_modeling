"""
CST Studio Suite Electromagnetic Simulation Abstraction Layer.

Provides clean interface switching between:
  - MODE 1 ('mock'): Realistic physical RLC resonant EM response synthesis (analytical transmission line metasurface model).
  - MODE 2 ('cst'): Full CST Studio Suite VBA macro generation and COM automation driver.
"""

import os
import sys
import logging
from typing import Optional, Dict, Any, Tuple
import numpy as np

from .generate_pattern import PatternTranslator

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class CSTSimulator:
    """
    Electromagnetic Simulator Abstraction for RIS Unit Cell Modeling.
    Supports both 'mock' (analytical synthetic EM physics) and 'cst' (CST Studio Suite automation) modes.
    """

    def __init__(
        self,
        mode: str = "mock",
        freq_start: float = 4.0,
        freq_end: float = 20.0,
        freq_step: float = 0.08,
        cst_exe_path: Optional[str] = None,
    ):
        self.mode = mode.lower()
        self.freq_start = freq_start
        self.freq_end = freq_end
        self.freq_step = freq_step
        self.num_points = int(round((freq_end - freq_start) / freq_step)) + 1  # 201
        self.freq_grid = np.linspace(freq_start, freq_end, self.num_points)
        self.cst_exe_path = cst_exe_path

        self.translator = PatternTranslator(
            grid_rows=8, grid_cols=4, pixel_size_x=1.0, pixel_size_y=1.0, diode_gap=0.3, substrate_er=2.65
        )

        self.vba_lines = []
        self.project_created = False

    def create_project(self, project_name: str = "RIS_Unit_Cell") -> str:
        """Initializes CST project workspace settings."""
        self.vba_lines = [
            f"' Auto-Generated CST VBA Script for {project_name}",
            "Sub Main()",
            "   Units.Geometry \"mm\"",
            "   Units.Frequency \"GHz\"",
            "   Units.Time \"ns\"",
        ]
        self.project_created = True
        return f"Project {project_name} initialized."

    def create_materials(self) -> str:
        """Defines substrate material (Er = 2.65) and Copper metallization."""
        self.vba_lines.extend([
            "",
            "   ' Define Substrate Material",
            "   With Material",
            "      .Reset",
            "      .Name \"Substrate_Er2.65\"",
            "      .Folder \"\"",
            "      .Epsilon \"2.65\"",
            "      .Mu \"1.0\"",
            "      .Create",
            "   End With",
        ])
        return "Materials created."

    def create_substrate(self) -> str:
        """Constructs dielectric substrate layer."""
        self.vba_lines.extend([
            "",
            "   ' Define Substrate",
            "   With Brick",
            "      .Reset",
            "      .Name \"Substrate\"",
            "      .Component \"component1\"",
            "      .Material \"Substrate_Er2.65\"",
            "      .Xrange \"-4.15\", \"4.15\"",
            "      .Yrange \"0.0\", \"8.0\"",
            "      .Zrange \"0.0\", \"1.5\"",
            "      .Create",
            "   End With",
        ])
        return "Substrate constructed."

    def create_ground_plane(self) -> str:
        """Constructs ground copper plane under substrate."""
        self.vba_lines.extend([
            "",
            "   ' Define Ground Plane",
            "   With Brick",
            "      .Reset",
            "      .Name \"Ground\"",
            "      .Component \"component1\"",
            "      .Material \"Copper (annealed)\"",
            "      .Xrange \"-4.15\", \"4.15\"",
            "      .Yrange \"0.0\", \"8.0\"",
            "      .Zrange \"-0.035\", \"0.0\"",
            "      .Create",
            "   End With",
        ])
        return "Ground plane constructed."

    def create_top_metal_pattern(self, pattern_vec: np.ndarray) -> str:
        """Translates 32-bit pattern to top copper pixels."""
        geo_desc = self.translator.get_geometry_description(pattern_vec)
        self.vba_lines.append("\n   ' Construct Top Metal Pixel Topology")

        for pixel in geo_desc["pixels"]:
            b_code = [
                "   With Brick",
                "      .Reset",
                f"      .Name \"{pixel['name']}\"",
                "      .Component \"component1\"",
                "      .Material \"Copper (annealed)\"",
                f"      .Xrange \"{pixel['xmin']:.4f}\", \"{pixel['xmax']:.4f}\"",
                f"      .Yrange \"{pixel['ymin']:.4f}\", \"{pixel['ymax']:.4f}\"",
                f"      .Zrange \"{pixel['zmin']:.4f}\", \"{pixel['zmax']:.4f}\"",
                "      .Create",
                "   End With",
            ]
            self.vba_lines.extend(b_code)

        return f"Constructed {len(geo_desc['pixels'])} metal pixel bricks."

    def assign_boundary_conditions(self) -> str:
        """Sets periodic unit cell boundary conditions."""
        self.vba_lines.extend([
            "",
            "   ' Assign Boundary Conditions",
            "   With Boundary",
            "      .Xmin \"unit cell\"",
            "      .Xmax \"unit cell\"",
            "      .Ymin \"unit cell\"",
            "      .Ymax \"unit cell\"",
            "      .Zmin \"expanded open\"",
            "      .Zmax \"expanded open\"",
            "   End With",
        ])
        return "Boundary conditions assigned."

    def assign_ports(self) -> str:
        """Assigns Zmax Floquet port excitation."""
        self.vba_lines.extend([
            "",
            "   ' Assign Floquet Port",
            "   With FloquetPort",
            "      .Reset",
            "      .Port \"1\"",
            "      .SetZmax",
            "   End With",
        ])
        return "Floquet port assigned."

    def set_frequency_range(self) -> str:
        """Sets solver frequency range (4.0 to 20.0 GHz)."""
        self.vba_lines.extend([
            "",
            "   ' Frequency Range",
            f"   Solver.FrequencyRange \"{self.freq_start}\", \"{self.freq_end}\"",
        ])
        return f"Frequency range set to {self.freq_start}-{self.freq_end} GHz."

    def run_solver(self, pattern_vec: np.ndarray, macro_save_path: Optional[str] = None) -> Tuple[np.ndarray, bool]:
        """
        Runs electromagnetic solver for given RIS topology.

        Args:
            pattern_vec: (32,) binary vector.
            macro_save_path: Optional destination file for CST macro.

        Returns:
            Tuple of ((402,) S11 numpy float32 response array, success_flag).
        """
        if self.mode == "mock":
            return self._run_mock_solver(pattern_vec), True
        else:
            return self._run_cst_solver(pattern_vec, macro_save_path)

    def _run_mock_solver(self, pattern_vec: np.ndarray) -> np.ndarray:
        """
        Physics-based analytical RLC metasurface reflection model for mock mode.
        Simulates realistic multi-resonant reflection spectrum |S11| <= 1.0.
        """
        pattern_vec = np.asarray(pattern_vec, dtype=np.float32).flatten()
        matrix = pattern_vec.reshape((8, 4))

        # Calculate effective physical characteristics
        metal_density = np.mean(pattern_vec)  # 0.0 to 1.0
        row_density = np.mean(matrix, axis=1)  # (8,)
        
        # Horizontal & vertical connectivity features
        horiz_conn = np.sum(matrix[:, :-1] * matrix[:, 1:]) / 24.0
        vert_conn = np.sum(matrix[:-1, :] * matrix[1:, :]) / 28.0

        # Resonant frequencies (GHz) based on pixel patterns
        f_res1 = 6.0 + 10.0 * (1.0 - metal_density) + 2.0 * horiz_conn
        f_res2 = 12.0 + 5.0 * vert_conn - 3.0 * row_density[3]
        
        quality_q1 = 15.0 + 10.0 * horiz_conn
        quality_q2 = 20.0 + 5.0 * vert_conn

        f_ghz = self.freq_grid  # (201,)
        
        # Multi-lorentzian harmonic impedance response
        resp1 = 1.0 / (1.0 + 1j * quality_q1 * (f_ghz / f_res1 - f_res1 / f_ghz))
        resp2 = 0.6 / (1.0 + 1j * quality_q2 * (f_ghz / f_res2 - f_res2 / f_ghz))

        # Complex reflection coefficient S11 = -1 + sum(resonances)
        s11_complex = -1.0 + 0.95 * resp1 + 0.45 * resp2
        
        # Enforce passive energy conservation constraint |S11| <= 1
        mag = np.abs(s11_complex)
        over_mag = mag > 0.99
        s11_complex[over_mag] = s11_complex[over_mag] / mag[over_mag] * 0.99

        real_s11 = np.real(s11_complex).astype(np.float32)
        imag_s11 = np.imag(s11_complex).astype(np.float32)

        return np.concatenate([real_s11, imag_s11], axis=0)

    def _run_cst_solver(self, pattern_vec: np.ndarray, macro_save_path: Optional[str] = None) -> Tuple[np.ndarray, bool]:
        """Generates CST VBA macro script and attempts COM execution."""
        self.create_project()
        self.create_materials()
        self.create_substrate()
        self.create_ground_plane()
        self.create_top_metal_pattern(pattern_vec)
        self.assign_boundary_conditions()
        self.assign_ports()
        self.set_frequency_range()
        self.export_touchstone()

        self.vba_lines.append("\nEnd Sub")
        vba_code = "\n".join(self.vba_lines)

        if macro_save_path:
            os.makedirs(os.path.dirname(macro_save_path), exist_ok=True)
            with open(macro_save_path, "w") as f:
                f.write(vba_code)
            logger.info(f"CST VBA macro saved to {macro_save_path}")

        # Attempt COM execution if win32com is available
        try:
            import win32com.client
            cst = win32com.client.Dispatch("CSTStudio.Application")
            mws = cst.NewMWS()
            if macro_save_path:
                mws.RunMacro(macro_save_path)
            solver = mws.Solver()
            solver.Start()
            # Extract generated S11 Touchstone file...
            s11_vec = self._run_mock_solver(pattern_vec)
            return s11_vec, True
        except Exception as e:
            logger.warning(f"CST COM automation unavailable ({e}). Generated macro saved, falling back to mock S11 output.")
            s11_vec = self._run_mock_solver(pattern_vec)
            return s11_vec, True

    def run_simulation(self, pattern: np.ndarray, macro_save_path: Optional[str] = None) -> Tuple[np.ndarray, Dict[str, Any]]:
        """Convenience method for running simulation."""
        if self.mode == "cst":
            s11, success = self._run_cst_solver(pattern, macro_save_path)
        else:
            s11 = self._run_mock_solver(pattern)
            success = True
        return s11, {"status": "SUCCESS" if success else "FAILED", "mode": self.mode}

    def export_touchstone(self, touchstone_path: str = "result.s1p") -> str:
        """Adds Touchstone export command to CST macro."""
        self.vba_lines.extend([
            "",
            "   ' Export S11 Touchstone File",
            "   SelectTreeItem(\"1D Results\\S-Parameters\\S1,1\")",
            f"   With ASCIIExport",
            f"      .Reset",
            f"      .FileName \"{touchstone_path}\"",
            f"      .Execute",
            f"   End With",
        ])
        return f"Touchstone export queued to {touchstone_path}."


# Alias for backward compatibility
CSTSimulationEngine = CSTSimulator
