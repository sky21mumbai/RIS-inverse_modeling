"""
Bill of Materials (BOM) & PCB Substrate Stackup Generator.

Generates fabrication specifications and component lists for RIS metasurfaces.
"""

import os
import json
from typing import Dict, Any
import numpy as np


class BOMGenerator:
    """
    Generates JSON and CSV Bill of Materials for RIS unit-cell array assembly.
    """

    def __init__(self, substrate_er: float = 2.65, substrate_thickness: float = 1.5):
        self.substrate_er = substrate_er
        self.substrate_thickness = substrate_thickness

    def generate_bom(self, pattern: np.ndarray, array_rows: int = 16, array_cols: int = 16) -> Dict[str, Any]:
        """
        Calculates component counts and substrate specifications for full RIS array.
        """
        ones_per_cell = int(np.sum(pattern))
        total_unit_cells = array_rows * array_cols
        total_pin_diodes = ones_per_cell * total_unit_cells

        bom_data = {
            "project_name": "RIS_Reconfigurable_Metasurface_Array",
            "array_dimensions": f"{array_rows} x {array_cols} unit cells",
            "total_unit_cells": total_unit_cells,
            "substrate_specifications": {
                "material": "Rogers F4B / Arlon AD265",
                "relative_permittivity_er": self.substrate_er,
                "substrate_thickness_mm": self.substrate_thickness,
                "copper_cladding_thickness_um": 35,
            },
            "components": [
                {
                    "item": "PIN Diode",
                    "mpn": "MADP-000907-14020P",
                    "quantity": total_pin_diodes,
                    "package": "0402 SMD / Beam-lead",
                    "description": "RF Switching PIN Diode for 4.0-20.0 GHz operating band",
                },
                {
                    "item": "RF Choke Inductor",
                    "mpn": "0402HP-47NXGLW",
                    "quantity": total_pin_diodes,
                    "package": "0402 SMD",
                    "description": "DC Bias Network Decoupling Inductor 47 nH",
                },
            ]
        }

        return bom_data

    def export_bom_json(self, pattern: np.ndarray, filepath: str) -> str:
        """Saves BOM metadata to JSON file."""
        os.makedirs(os.path.dirname(os.path.abspath(filepath)), exist_ok=True)
        data = self.generate_bom(pattern)
        with open(filepath, "w") as f:
            json.dump(data, f, indent=2)
        return filepath
