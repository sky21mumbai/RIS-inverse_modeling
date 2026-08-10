"""
CST Studio Suite Unit Cell Geometry Builder.
Generates CST VBA macro scripts for constructing ground plane, substrate layer, copper pixels, and diode loads.
"""

from typing import Dict, Any, List, Optional
import numpy as np
from .generate_pattern import PatternTranslator


class UnitCellGeometryBuilder:
    """
    Constructs CST Studio Suite Macro script (.mcr / VBA) for unit cell modeling.
    """

    def __init__(self, translator: Optional[PatternTranslator] = None):
        self.translator = translator or PatternTranslator()

    def generate_vba_macro(self, pattern_vec: np.ndarray, macro_path: str) -> str:
        """
        Generates VBA code to create the unit cell model in CST Studio Suite.

        Args:
            pattern_vec: (32,) binary topology array.
            macro_path: Destination filepath to write the VBA macro script.

        Returns:
            VBA macro code string.
        """
        bricks = self.translator.get_metal_brick_coordinates(pattern_vec)

        vba_lines = [
            "' Auto-generated CST Macro for RIS Unit Cell Setup",
            "Sub Main()",
            "   ' Set unit system",
            "   Units.Geometry \"mm\"",
            "   Units.Frequency \"GHz\"",
            "   Units.Time \"ns\"",
            "",
            "   ' Define Ground Plane",
            "   With Brick",
            "      .Reset",
            "      .Name \"Ground\"",
            "      .Component \"component1\"",
            "      .Material \"Copper (annealed)\"",
            "      .Xrange \"-5.0\", \"5.0\"",
            "      .Yrange \"0.0\", \"8.0\"",
            "      .Zrange \"-0.035\", \"0.0\"",
            "      .Create",
            "   End With",
            "",
            "   ' Define Substrate (F4B relative permittivity 2.65)",
            "   With Brick",
            "      .Reset",
            "      .Name \"Substrate\"",
            "      .Component \"component1\"",
            "      .Material \"Substrate_Er2.65\"",
            "      .Xrange \"-5.0\", \"5.0\"",
            "      .Yrange \"0.0\", \"8.0\"",
            "      .Zrange \"0.0\", \"1.5\"",
            "      .Create",
            "   End With",
            "",
            "   ' Construct Top Metal Pixel Topology",
        ]

        for brick in bricks:
            b_code = [
                "   With Brick",
                "      .Reset",
                f"      .Name \"{brick['id']}\"",
                "      .Component \"component1\"",
                "      .Material \"Copper (annealed)\"",
                f"      .Xrange \"{brick['xmin']:.4f}\", \"{brick['xmax']:.4f}\"",
                f"      .Yrange \"{brick['ymin']:.4f}\", \"{brick['ymax']:.4f}\"",
                f"      .Zrange \"{brick['zmin']:.4f}\", \"{brick['zmax']:.4f}\"",
                "      .Create",
                "   End With",
            ]
            vba_lines.extend(b_code)

        vba_lines.append("End Sub")
        macro_code = "\n".join(vba_lines)

        if macro_path:
            with open(macro_path, "w") as f:
                f.write(macro_code)

        return macro_code
