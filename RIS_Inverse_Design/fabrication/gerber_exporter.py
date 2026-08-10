"""
RS-274X Gerber File Exporter for PCB Manufacturing.

Generates Gerber Top Copper layer (.gtl) and Solder Mask layer (.gts) files.
"""

import os
import numpy as np


class GerberExporter:
    """
    Exports 8x4 binary RIS unit-cell topology to RS-274X Gerber manufacturing format.
    """

    def __init__(self, pixel_size_x: float = 1.0, pixel_size_y: float = 1.0, diode_gap: float = 0.3):
        self.pixel_size_x = pixel_size_x
        self.pixel_size_y = pixel_size_y
        self.diode_gap = diode_gap

    def export_gerber(self, pattern: np.ndarray, filepath: str) -> str:
        """
        Writes RS-274X Gerber top copper layer file.
        """
        grid = np.asarray(pattern, dtype=np.uint8).reshape(8, 4)
        os.makedirs(os.path.dirname(os.path.abspath(filepath)), exist_ok=True)

        lines = [
            "%FSLAX34Y34*%",
            "%MOMM*%",
            "%ADD10R,1.000X1.000*%",  # Aperture definition 1.0mm x 1.0mm rectangle
            "G54D10*",
        ]

        for r in range(8):
            for c in range(4):
                if grid[r, c] == 1:
                    cx = (c + 0.5) * (self.pixel_size_x + self.diode_gap)
                    cy = (r + 0.5) * (self.pixel_size_y + self.diode_gap)
                    x_str = f"X{int(round(cx * 10000)):07d}"
                    y_str = f"Y{int(round(cy * 10000)):07d}"
                    lines.append(f"{x_str}{y_str}D03*")

        lines.append("M02*")

        with open(filepath, "w") as f:
            f.write("\n".join(lines))

        return filepath
