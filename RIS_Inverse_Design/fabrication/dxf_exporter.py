"""
DXF Vector Geometry Exporter for Physical Metasurface PCB Fabrication.

Generates AutoCAD DXF drawing files for 8x4 binary copper pixel topologies.
"""

import os
from typing import Optional
import numpy as np


class DXFExporter:
    """
    Exports 8x4 binary RIS unit-cell topology to R12/ASCII DXF CAD geometry.
    """

    def __init__(
        self,
        pixel_size_x: float = 1.0,  # mm
        pixel_size_y: float = 1.0,  # mm
        diode_gap: float = 0.3,     # mm
    ):
        self.pixel_size_x = pixel_size_x
        self.pixel_size_y = pixel_size_y
        self.diode_gap = diode_gap

    def export_dxf(self, pattern: np.ndarray, filepath: str) -> str:
        """
        Writes ASCII DXF file containing 8x4 copper pixel rectangles.
        """
        grid = np.asarray(pattern, dtype=np.uint8).reshape(8, 4)
        os.makedirs(os.path.dirname(os.path.abspath(filepath)), exist_ok=True)

        dxf_lines = [
            "0", "SECTION",
            "2", "ENTITIES",
        ]

        for r in range(8):
            for c in range(4):
                if grid[r, c] == 1:
                    x0 = c * (self.pixel_size_x + self.diode_gap)
                    y0 = r * (self.pixel_size_y + self.diode_gap)
                    x1 = x0 + self.pixel_size_x
                    y1 = y0 + self.pixel_size_y

                    # Draw closed 4-vertex polyline rectangle for pixel
                    dxf_lines.extend([
                        "0", "POLYLINE", "8", "COPPER_TOP", "66", "1", "70", "1",
                        "0", "VERTEX", "8", "COPPER_TOP", "10", str(x0), "20", str(y0),
                        "0", "VERTEX", "8", "COPPER_TOP", "10", str(x1), "20", str(y0),
                        "0", "VERTEX", "8", "COPPER_TOP", "10", str(x1), "20", str(y1),
                        "0", "VERTEX", "8", "COPPER_TOP", "10", str(x0), "20", str(y1),
                        "0", "SEQEND",
                    ])

        dxf_lines.extend([
            "0", "ENDSEC",
            "0", "EOF",
        ])

        with open(filepath, "w") as f:
            f.write("\n".join(dxf_lines))

        return filepath
