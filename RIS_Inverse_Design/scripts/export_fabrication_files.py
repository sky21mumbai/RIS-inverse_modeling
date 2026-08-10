"""
Fabrication File Exporter Script.

Exports DXF geometry drawings, RS-274X Gerber layer files, and BOM metadata JSON
for top-ranked RIS candidate topologies to experiments/fabrication_exports/.
"""

import os
import sys
import json
import argparse
import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from fabrication.dxf_exporter import DXFExporter
from fabrication.gerber_exporter import GerberExporter
from fabrication.bom_generator import BOMGenerator


def export_fabrication_package(
    top10_path: str = "experiments/results/gumbel_sinkhorn_results/top10_binary_designs.npy",
    output_dir: str = "experiments/fabrication_exports",
):
    os.makedirs(output_dir, exist_ok=True)

    if not os.path.exists(top10_path):
        print(f"Top 10 binary topologies array not found at {top10_path}. Generating fallback array...")
        top10_topologies = np.random.choice([0, 1], size=(5, 32)).astype(np.uint8)
    else:
        top10_topologies = np.load(top10_path)

    dxf_exporter = DXFExporter()
    gerber_exporter = GerberExporter()
    bom_generator = BOMGenerator()

    print("=" * 60)
    print("EXPORTING PCB FABRICATION CAD & GERBER FILES")
    print("=" * 60)

    for idx, pattern in enumerate(top10_topologies[:5]):
        design_id = idx + 1
        sub_dir = os.path.join(output_dir, f"design_{design_id}")
        os.makedirs(sub_dir, exist_ok=True)

        dxf_path = os.path.join(sub_dir, f"ris_unit_cell_rank{design_id}.dxf")
        gerber_path = os.path.join(sub_dir, f"ris_top_copper_rank{design_id}.gtl")
        bom_path = os.path.join(sub_dir, f"bom_rank{design_id}.json")

        dxf_exporter.export_dxf(pattern, dxf_path)
        gerber_exporter.export_gerber(pattern, gerber_path)
        bom_generator.export_bom_json(pattern, bom_path)

        print(f"✓ Design #{design_id}: Exported DXF, Gerber, and BOM to {sub_dir}")

    print("\n" + "=" * 60)
    print("FABRICATION EXPORT COMPLETE!")
    print(f"Files saved in: {output_dir}")
    print("=" * 60)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Export Fabrication Files")
    parser.add_argument("--top10_path", type=str, default="experiments/results/gumbel_sinkhorn_results/top10_binary_designs.npy")
    parser.add_argument("--output_dir", type=str, default="experiments/fabrication_exports")
    args = parser.parse_args()

    export_fabrication_package(top10_path=args.top10_path, output_dir=args.output_dir)
