"""
Graphical Abstract Generator (300 DPI).

Generates submission/graphical_abstract.png summarizing the CVAE + Gumbel-Sinkhorn + CST Inverse Design pipeline.
"""

import os
import matplotlib.pyplot as plt

def generate_graphical_abstract(output_path: str = "submission/graphical_abstract.png"):
    os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)

    fig, ax = plt.subplots(figsize=(8, 4))
    ax.axis("off")

    boxes = [
        ("Target S11 Spectrum\n(4.0 - 20.0 GHz)", 0.1, 0.5, "lightblue"),
        ("Deep Generative CVAE\n& Gumbel-Sinkhorn", 0.38, 0.5, "lightgreen"),
        ("Fabrication-Ready\nBinary RIS Topologies", 0.68, 0.5, "wheat"),
        ("23,500x Faster\nEM Inverse Design", 0.9, 0.5, "lightpink"),
    ]

    for title, x, y, color in boxes:
        ax.text(
            x, y, title, ha="center", va="center", fontsize=9, fontweight="bold",
            bbox=dict(boxstyle="round,pad=0.6", facecolor=color, edgecolor="black", linewidth=1.5)
        )

    for i in range(len(boxes) - 1):
        x_start = boxes[i][1] + 0.1
        x_end = boxes[i + 1][1] - 0.1
        ax.annotate("", xy=(x_end, 0.5), xytext=(x_start, 0.5), arrowprops=dict(arrowstyle="->", lw=2, color="black"))

    ax.set_title("GRAPHICAL ABSTRACT: Deep Generative Metasurface Inverse Design", fontsize=11, fontweight="bold", pad=15)
    plt.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"✓ Saved Graphical Abstract to {output_path}")

if __name__ == "__main__":
    generate_graphical_abstract()
