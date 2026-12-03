"""Crop the HyDE panel of fig1 (with its legend) so it reads at projector size.

Run from the project root: python3 presentation/crop_figures.py
Writes presentation/assets/fig1_hyde.png. Pixel boxes are for the 1950x510 fig1 from s9_results.py.
"""
from pathlib import Path

from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "presentation" / "assets"
OUT.mkdir(exist_ok=True)

fig = Image.open(ROOT / "results" / "figures" / "fig1_hit_vs_budget.png").convert("RGB")
assert fig.size == (1950, 510), fig.size  # boxes below assume this size
legend = fig.crop((615, 0, 1335, 30))
panel = fig.crop((0, 55, 545, 510))

pad = 12
canvas = Image.new("RGB", (max(legend.width, panel.width), legend.height + pad + panel.height), "white")
canvas.paste(legend, ((canvas.width - legend.width) // 2, 0))
canvas.paste(panel, ((canvas.width - panel.width) // 2, legend.height + pad))
canvas.save(OUT / "fig1_hyde.png")
print("wrote", OUT / "fig1_hyde.png", canvas.size)
