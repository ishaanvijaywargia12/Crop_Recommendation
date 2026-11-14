"""Draw the low/optimal/high membership functions (docs/membership_functions.png)."""
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from crop_reco import RAW_FEATURES  # noqa: E402
from crop_reco.fuzzy import FUZZY_FEATURES, SPECS, membership_functions  # noqa: E402

fig, axes = plt.subplots(2, 4, figsize=(15, 6))
for ax, name, feat in zip(axes.ravel(), RAW_FEATURES, FUZZY_FEATURES):
    mf = membership_functions(name)
    lo, hi, (a, b, c, d) = SPECS[name]
    x = mf["universe"]
    for k, col in (("low", "#c0504d"), ("optimal", "#2e7d32"), ("high", "#1f77b4")):
        ax.plot(x, mf[k], label=k, color=col, lw=2)
    ax.set_xlim(max(lo, a - (d - a) * 0.5), min(hi, d + (d - a) * 0.5))
    ax.set_title(f"{name}  ->  {feat}", fontsize=10)
    ax.set_ylim(-0.02, 1.05)
axes.ravel()[-1].axis("off")
axes.ravel()[0].legend(loc="center left")
fig.tight_layout()
out = Path(__file__).resolve().parent.parent / "docs" / "membership_functions.png"
fig.savefig(out, dpi=110)
print(out)
