"""Aligned RAS views on the model grid. Slice indices are zero-based."""

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D


def visualize_case(image, gt, pred, out_path, title="TMJ Segmentation", num_classes=2):
    names = ["TMJ"] if num_classes == 2 else ["Condyle", "Glenoid fossa"]
    colors = ["#ffb330", "#00dce8"]
    rows = [(k, m) for k, m in (("Reference", gt), ("Prediction", pred)) if m is not None]
    height = 4.35 * len(rows) + 1.05
    fig, axes = plt.subplots(len(rows), 3, figsize=(12, height), squeeze=False)
    fig.subplots_adjust(left=0.015, right=0.985, bottom=0.55 / height, top=1 - 0.9 / height,
                        hspace=0.16, wspace=0.045)
    focus = (gt if gt is not None else pred) > 0
    lo, hi = np.percentile(image[::3, ::3, ::3], [1, 99.8])
    for col, (axis, plane) in enumerate(((2, "Axial"), (1, "Coronal"), (0, "Sagittal"))):
        counts = np.count_nonzero(focus, axis=tuple(a for a in range(3) if a != axis))
        index = int(counts.argmax()) if counts.any() else image.shape[axis] // 2
        key = tuple(index if a == axis else slice(None) for a in range(3))
        for row, (label, mask) in enumerate(rows):
            ax = axes[row, col]
            ax.imshow(image[key].T, cmap="gray", origin="lower", vmin=lo, vmax=hi)
            for c in range(1, num_classes):
                area = mask[key].T == c
                if area.any() and not area.all():
                    ax.contour(area, levels=[0.5], colors=[colors[c - 1]], linewidths=1.3)
            ax.set_title(f"{label}   {plane} [{index}]")
            ax.axis("off")
    fig.suptitle(title, fontsize=15, fontweight="bold", y=1 - 0.12 / height)
    handles = [Line2D([], [], color=color, lw=3, label=name) for name, color in zip(names, colors)]
    fig.legend(handles=handles, loc="lower center", ncol=len(names), frameon=False)
    fig.savefig(out_path, dpi=110)
    plt.close(fig)
    return out_path
