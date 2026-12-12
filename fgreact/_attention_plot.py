"""Render model attention for the functional groups in a reaction."""

from itertools import groupby
from pathlib import Path


def save_attention(units, output):
    try:
        from matplotlib.figure import Figure
    except ModuleNotFoundError as error:
        if error.name != "matplotlib":
            raise
        raise ImportError(
            "Install the visualization extra from the repository root with "
            "python -m pip install -e '.[visualization]'"
        ) from error

    tokens_per_row = 18
    rows = [units[i:i + tokens_per_row] for i in range(0, len(units), tokens_per_row)]
    width = max(7, 0.55 * len(rows[0]))
    figure = Figure(figsize=(width, 3.4 * len(rows)), constrained_layout=True)
    axes = figure.subplots(len(rows), 1, sharey=True, squeeze=False)
    maximum = max(unit["attention"] for unit in units)
    colors = {"reactant": "#32678f", "product": "#ab5224"}

    for axis, row in zip(axes[:, 0], rows):
        positions = range(len(row))
        axis.bar(positions, [item["attention"] for item in row],
                 color=[colors[item["side"]] for item in row], width=0.68)
        axis.set_xticks(list(positions))
        axis.set_xticklabels([item["token"] for item in row], rotation=40, ha="right")
        axis.set_ylim(0, maximum * 1.14 if maximum else 1)
        axis.set_ylabel("Mean attention")
        axis.set_axisbelow(True)
        axis.grid(axis="y", color="#e0e5ea", linewidth=0.7)
        for edge in ("top", "right"):
            axis.spines[edge].set_visible(False)

        groups = groupby(positions, key=lambda i: (row[i]["side"], row[i]["molecule_index"]))
        for (side, molecule), indices in groups:
            group = list(indices)
            first, last = group[0], group[-1]
            if first:
                axis.axvline(first - 0.5, color="#b1bdc7", linewidth=0.8)
            axis.text((first + last) / 2, 1.025, f"{side.title()} {molecule + 1}",
                      color=colors[side], ha="center", va="bottom",
                      fontsize=8 if len(row) > 12 else 10,
                      transform=axis.get_xaxis_transform())

    axes[-1, 0].set_xlabel("Functional-group token")
    figure.suptitle("[CLS] attention to functional groups")
    target = Path(output)
    if not target.suffix:
        target = target.with_suffix(".png")
    target.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(target, dpi=170)
    return target
