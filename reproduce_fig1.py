"""Regenerate TVT Fig. 1 from archived indoor arithmetic-code measurements."""

import argparse
import json
from pathlib import Path
from reference.data import load_curves, summary

# Citation numbers in the TVT manuscript. The legend follows citation order.
refs = {"ntc": 3, "full10": 4, "full20": 4, "gm128": 7, "gm256": 7}
spec = [
    ("gm128", r"GMTC, $K=128$", "#3396c6", (0, (4, 2)), "s", 3.15),
    ("gm256", r"GMTC, $K=256$", "#134f92", (0, (4, 1.7)), "v", 3.6),
    ("ntc", r"NTC Multi-Rate", "#c9520e", (0, (4.0, 1.55, 0.8, 1.55)), "o", 2.85),
    ("full10", r"CsiCoGen (D10/F200)", "#a91b53", (0, (5.4, 2.25)), ">", 3.15),
    ("full20", r"CsiCoGen (D20/F200)", "#056977", (0, (1.0, 1.75)), "h", 2.9),
    ("naive", r"NTC-GMTC (naïve), $K=128$", "#666666", (0, (0.8, 1.7)), "^", 3.45),
    ("map_wo", r"RA-NTC w/o refiner (MAP), $K=128$", "#c07808", (0, (4.7, 1.75)), "D", 3.32),
    (
        "rd_wo",
        r"RA-NTC w/o refiner (RD), $K=128$",
        "#754895",
        (0, (2.2, 1.2, 0.65, 1.2)),
        "P",
        3.55,
    ),
    ("ra64", r"RA-NTC, $K=64$", "#00795c", (1.85, (5.3, 2.4)), "o", 3.60),
    ("ra128", r"RA-NTC, $K=128$", "#000000", "-", (6, 1, 0), 5.10),
]


def render(curves, output, refs):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib import ticker

    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update(
        {
            "font.family": "serif",
            "font.serif": ["STIXGeneral"],
            "font.size": 7.5,
            "mathtext.fontset": "stix",
            "axes.linewidth": 0.52,
            "axes.labelsize": 8.2,
            "axes.axisbelow": True,
            "path.simplify": False,
            "xtick.direction": "in",
            "ytick.direction": "in",
            "xtick.major.width": 0.5,
            "ytick.major.width": 0.5,
            "xtick.major.size": 2.4,
            "ytick.major.size": 2.4,
            "xtick.major.pad": 2,
            "ytick.major.pad": 2,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "lines.solid_capstyle": "round",
            "lines.dash_capstyle": "round",
            "legend.framealpha": 1.0,
        }
    )
    f = plt.figure(figsize=(3.47, 2.74), dpi=300)
    a = f.add_axes([0.112, 0.134, 0.877, 0.849])
    for key, label, c, style, m, ms in spec:
        if key in refs:
            label += f" [{refs[key]}]"
        r = [(row["bpc"], row["nmse_db"]) for row in curves[key]]
        x, y = zip(*r)
        sel = list(range(len(r)))
        if key == "ntc":
            sel = [5, 9, 13, 16, 20, 24, 27, 30, 32, 34, 35]
        # Use measured prefixes only. Stagger markers and show both final snapshots.
        if key == "full10":
            sel = list(range(2, len(r)))
        if key == "full20":
            sel = list(range(4, len(r), 2))
        if key in ("map_wo", "rd_wo", "ra64", "ra128"):
            # Retain every point in the polyline and stagger markers on close curves.
            visible = [i for i, x0 in enumerate(x) if 0.4 <= x0 <= 2.25]
            if key in ("ra64", "ra128"):
                # Stagger the two complete models without moving either ablation.
                slots = (0, 3, 5) if key == "ra64" else (1, 4, 7)
                sel = [visible[i] for i in slots if i < len(visible)]
            else:
                offset = 0 if key == "map_wo" else 2
                sel = visible[offset::4]
        a.plot(
            x,
            y,
            ls=style,
            color=c,
            label=label,
            lw={"ra128": 1.22, "ra64": 1.07, "full10": 0.82, "full20": 0.86}.get(key, 0.80),
            marker=m,
            markevery=sel,
            markersize=ms,
            markeredgewidth=0.75,
            markerfacecolor=c if key in ("ra128", "full20") else "white",
            markeredgecolor=c,
        )
    a.set(xlim=(0.4, 2.25), ylim=(-48.8, -8.7))
    a.set_xticks([i / 5 for i in range(2, 12)])
    a.xaxis.set_major_formatter(ticker.FormatStrFormatter("%.1f"))
    a.set_yticks(range(-45, -9, 5))
    a.grid(visible=True, color="#c3c6c8", ls=(0, (1, 1.9)), lw=0.43)
    a.set_xlabel("Bits per complex dimension", labelpad=1.2)
    a.set_ylabel("NMSE (dB)", labelpad=1.2)
    lines, labels = a.get_legend_handles_labels()
    order = sorted(range(len(spec)), key=lambda i: refs.get(spec[i][0], 100))
    leg = a.legend(
        [lines[i] for i in order],
        [labels[i] for i in order],
        loc="upper right",
        fontsize=6.14,
        handlelength=2.00,
        handleheight=0.60,
        handletextpad=0.34,
        borderaxespad=0.30,
        labelspacing=0.045,
        borderpad=0.27,
        edgecolor="#a4a4a4",
        facecolor="white",
        fancybox=False,
    )
    leg.get_frame().set_linewidth(0.43)
    f.canvas.draw()
    box = leg.get_window_extent().transformed(a.transData.inverted())
    for line in lines:
        if line.get_path().intersects_bbox(box, filled=False):
            raise ValueError(f"Legend overlaps {line.get_label()}")
    # Expand the high-rate region including both selectors.
    zoom = a.inset_axes([0.065, 0.065, 0.315, 0.229], zorder=7)
    zoom.set(xlim=(1.905, 2.235), ylim=(-47.9, -43.1))
    zoom.set_xticks([1.95, 2.05, 2.15])
    zoom.set_yticks([-47, -46, -45, -44])
    zoom.tick_params(axis="both", length=1.6, width=0.37, pad=1.3, labelsize=6.25)
    zoom.grid(visible=True, color="#d0d0d0", ls=(0, (1, 1.9)), lw=0.34)
    for spine in zoom.spines.values():
        spine.set_linewidth(0.42)
    for line, params in zip(lines, spec):
        key, label, c, style, m, ms = params
        if key not in ("ra64", "ra128", "rd_wo", "map_wo"):
            continue
        x, y = line.get_data()
        # Mark one distinct measured point on each complete model in the inset.
        mark = {}
        if key in ("ra64", "ra128"):
            window = [
                i for i, rate in enumerate(x) if zoom.get_xlim()[0] <= rate <= zoom.get_xlim()[1]
            ]
            highlight = window[-1:] if key == "ra64" else window[:1]
            mark = dict(
                marker=m,
                markevery=highlight,
                markersize=ms * 0.84,
                markeredgewidth=0.62,
                markeredgecolor=c,
                markerfacecolor=c if key == "ra128" else "white",
            )
        zoom.plot(
            x, y, color=c, ls=style, lw={"ra128": 1.04, "ra64": 0.92}.get(key, 0.73), **mark
        )

    f.savefig(output / "RDplot.pdf", dpi=600, metadata={"CreationDate": None})
    f.savefig(output / "RDplot.png", dpi=300)
    plt.close(f)


def export(output):
    output = Path(output)
    curves = load_curves()
    render(curves, output, refs)
    metrics = summary(curves)
    with (output / "summary.json").open("w", encoding="utf-8", newline="\n") as stream:
        json.dump(metrics, stream, indent=2)
        stream.write("\n")
    return metrics


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("results/fig1"))
    args = parser.parse_args()
    print(json.dumps(export(args.out), indent=2))
