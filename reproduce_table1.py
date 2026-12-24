"""Rebuild TVT Table I at the same indoor comparison rate as Fig. 1."""

import argparse
import csv
import json
from pathlib import Path

from reference.data import COMPARISON_BPC as RATE, MEAN_BITS as BITS
from reference.data import bracket, interpolate, load_curves
from reference.ue_cost import ntc, refiner, csi

S, M = 16, 128
N = S * M
GROUPS = ("network", "gmtc", "refiner", "sampler")
SCHEMES = {
    "gm128": ("GMTC, K=128", 128),
    "gm256": ("GMTC, K=256", 256),
    "ntc": ("NTC Multi-Rate", 0),
    "full10": ("CsiCoGen (D10/F200)", 0),
    "full20": ("CsiCoGen (D20/F200)", 0),
    "ra64": ("RA-NTC, K=64", 64),
    "ra128": ("RA-NTC, K=128", 128),
}


def gmtc(k, key, data):
    sk = S * k
    d = dict(residual_subtraction=N, dense_projections_mac=2 * sk * M * M)
    if key in ("ra64", "ra128"):
        # Reuse all KLT projections. Inverse clipped spectra and log sums are
        # rate-specific constants. Apply the model prior before top-k.
        d.update(square_and_matmul=3 * sk * M, score=3 * sk, std_sqrt=N)
        # For each refined candidate, u=max(v,theta) and
        # score=.5*sum(log(u)+z**2/u)-log p. Drop the common log(theta)
        # term. Five operations per coordinate, M-1 additions per segment,
        # then one multiplication and one subtraction per segment.
        d.update(
            label_cdf=5 * sk - S,
            gaussian_rescore=4 * (6 * N + S),
            iwf_water_filling=4 * N,
            iwf_nearest_entropy=4 * N,
        )
    else:
        d.update(square_divide_sum=sk * (3 * M - 1), score=3 + k + 3 * sk, std_sqrt=N)
    d.update(quantization=6 * data["active"], logarithmic_tail=6 * data["tail"])
    return d


def table_row(key, rows):
    name, k = SCHEMES[key]
    stand = key.startswith("gm")
    adapt = key in ("ra64", "ra128")
    multi = key == "ntc"
    ops = {g: {} for g in GROUPS}
    par = {}
    sample = {}
    lo, hi, w = bracket(rows, BITS, "bits")
    operating = dict(bracket=[lo, hi], upper_weight=w, nmse_db=interpolate(rows, BITS, "bits"))
    if key in csi.CALLS:
        calls = csi.CALLS[key]
        path = csi.profile(calls)
        if [row["setting"] for row in rows] != path["prefix_lengths"]:
            raise ValueError(f"Measured prefixes do not match the {key} schedule")
        operating["encoder"] = path
        ops.update(csi.count(calls))
        par.update(csi.csicogen()[0])
    elif not stand:
        ops["network"] = ntc.count(multi)
        spec = (96, 2, 8, False) if multi else (48, 1, 6, True)
        par.update(ntc.ntc(*spec)[0])
        # Python scalar scale computation in the four UE Swin blocks.
        ops["network"]["swin.scale_pow"] = 4
        ny = 64 * (96 if multi else 48)
        ops["network"]["cdf.y_keys"] = 4 * ny
        ops["network"]["cdf.shift"] = 2
        if multi:
            # Level 1 uses floor((centered + 0.5)/step)
            # and level 0 uses round(centered/step). Only the extra offset changes
            # the total. Prepared step values are constants at each rate.
            assert [r["setting"] for r in operating["bracket"]] == [1.0, 0.0]
            coarse = 1.0 - operating["upper_weight"]
            ops["network"]["y.round"] = ny * (1.0 - coarse)
            ops["network"]["y.floor"] = ny * coarse
            ops["network"]["y.offset"] = ny * coarse
    if k:
        par["dictionary"] = k * (M * M + M + 1)
        sample = {
            name: interpolate(rows, BITS, "bits", name) / 20000 for name in ("active", "tail")
        }
        ops["gmtc"] = gmtc(k, key, sample)
        if adapt:
            ops["refiner"] = refiner.count(k)
            par.update(refiner.parameter_counts(k))
    costs = {g: sum(ops[g].values()) for g in GROUPS}
    return dict(
        key=key,
        scheme=name,
        ue_parameters=sum(par.values()),
        parameter_counts=par,
        ue_flops=costs,
        total_ue_flops=sum(costs.values()),
        sample_counts=sample,
        operating_point=operating,
        terms=ops,
    )


def compute():
    curves = load_curves()
    return [table_row(key, curves[key]) for key in SCHEMES]


def tex(rows):
    """Typeset the seven rows with the manuscript citation keys and rounding."""
    names = dict(gm128=r"GMTC, $K{=}128$~\cite{GMTC}", gm256=r"GMTC, $K{=}256$~\cite{GMTC}",
                 ntc=r"NTC Multi-Rate~\cite{NTC_CSI}",
                 full10=r"CsiCoGen (D10/F200)~\cite{cheng2026variable}",
                 full20=r"CsiCoGen (D20/F200)~\cite{cheng2026variable}",
                 ra64="RA-NTC, $K{=}64$", ra128="RA-NTC, $K{=}128$")
    lines = [
        r"\begin{table}[t]",
        r"\centering",
        rf"\caption{{UE Parameters and FLOPs at {RATE:g} bpc}}",
        r"""\label{tab:complexity}
\vspace{-2mm}
\fontsize{7.25pt}{8.7pt}\selectfont
\renewcommand{\arraystretch}{1.08}
\setlength{\tabcolsep}{0.75pt}
\begin{tabular*}{\columnwidth}{@{\extracolsep{\fill}}lrrrrrr@{}}
\toprule
& Params. & \multicolumn{5}{c}{UE GFLOPs per CSI} \\
\cmidrule(lr){3-7}
Scheme & (M) & Network & GMTC & Refiner & Sampler & Total \\
\midrule""",
    ]
    for row in rows:
        key = row["key"]
        parts = [row["ue_flops"][g] for g in GROUPS] + [row["total_ue_flops"]]
        values = [f'{row["ue_parameters"]/1e6:.3f}'] + [f"{p/1e9:.4f}" if p else "--" for p in parts]
        lines.extend([names[key], "& " + " & ".join(values) + r" \\"])
    lines.extend([r"\bottomrule", r"\end{tabular*}", r"\vspace{-3mm}", r"\end{table}", ""])
    return "\n".join(lines)


def write_rates(output, rows, gains):
    """Keep the measured bounds and full-precision comparisons beside the rounded table."""
    with output.open("w", encoding="utf-8", newline="") as fp:
        writer = csv.writer(fp, lineterminator="\n")
        writer.writerow([
            "scheme", "bpc", "avg_bits", "lower_bits", "upper_bits", "upper_weight",
            "nmse_db", "total_UE_GFLOPs", "ra64_gain_db", "ra128_gain_db",
        ])
        for row in rows:
            point = row["operating_point"]
            lo, hi = point["bracket"]
            writer.writerow([
                row["scheme"], RATE, BITS, lo["bits"], hi["bits"], point["upper_weight"],
                point["nmse_db"], row["total_ue_flops"] / 1e9,
                gains["ra64"][row["key"]], gains["ra128"][row["key"]],
            ])


def export(output):
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    rows = compute()
    nmse = {r["key"]: r["operating_point"]["nmse_db"] for r in rows}
    gains = {
        ra: {key: value - nmse[ra] for key, value in nmse.items()}
        for ra in ("ra64", "ra128")
    }
    write_rates(output.with_name(output.stem + "_rates.csv"), rows, gains)
    trace = output.with_name(output.stem + "_trace.json")
    trace.write_text(
        json.dumps(
            dict(
                source="Archived COST2100 indoor measurements",
                bits_per_report=BITS,
                bpc=RATE,
                nmse_db=nmse,
                nmse_reduction_db=gains,
                rows=rows,
            ),
            indent=2,
        )
        + "\n",
        encoding="utf8",
    )
    with output.open("w", encoding="utf8", newline="") as fp:
        writer = csv.writer(fp, lineterminator="\n")
        writer.writerow(
            [
                "scheme",
                "parameters_M",
                "network_GFLOPs",
                "GMTC_GFLOPs",
                "refiner_GFLOPs",
                "sampler_GFLOPs",
                "total_UE_GFLOPs",
            ]
        )
        for row in rows:
            parts = [row["ue_flops"][group] for group in GROUPS]
            writer.writerow(
                [row["scheme"], f"{row['ue_parameters']/1e6:.3f}"]
                + [f"{v/1e9:.4f}" for v in parts + [row["total_ue_flops"]]]
            )
    output.with_suffix(".tex").write_text(tex(rows), encoding="utf-8")
    return output, trace


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("results/table1.csv"))
    args = parser.parse_args()
    for path in export(args.output):
        print(path)
    print(args.output.with_name(args.output.stem + "_rates.csv"))
    print(args.output.with_suffix(".tex"))
