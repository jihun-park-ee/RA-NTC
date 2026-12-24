"""Read archived TVT manuscript operating points without model dependencies."""
import csv
import math
from pathlib import Path


CSV_PATH = Path(__file__).with_name("indoor.csv")
COMPARISON_BPC = 0.8
COMPLEX_DIMENSIONS = 1024
MEAN_BITS = COMPARISON_BPC * COMPLEX_DIMENSIONS
COUNTS = {
    "full10": 9,
    "full20": 19,
    "gm128": 11,
    "gm256": 11,
    "ntc": 38,
    "naive": 10,
    "map_wo": 10,
    "rd_wo": 11,
    "ra64": 11,
    "ra128": 11,
}


def load_curves(path=CSV_PATH):
    curves = {key: [] for key in COUNTS}
    with Path(path).open(encoding="utf-8-sig", newline="") as rows:
        for row in csv.DictReader(rows):
            key = row["key"]
            if key not in COUNTS:
                raise ValueError(f"Unknown curve {key!r}")
            is_csi = key in ("full10", "full20")
            expected = "uniform_arithmetic" if is_csi else "arithmetic"
            if (
                row["rate_basis"] != expected
                or int(row["samples"]) != 20000
                or int(row["verified"]) != 20000
            ):
                raise ValueError(f"Unverified measurement for {key}")
            for field in ("setting", "bits", "bpc", "nmse_db"):
                row[field] = float(row[field])
                if not math.isfinite(row[field]):
                    raise ValueError(f"Invalid {field} for {key}")
            if row["bits"] < 0 or abs(row["bits"] / COMPLEX_DIMENSIONS - row["bpc"]) > 1e-10:
                raise ValueError(f"Inconsistent rate for {key}")
            if is_csi and row["bits"] != 8 * (row["setting"] + 1):
                raise ValueError(f"Invalid prefix length for {key}")
            if row["active"] or row["tail"]:
                if not 0 <= int(row["tail"]) <= int(row["active"]) <= 2048 * 20000:
                    raise ValueError(f"Invalid tail or active counts for {key}")
            curves[key].append(row)
    for key, values in curves.items():
        values.sort(key=lambda row: row["bpc"])
        if (
            any(len({v[k] for v in values}) != COUNTS[key] for k in ("bpc", "setting"))
            or len(values) != COUNTS[key]
        ):
            raise ValueError(f"Missing or duplicate operating points for {key}")
    # Only snapshots on the official DDIM grid are measured.
    for key, calls in (("full10", 10), ("full20", 20)):
        expected = [199 - round(199 * i / (calls - 1)) for i in reversed(range(calls - 1))]
        if [row["setting"] for row in curves[key]] != expected:
            raise ValueError(f"Unexpected transmitted prefixes for {key}")
    return curves


def bracket(points, target, axis="bpc"):
    """Locate a unique crossing between adjacent points in measured rate order."""
    exact = [row for row in points if row[axis] == target]
    pairs = [
        (a, b)
        for a, b in zip(points, points[1:])
        if min(a[axis], b[axis]) < target < max(a[axis], b[axis])
    ]
    if len(exact) == 1 and not pairs:
        return exact[0], exact[0], 0.0
    if len(pairs) != 1 or exact:
        raise ValueError(f"No unique bracket for {target} {axis}. Cannot extrapolate.")
    lo, hi = pairs[0]
    return lo, hi, (target - lo[axis]) / (hi[axis] - lo[axis])


def interpolate(points, target, axis="bpc", output="nmse_db"):
    lo, hi, w = bracket(points, target, axis)
    return (1 - w) * float(lo[output]) + w * float(hi[output])


def summary(curves):
    def nmse(k, rate):
        return interpolate(curves[k], rate)

    rates = {k: interpolate(curves[k], -42.2, "nmse_db", "bpc") for k in ("rd_wo", "ra128")}
    baselines = ("gm128", "gm256", "ntc", "full10", "full20")
    at_rate = {k: nmse(k, COMPARISON_BPC) for k in (*baselines, "ra64", "ra128")}
    return {
        "comparison_bpc": COMPARISON_BPC,
        "mean_bits_per_report": MEAN_BITS,
        f"NMSE_dB_at_{COMPARISON_BPC:g}_bpc": at_rate,
        f"ra64_gain_dB_at_{COMPARISON_BPC:g}_bpc": {
            k: at_rate[k] - at_rate["ra64"] for k in baselines
        },
        f"ra128_gain_dB_at_{COMPARISON_BPC:g}_bpc": {
            k: at_rate[k] - at_rate["ra128"] for k in baselines
        },
        "source": "Archived COST2100 indoor arithmetic-coded measurements",
        "joint_gain_dB_at_1.2_bpc": nmse("naive", 1.2) - nmse("map_wo", 1.2),
        "RD_over_MAP_gain_dB_at_0.4_bpc": nmse("map_wo", 0.4) - nmse("rd_wo", 0.4),
        "ra128_NMSE_dB_at_0.4_bpc": nmse("ra128", 0.4),
        "ra128_over_gm256_gain_dB_at_0.4_bpc": nmse("gm256", 0.4) - nmse("ra128", 0.4),
        "bpc_at_minus_42.2_dB": rates,
        "refiner_saving_percent_at_minus_42.2_dB": 100 * (1 - rates["ra128"] / rates["rd_wo"]),
        "NMSE_dB_at_2.2_bpc": {k: nmse(k, 2.2) for k in ("rd_wo", "ra128", "ra64")},
    }
