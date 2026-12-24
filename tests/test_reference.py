"""Regression tests for the arithmetic-coded curves and online UE accounting."""

import csv
import json

import pytest

import reproduce_fig1
import reproduce_table1
from reference.ue_cost import csi
from reference.data import COMPARISON_BPC, CSV_PATH, MEAN_BITS, bracket, interpolate, load_curves, summary


def test_fig1_readouts():
    curves = load_curves()
    assert len(curves) == 10
    assert sum(map(len, curves.values())) == 141
    metrics = summary(curves)
    assert round(metrics["joint_gain_dB_at_1.2_bpc"], 2) == 4.07
    assert round(metrics["RD_over_MAP_gain_dB_at_0.4_bpc"], 2) == 2.97
    assert round(metrics["ra128_NMSE_dB_at_0.4_bpc"], 2) == -23.68
    assert round(metrics["refiner_saving_percent_at_minus_42.2_dB"], 2) == 5.23
    assert metrics["comparison_bpc"] == COMPARISON_BPC == 0.8
    assert metrics["mean_bits_per_report"] == MEAN_BITS == 819.2
    assert metrics == json.loads(CSV_PATH.with_name("fig1_summary.json").read_text(encoding="utf-8"))


def test_archive_integrity_and_bounds(tmp_path):
    curves = load_curves()
    with pytest.raises(ValueError):
        interpolate(curves["full10"], 1.57)
    # Reject ambiguous inverse interpolation even on a nonmonotone curve.
    folded = [{"nmse_db": x} for x in (-30, -32, -30)]
    with pytest.raises(ValueError):
        interpolate(folded, -31, "nmse_db", "bpc")
    edited = tmp_path / "bad.csv"
    data = CSV_PATH.read_text(encoding="utf-8")
    edited.write_text(data.replace(",20000,20000,", ",20000,0,", 1), encoding="utf-8")
    with pytest.raises(ValueError, match="Unverified"):
        load_curves(edited)


def test_table1(tmp_path):
    csv_file, trace = reproduce_table1.export(tmp_path / "table1.csv")
    with csv_file.open(encoding="utf-8", newline="") as fp:
        values = list(csv.DictReader(fp))
    assert csv_file.read_text(encoding="utf-8") == CSV_PATH.with_name("table1.csv").read_text(
        encoding="utf-8"
    )
    latex = csv_file.with_suffix(".tex").read_text(encoding="utf-8")
    assert r"\caption{UE Parameters and FLOPs at 0.8 bpc}" in latex
    assert latex.count(r"\cite{cheng2026variable}") == 2
    assert "D10/F200" in latex and "D20/F200" in latex
    assert [r["total_UE_GFLOPs"] for r in values] == [
        "0.0679",
        "0.1358",
        "0.2302",
        "14.0577",
        "27.9020",
        "0.1073",
        "0.1414",
    ]
    detail = json.loads(trace.read_text(encoding="utf-8"))
    assert detail["bpc"] == 0.8 and detail["bits_per_report"] == 819.2
    rows = detail["rows"]
    assert [r["ue_parameters"] for r in rows] == [
        2113664,
        4227328,
        1444192,
        800162,
        800162,
        1661516,
        2822348,
    ]
    nmse = {r["key"]: r["operating_point"]["nmse_db"] for r in rows}
    assert round(nmse["gm256"] - nmse["ra64"], 2) == 2.81
    assert round(nmse["gm256"] - nmse["ra128"], 2) == 3.43
    assert round(nmse["full10"] - nmse["ra128"], 2) == 14.09
    assert round(nmse["full20"] - nmse["ra128"], 2) == 11.44
    assert round(nmse["full10"] - nmse["full20"], 2) == 2.65


def test_shared_operating_point(tmp_path):
    """Cross-check Fig. 1 in bpc against the Table I calculation in coded bits."""
    _, trace = reproduce_table1.export(tmp_path / "indoor.csv")
    rows = json.loads(trace.read_text(encoding="utf-8"))["rows"]
    rates = (tmp_path / "indoor_rates.csv").read_text(encoding="utf-8")
    assert rates == CSV_PATH.with_name("table1_rates.csv").read_text(encoding="utf-8")
    comparison = list(csv.DictReader(rates.splitlines()))
    assert len(comparison) == len(rows) == 7
    figure = summary(load_curves())
    for item, row in zip(comparison, rows):
        key = row["key"]
        assert item["scheme"] == row["scheme"]
        assert float(item["bpc"]) == 0.8 and float(item["avg_bits"]) == 819.2
        lo, hi = float(item["lower_bits"]), float(item["upper_bits"])
        assert lo < MEAN_BITS < hi
        assert float(item["upper_weight"]) == pytest.approx((MEAN_BITS - lo) / (hi - lo))
        assert float(item["nmse_db"]) == pytest.approx(figure["NMSE_dB_at_0.8_bpc"][key])
        for ra in ("ra64", "ra128"):
            gains = figure[f"{ra}_gain_dB_at_0.8_bpc"]
            if key in gains:
                assert float(item[f"{ra}_gain_db"]) == pytest.approx(gains[key])


@pytest.mark.parametrize(
    "key, calls, bounds, db",
    [("full10", 10, (712, 896), -17.81), ("full20", 20, (760, 848), -20.45)],
)
def test_csicogen_prefixes_and_costs(key, calls, bounds, db):
    trace = csi.profile(calls)
    assert trace["denoiser_calls"] == calls
    assert trace["searches"] == 200 and trace["ddim_updates"] == 199
    costs = csi.count(calls)
    assert sum(costs["network"].values()) == 4097 + calls * 1_384_432_242
    assert sum(costs["sampler"].values()) == 210_124_800 + 3_263_799
    indoor = load_curves()
    assert round(interpolate(indoor["ra128"], COMPARISON_BPC), 2) == -31.90
    points = indoor[key]
    assert [r["setting"] for r in points] == trace["prefix_lengths"]
    a, b, weight = bracket(points, MEAN_BITS, "bits")
    assert (a["bits"], b["bits"]) == bounds and 0 < weight < 1
    assert round(interpolate(points, COMPARISON_BPC), 2) == db
    with pytest.raises(ValueError):
        interpolate(points, 1.57)


def test_fig1_export(tmp_path):
    pytest.importorskip("matplotlib")
    reproduce_fig1.export(tmp_path)
    assert (tmp_path / "RDplot.pdf").read_bytes().startswith(b"%PDF")
    assert (tmp_path / "RDplot.png").read_bytes().startswith(b"\x89PNG")
    assert json.loads((tmp_path / "summary.json").read_text(encoding="utf-8")) == summary(
        load_curves()
    )
