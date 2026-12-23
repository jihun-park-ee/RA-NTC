"""Regression tests for the arithmetic-coded curves and online UE accounting."""

import csv
import json

import pytest

import reproduce_fig1
import reproduce_table1
from reference.data import CSV_PATH, interpolate, load_curves, summary


def test_fig1_readouts():
    curves = load_curves()
    assert len(curves) == 10
    assert sum(map(len, curves.values())) == 136
    metrics = summary(curves)
    assert round(metrics["joint_gain_dB_at_1.2_bpc"], 2) == 4.07
    assert round(metrics["RD_over_MAP_gain_dB_at_0.4_bpc"], 2) == 2.97
    assert round(metrics["ra128_NMSE_dB_at_0.4_bpc"], 2) == -23.68
    assert round(metrics["refiner_saving_percent_at_minus_42.2_dB"], 2) == 5.23


def test_archive_integrity_and_bounds(tmp_path):
    curves = load_curves()
    with pytest.raises(ValueError):
        interpolate(curves["full100"], 0.8)
    # Two crossings straddle this NMSE near the nonmonotone endpoint.
    with pytest.raises(ValueError):
        interpolate(curves["full200"], -31, "nmse_db", "bpc")
    edited = tmp_path / "bad.csv"
    data = CSV_PATH.read_text(encoding="utf-8")
    edited.write_text(data.replace(",20000,20000,", ",20000,0,", 1), encoding="utf-8")
    with pytest.raises(ValueError, match="Unverified"):
        load_curves(edited)


def test_table1(tmp_path):
    csv_file, trace = reproduce_table1.export(tmp_path / "table1.csv")
    with csv_file.open(encoding="utf-8", newline="") as fp:
        values = list(csv.DictReader(fp))
    assert [r["total_UE_GFLOPs"] for r in values] == [
        "0.0679",
        "0.1358",
        "0.2302",
        "138.5493",
        "277.0986",
        "0.1073",
        "0.1414",
    ]
    rows = json.loads(trace.read_text(encoding="utf-8"))["rows"]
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
    assert round(nmse["gm256"] - nmse["ra64"], 2) == 2.82
    assert round(nmse["gm256"] - nmse["ra128"], 2) == 3.45
    assert round(nmse["full100"] - nmse["ra128"], 2) == 3.02
    assert round(nmse["full200"] - nmse["ra128"], 2) == 7.06


def test_fig1_export(tmp_path):
    pytest.importorskip("matplotlib")
    reproduce_fig1.export(tmp_path)
    assert (tmp_path / "RDplot.pdf").read_bytes().startswith(b"%PDF")
    assert (tmp_path / "RDplot.png").read_bytes().startswith(b"\x89PNG")
    assert json.loads((tmp_path / "summary.json").read_text(encoding="utf-8")) == summary(
        load_curves()
    )
