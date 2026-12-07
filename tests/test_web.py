"""Parity and edge-case checks for the standalone browser app (web/herschel_bulkley_fit.html)."""

from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest

from hb_mullineux import chlorine_as_hb, compare_nested_models, fit_herschel_bulkley, synthetic_data

HTML = Path(__file__).resolve().parents[1] / "web" / "herschel_bulkley_fit.html"


def _core() -> str:
    text = HTML.read_text(encoding="utf-8")
    return text[text.index("/* CORE-BEGIN */"):text.index("/* CORE-END */")]


def test_app_contains_the_core() -> None:
    core = _core()
    for name in ("function determinant(", "function fitHB(", "function goodness(", "function nestedModels("):
        assert name in core


@pytest.mark.skipif(shutil.which("node") is None, reason="Node.js is not installed")
def test_javascript_core_matches_python(tmp_path: Path) -> None:
    x, y = synthetic_data(seed=1, noise=0.03)
    xc, yc = chlorine_as_hb()
    script = tmp_path / "parity.js"
    script.write_text(_core() + f"""
const x = {json.dumps(x.tolist())}, y = {json.dumps(y.tolist())};
const f = fitHB(x, y, 5.0);
const g = goodness(x, y, x.map(v => f.y0 + f.K * Math.pow(v, f.n)), 3, f.jtjInv);
const mods = nestedModels(x, y, f, 5.0).map(m => [m.S, m.aicc, m.test ? m.test.F : null, m.test ? m.test.p : null]);
const fc = fitHB({json.dumps(xc.tolist())}, {json.dumps(yc.tolist())}, 1.4);
console.log(JSON.stringify({{
  fit: [f.y0, f.K, f.n, f.S],
  se: f.se,
  gof: [g.rmse, g.s, g.r2, g.adj, g.aicc, g.bic, g.dw],
  mods,
  chlorine: [fc.y0, -fc.K / fc.y0, fc.n]
}}));
""", encoding="utf-8")
    out = json.loads(subprocess.run(["node", str(script)], capture_output=True, text=True, check=True).stdout)
    fit = fit_herschel_bulkley(x, y)
    assert np.allclose(out["fit"], [fit.y0, fit.K, fit.n, fit.S], rtol=1e-11)
    assert np.allclose(out["se"], fit.standard_errors, rtol=1e-10)
    g = fit.gof
    assert np.allclose(out["gof"], [g.rmse, g.residual_std_error, g.r_squared, g.adjusted_r_squared, g.aicc, g.bic, g.durbin_watson], rtol=1e-10)
    cmp = compare_nested_models(x, y, fit, {"y0": fit.y0, "K": fit.K, "n": fit.n})
    tests_by_name = {t.reduced: t for t in cmp.tests}
    key_map = {"Newtonian": "Newtonian", "Power law": "power law (y0=0)", "Bingham": "Bingham (n=1)"}
    for (S, aicc, F, p), mf in zip(out["mods"], cmp.models):
        assert abs(S / mf.S - 1) < 1e-8 and abs(aicc - mf.aicc) < 1e-6
        short = mf.name.split("  ")[0]
        if short in key_map:
            t = tests_by_name[key_map[short]]
            assert abs(F / t.F - 1) < 1e-7 and abs(p - t.p_value) < 1e-7 + 1e-4 * t.p_value
    fc_py = fit_herschel_bulkley(xc, yc, n_max=1.4)
    assert np.allclose(out["chlorine"], [fc_py.y0, -fc_py.K / fc_py.y0, fc_py.n], rtol=1e-10)


@pytest.mark.skipif(shutil.which("node") is None, reason="Node.js is not installed")
def test_javascript_edge_cases(tmp_path: Path) -> None:
    xb = np.geomspace(1.0, 100.0, 20)
    yb = 5.0 + 2.0 * xb
    script = tmp_path / "edge.js"
    script.write_text(_core() + f"""
const xb = {json.dumps(xb.tolist())}, yb = {json.dumps(yb.tolist())};
const fb = fitHB(xb, yb, 5.0);
const bingTest = nestedModels(xb, yb, fb, 5.0).find(m => m.name === "Bingham").test;
const ic = informationCriteria(0, 4, 3);
console.log(JSON.stringify({{
  t995: tQuantile(0.995, 1),
  bingFNull: Number.isNaN(bingTest.F),
  bingPNull: Number.isNaN(bingTest.p),
  icNegInf: ic.aic === -Infinity && ic.aicc === -Infinity && ic.bic === -Infinity,
  errDistinct: Boolean(fitHB([1, 1, 10, 10], [5, 5.1, 9, 9.1], 5.0).error),
  errConstY: Boolean(fitHB([1, 2, 4, 8], [5, 5, 5, 5], 5.0).error),
}}));
""", encoding="utf-8")
    out = json.loads(subprocess.run(["node", str(script)], capture_output=True, text=True, check=True).stdout)
    assert abs(out["t995"] - 63.6567) < 1e-3
    assert out["bingFNull"] and out["bingPNull"]
    assert out["icNegInf"]
    assert out["errDistinct"] and out["errConstY"]
