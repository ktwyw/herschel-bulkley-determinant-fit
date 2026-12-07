import json
from pathlib import Path

import numpy as np
import pytest

from hb_mullineux.cli import _finite, main, read_csv
from hb_mullineux import synthetic_data


def test_cli_reads_header_csv_and_writes_json(tmp_path: Path) -> None:
    x, y = synthetic_data(seed=1)
    csv_path = tmp_path / "data.csv"
    csv_path.write_text("shear_rate_1_s,shear_stress_Pa\n" + "\n".join(f"{a},{b}" for a, b in zip(x, y)))
    out = tmp_path / "fit.json"
    assert main([str(csv_path), "--json", str(out)]) == 0
    payload = json.loads(out.read_text())
    assert 0.3 < payload["n"] < 0.45


def test_read_csv_semicolon_decimal_comma_and_no_header(tmp_path: Path) -> None:
    p = tmp_path / "eu.csv"
    p.write_text("1;7,5\n2;9,1\n4;11,3\n8;14,0\n")
    x, y, labels = read_csv(p)
    assert np.allclose(x, [1, 2, 4, 8]) and np.allclose(y, [7.5, 9.1, 11.3, 14.0])
    assert labels == ("column 1", "column 2")


def test_read_csv_comments_quotes_and_stress_col_first(tmp_path: Path) -> None:
    p = tmp_path / "quoted.csv"
    p.write_text('# header comment\n"stress","rate"\n"5","1"\n"7","2"\n"10","4"\n"14","8"\n')
    x, y, labels = read_csv(p, stress_col="stress")
    assert labels == ("rate", "stress")
    assert np.allclose(x, [1, 2, 4, 8]) and np.allclose(y, [5, 7, 10, 14])


@pytest.mark.parametrize("text, kw, msg", [
    ("1,5\n2,nan\n4,10\n8,14\n", {}, "finite"),
    ("rate,stress\n1,5\n2,7\n4,10\n8,14\n", dict(rate_col="rate", stress_col="rate"), "different"),
    ("1,5\n2,7\n4,10\n8,14\n", dict(rate_col="rate"), "no header"),
    ("rate,stress\n1,5\n2,7\n4,10\n8,14\n", dict(stress_col="sigma"), "No column"),
])
def test_read_csv_rejects_bad_input(tmp_path: Path, text, kw, msg) -> None:
    p = tmp_path / "bad.csv"
    p.write_text(text)
    with pytest.raises(ValueError, match=msg):
        read_csv(p, **kw)


def test_cli_json_is_rfc8259_and_plot_handles_unsorted_csv(tmp_path: Path) -> None:
    x = np.geomspace(1.0, 100.0, 20)
    y = 5.0 + 2.0 * x
    p = tmp_path / "desc.csv"
    p.write_text("rate,stress\n" + "\n".join(f"{a},{b}" for a, b in zip(x[::-1], y[::-1])))
    jp, pp = tmp_path / "out.json", tmp_path / "out.png"
    assert main([str(p), "--json", str(jp), "--plot", str(pp)]) == 0
    raw = jp.read_text(encoding="utf-8")
    assert "NaN" not in raw and "Infinity" not in raw
    assert pp.stat().st_size > 10_000
    assert json.loads(json.dumps(_finite({"a": float("nan"), "b": float("-inf")}), allow_nan=False)) == {"a": None, "b": None}
