from xml.etree import ElementTree

import pytest

from scripts.paper_table import DATA, main_table, one_row, quantitative_table


def test_published_text_table_is_generated_from_paper_measurements():
    readme = (DATA / "README.md").read_text(encoding="utf-8")
    table = quantitative_table(DATA)
    assert table in readme
    rows = {r.findtext("th"): r for r in ElementTree.fromstring(table).findall("./tbody/tr")}
    assert len(rows) == 10
    assert ["".join(c.itertext()) for c in rows["VBench mean ↑"].findall("td")] == [
        "0.701", "0.706", "0.685", "0.654", "0.641", "0.656"
    ]
    fvd = rows["FVD ↓"].findall("td")
    assert ["".join(c.itertext()) for c in fvd] == ["1257.3", "524.9", "—", "—", "3719", "2111"]
    assert [c.findtext("strong") for c in fvd] == [None, "524.9", None, None, None, "2111"]


def test_original_quality_and_speed_summary_is_available():
    table = main_table(DATA)
    assert "| Diffusion baseline | 0.685 | 0.701 | 1257.3 | 95.4 | 100 |" in table
    assert "| EnVid | 0.654 | 0.706 | 524.9 | 26.3 | 1 |" in table


def test_measurement_selection_rejects_ambiguous_operating_points():
    rows = [{"model": "envid", "cfg": "3"}] * 2
    with pytest.raises(ValueError, match="found 2"):
        one_row(rows, model="envid", cfg="3")
    with pytest.raises(ValueError, match="found 0"):
        one_row(rows, model="envid", cfg="4")
