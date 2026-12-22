from __future__ import annotations

import json

import numpy as np

from src.config import load_config, set_seed
from src.data.bhoonidhi import BhoonidhiClient, resolve_bhoonidhi_credentials
from src.data.ingest import parse_ocm_wavelength_nm, parse_sar_calibration_constants
from src.data.scene_schema import build_macro_block_splits


def test_config_and_seed():
    cfg = load_config("configs/default.yaml")
    assert cfg["project"]["name"] == "RADAR-HSI"
    assert "mumbai_arabian_sea" in cfg["aois"]
    assert "andaman_malacca" in cfg["aois"]
    set_seed(42)
    a = np.random.rand(5)
    set_seed(42)
    b = np.random.rand(5)
    assert np.allclose(a, b)


def test_macro_block_splits_zero_overlap():
    mask = np.ones((50, 50), dtype=bool)
    mask[:, 42:] = False
    split = build_macro_block_splits(mask, n_blocks=5, seed=42)
    assert set(np.unique(split)).issubset({0, 1, 2, 3})
    assert np.all(split[~mask] == 0)
    assert np.all(split[mask] > 0)

    # Verify zero block-level overlap between train (1), val (2), test (3)
    row_edges = np.linspace(0, 50, 6, dtype=int)
    col_edges = np.linspace(0, 50, 6, dtype=int)
    for br in range(5):
        for bc in range(5):
            blk = split[row_edges[br] : row_edges[br + 1], col_edges[bc] : col_edges[bc + 1]]
            nonzero = set(np.unique(blk)) - {0}
            assert len(nonzero) <= 1


def test_ingest_xml_and_wavelength_parsers(tmp_path):
    xml_p = tmp_path / "product.xml"
    xml_p.write_text(
        '<Product><CalibrationConstant pol="HH">68.5</CalibrationConstant>'
        '<CalibrationConstant pol="HV">70.1</CalibrationConstant></Product>',
        encoding="utf-8",
    )
    consts = parse_sar_calibration_constants(xml_p)
    assert consts["HH"] == 68.5 and consts["HV"] == 70.1
    assert parse_ocm_wavelength_nm("Remote Sensing Reflectance (681 nm)", 0) == 681.0


def test_bhoonidhi_credentials_and_cql2_payload(monkeypatch, tmp_path):
    monkeypatch.setenv("BHOONIDHI_USER_ID", "test_user")
    monkeypatch.setenv("BHOONIDHI_PASSWORD", "test_pass")
    uid, pwd = resolve_bhoonidhi_credentials(project_root=tmp_path)
    assert uid == "test_user" and pwd == "test_pass"

    captured = {}

    class _FakeResp:
        def __init__(self, body: dict):
            self._b = json.dumps(body).encode("utf-8")
        def read(self):
            return self._b
        def __enter__(self):
            return self
        def __exit__(self, *args):
            return False

    def _fake_urlopen(req, timeout=30):
        captured["body"] = json.loads(req.data.decode("utf-8"))
        return _FakeResp({"features": [{"id": "X1", "properties": {}}]})

    monkeypatch.setattr("urllib.request.urlopen", _fake_urlopen)
    client = BhoonidhiClient("test_user", "test_pass")
    client._token = "dummy_jwt"
    feats = client.search_online_scenes("EOS-04_SAR-MRS_L2B", (72.2, 18.5, 73.2, 19.4))
    assert len(feats) == 1
    assert captured["body"]["filter-lang"] == "cql2-json"
    assert captured["body"]["filter"]["args"][1] == "Y"
