"""Offline tests: synthetic arrays stand in for Planetary Computer data."""
import json

import numpy as np
import rasterio
import xarray as xr

import Cloud_Native_Pipeline as pipe


class ThresholdClassifier:
    """Stand-in model: class depends on the first feature, so results are easy to check."""
    def predict(self, X):
        return np.digitize(X[:, 0], [0.25, 0.5, 0.75]).astype(np.uint8) + 1


def feature_stack(ny=70, nx=90, n_bands=6, chunks=32):
    rng = np.random.default_rng(0)
    data = rng.random((n_bands, ny, nx))
    data[:, :5, :7] = np.nan                                   # masked (non-crop) pixels
    da = xr.DataArray(
        data, dims=["band", "y", "x"],
        coords={"band": [f"f{i}" for i in range(n_bands)],
                "y": 5_500_000 - 10 * np.arange(ny) - 5,
                "x": 600_000 + 10 * np.arange(nx) + 5},
    ).rio.write_crs("EPSG:32614")
    return da.chunk({"band": -1, "y": chunks, "x": chunks}) if chunks else da


def test_block_prediction_matches_single_pass(tmp_path):
    clf = ThresholdClassifier()
    full = pipe.predict_map(clf, feature_stack(chunks=None), str(tmp_path / "full.tif"))
    blocks = pipe.predict_map(clf, feature_stack(chunks=32), str(tmp_path / "blocks.tif"))
    np.testing.assert_array_equal(full, blocks)
    assert (blocks[:5, :7] == 0).all()                         # masked pixels stay 0
    assert set(np.unique(blocks[10:, 10:])) == {1, 2, 3, 4}

    with rasterio.open(tmp_path / "blocks.tif") as src:
        assert src.crs.to_epsg() == 32614
        assert src.nodata == 0
        np.testing.assert_array_equal(src.read(1), blocks)
        assert src.transform.a == 10 and src.transform.e == -10


def test_block_edges_follow_dask_chunks():
    fs = feature_stack(ny=70, nx=90, chunks=32)
    assert pipe.block_edges(fs, "y") == [(0, 32), (32, 64), (64, 70)]
    assert pipe.block_edges(feature_stack(chunks=None), "x") == [(0, 90)]


def test_metrics_are_saved(tmp_path, monkeypatch):
    monkeypatch.setattr(pipe, "OUTPUT_DIR", str(tmp_path))
    rng = np.random.default_rng(1)
    n_poly, px = 40, 25                                        # 40 fields, 25 pixels each
    y = np.repeat(np.arange(n_poly) % 4 + 1, px)
    X = rng.normal(0, 0.05, (len(y), 5)) + y[:, None]          # separable classes
    polygon_ids = np.repeat(np.arange(1, n_poly + 1), px)

    pipe.train_and_evaluate(X, y, polygon_ids)

    m = json.loads((tmp_path / f"metrics_{pipe.YEAR}.json").read_text())
    assert m["train_polygons"] + m["test_polygons"] == n_poly
    assert sum(m["test_polygons_per_class"].values()) == m["test_polygons"]
    assert m["overall_accuracy"] > 0.95
