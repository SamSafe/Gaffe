import warnings
from types import SimpleNamespace

import polars as pl

from fpl_bot.eval.bps_diagnostics import plot_calibration_per_position
from fpl_bot.eval.xpts_diagnostics import plot_decile_calibration


def test_calibration_png_with_sparse_bins_and_missing_positions(tmp_path):
    frame = pl.DataFrame(
        {
            "total_points": [-1, 2, 5, 11],
            "e_xpts": [0.0, 2.0, 4.0, 7.0],
            "actual_bonus": [0, 1, 2, 3],
            "sim_p0": [0.9, 0.4, 0.2, 0.1],
        }
    )
    data = SimpleNamespace(eval_df=frame, positions_test=["GKP", "DEF", "MID", "MID"])
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        for path in (
            plot_decile_calibration(frame, tmp_path / "points.png"),
            plot_calibration_per_position(data, tmp_path / "bonus.png"),
        ):
            assert path.read_bytes().startswith(b"\x89PNG\r\n\x1a\n")
