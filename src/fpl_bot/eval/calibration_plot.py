"""Calibration PNGs rendered from in-memory values without an image decoder."""

from pathlib import Path


def calibration_png(
    path: Path, title: str, xlabel: str, ylabel: str, panels, *, probability=True
) -> Path:
    import vl_convert as vlc

    charts = []
    for label, predicted, actual, counts in panels:
        values = [
            {"x": x, "y": y, "count": n} for x, y, n in zip(predicted, actual, counts, strict=True)
        ]
        low = 0 if probability or not values else min(0, *predicted, *actual)
        high = 1 if probability or not values else max(0.01, *predicted, *actual) * 1.05
        scale = {"domain": [low, high], "nice": False}
        charts.append(
            {
                "title": label,
                "width": 365 if len(panels) > 1 else 600,
                "height": 350 if len(panels) > 1 else 500,
                "encoding": {
                    "x": {"field": "x", "type": "quantitative", "title": xlabel, "scale": scale},
                    "y": {"field": "y", "type": "quantitative", "title": ylabel, "scale": scale},
                },
                "data": {"values": values},
                "layer": [
                    {
                        "data": {"values": [{"x": v, "y": v} for v in (low, high)]},
                        "mark": {"type": "line", "color": "#697586", "strokeDash": [6, 4]},
                    },
                    *([{"mark": "line"}] if len(values) > 1 else []),
                    {
                        "mark": {"type": "circle", "opacity": 0.8},
                        "encoding": {
                            "size": {
                                "field": "count",
                                "type": "quantitative",
                                "legend": None,
                                "scale": {"range": [45, 260]},
                            }
                        },
                    },
                ],
            }
        )
    spec = {
        "title": {
            "text": title,
            "subtitle": "Dashed line = perfect calibration. Larger dots represent more observations.",
        },
        "concat": charts,
        "columns": 2 if len(charts) == 4 else len(charts),
    }
    png = vlc.vegalite_to_png(spec, scale=1.5)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(png)
    return path
