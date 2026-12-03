"""
Light-curve normalisation shared by the website (build_site.py) and the automatic fits (fit_ahs_auto.py).

Every series (survey + filter) is divided by its quiescent ("baseline") flux:

    baseline = median flux of the series' points that are out of event, within the time span shared by the
               ZTF forced photometry and ATLAS (so series with different coverage get the same reference time
               range), and outside any manual window (data/target_overrides.json "baseline_exclude").

Out of event means the model of the target's fit (data/ahs or data/ahs_auto) is within EVENT_TOL of 1 at that
time; without a fit every point counts. If too few points remain, the restrictions are relaxed in turn (first
the common span; a series observed almost only during the event is then scaled to the fitted model,
median(flux / model); last, all points). Rubin series are short and recent, so they use their own span.
"""

from __future__ import annotations

import json
import os

import numpy as np

from common import BASE_DIR

FP_DIR = os.path.join(BASE_DIR, "data", "forcedphot")
ATLAS_DIR = os.path.join(BASE_DIR, "data", "atlas")
LSST_DIR = os.path.join(BASE_DIR, "data", "alerts_lsst")
AHS_DIRS = (os.path.join(BASE_DIR, "data", "ahs"), os.path.join(BASE_DIR, "data", "ahs_auto"))
EVENT_TOL = 0.01      # model within 1 % of the baseline counts as out of event
MIN_BASELINE_POINTS = 10
MIN_MODEL_POINTS = 3     # scaling to the fitted model needs fewer points (the model fixes the level)
SPAN_SURVEYS = ("fp", "atlas")   # surveys that define the common time span


def _read(path: str) -> dict | None:
    if not os.path.exists(path):
        return None
    with open(path) as f:
        d = json.load(f)
    return d if d.get("jd") and "flux" in d else None


def load_series(name: str, lsst_key: str | None = None) -> list[dict]:
    """All flux series of a target: dicts with src ('fp', 'atlas', 'lsst'), filter, mjd, flux, unc."""
    out = []
    paths = [("fp", os.path.join(FP_DIR, f"{name}.json")), ("atlas", os.path.join(ATLAS_DIR, f"{name}.json"))]
    if lsst_key:
        paths.append(("lsst", os.path.join(LSST_DIR, f"{lsst_key}.json")))
    for src, path in paths:
        d = _read(path)
        if d is None:
            continue
        mjd = np.array(d["jd"], float) - 2400000.5
        flux = np.array([np.nan if v is None else v for v in d["flux"]], float)
        unc = np.array([np.nan if v is None else v for v in d["flux_unc"]], float)
        filt = np.array(d["filter"])
        for f in np.unique(filt):
            s = (filt == f) & np.isfinite(flux)
            if s.any():
                out.append({"src": src, "filter": str(f), "mjd": mjd[s], "flux": flux[s], "unc": unc[s]})
    return out


def load_fit(name: str) -> dict | None:
    """The target's fit: the paper fit if present, else the automatic one."""
    for d in AHS_DIRS:
        p = os.path.join(d, f"{name}.json")
        if os.path.exists(p):
            with open(p) as f:
                return json.load(f)
    return None


def model_at(mjd: np.ndarray, fit: dict) -> np.ndarray:
    """Fitted model (median shape) at the given times; 1 outside the model's time grid."""
    return np.interp(mjd, np.asarray(fit["mjd"], float), np.asarray(fit["shape_med"], float), left=1.0, right=1.0)


def out_of_event(mjd: np.ndarray, fit: dict | None) -> np.ndarray:
    """True where the fitted model is within EVENT_TOL of 1 (no fit: everywhere). Outside the model's time
    grid the model is taken as 1."""
    if not fit:
        return np.ones(mjd.size, dtype=bool)
    return np.abs(model_at(mjd, fit) - 1.0) <= EVENT_TOL


def common_span(series: list[dict]) -> tuple[float, float] | None:
    """Overlap of the time spans of the ZTF forced photometry and ATLAS (None if only one survey)."""
    spans = []
    for src in SPAN_SURVEYS:
        t = [s["mjd"] for s in series if s["src"] == src]
        if t:
            t = np.concatenate(t)
            spans.append((t.min(), t.max()))
    if len(spans) < 2:
        return None
    lo, hi = max(a for a, _ in spans), min(b for _, b in spans)
    return (lo, hi) if hi > lo else None


def baselines(series: list[dict], fit: dict | None, exclude: list | None = None) -> dict[tuple[str, str], dict]:
    """Baseline flux per (src, filter), with the number of points used and which restrictions applied."""
    span = common_span(series)
    out = {}
    for s in series:
        t, f = s["mjd"], s["flux"]
        manual = np.ones(t.size, dtype=bool)
        for lo, hi in exclude or []:
            manual &= ~((t >= lo) & (t <= hi))
        oot = out_of_event(t, fit)
        in_span = np.ones(t.size, dtype=bool) if span is None or s["src"] not in SPAN_SURVEYS else \
            (t >= span[0]) & (t <= span[1])
        done = False
        for how, m in (("out-of-event, common span", manual & oot & in_span),
                       ("out-of-event", manual & oot)):
            if m.sum() >= MIN_BASELINE_POINTS:
                out[(s["src"], s["filter"])] = {"flux": float(np.median(f[m])), "n": int(m.sum()), "how": how}
                done = True
                break
        if done:
            continue
        # a series observed (almost) only during the event, e.g. Rubin: scale it to the fitted model
        if fit:
            model = model_at(t, fit)
            m = manual & (model > 0.2)
            if m.sum() >= MIN_MODEL_POINTS:
                out[(s["src"], s["filter"])] = {"flux": float(np.median(f[m] / model[m])), "n": int(m.sum()),
                                                "how": "scaled to the model"}
                continue
        m = manual if manual.any() else np.ones(t.size, dtype=bool)
        out[(s["src"], s["filter"])] = {"flux": float(np.median(f[m])), "n": int(m.sum()), "how": "all points"}
    return out


def normalised(series: list[dict], base: dict[tuple[str, str], dict]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """All series divided by their baselines, concatenated: (mjd, y, dy). Series without a positive baseline
    are left out."""
    t, y, dy = [], [], []
    for s in series:
        b = base.get((s["src"], s["filter"]), {}).get("flux", np.nan)
        if not np.isfinite(b) or b <= 0:
            continue
        ok = np.isfinite(s["unc"]) & (s["unc"] > 0)
        t.append(s["mjd"][ok])
        y.append(s["flux"][ok] / b)
        dy.append(s["unc"][ok] / b)
    if not t:
        return np.array([]), np.array([]), np.array([])
    return np.concatenate(t), np.concatenate(y), np.concatenate(dy)
