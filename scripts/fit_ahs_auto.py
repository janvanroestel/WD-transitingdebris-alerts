"""
Automatic AHS fits for the website objects that have no paper fit.

All filters and surveys are treated alike: each series (survey + filter) is divided by its quiescent baseline
(normalise.py, the same normalisation the website uses), so out-of-event flux is 1, and one model
1 - 2d / (exp((t-t0)/tau_eg) + exp(-(t-t0)/tau_in)) is fitted to all points together (ingress timescale
tau_in before t0, egress tau_eg after it). The baselines depend on which points are out of event, so the fit is
done twice: with baselines from all points, then with baselines from the first fit's out-of-event points.
A grid search over t0 and the timescales is refined by least squares. A fit is kept only if
it beats a flat line clearly (delta chi2 > 4 ln N + 10), the model describes the data (reduced chi2 <= 2.5),
the dip is between 5 % and 95 % deep, its timescales are inside the fit bounds, and at least 10 points lie in the dip. Results are approximate and are flagged as such on the website.
Targets with "auto_fit_dips": 2 in data/target_overrides.json get a two-component fit instead.

Output: data/ahs_auto/<name>.json (same layout as the paper fits, with "auto": true).
Run: python scripts/fit_ahs_auto.py
"""

from __future__ import annotations

import json
import logging
import os

import numpy as np
from scipy.optimize import least_squares

import normalise as NORM
from common import BASE_DIR, load_objects, load_overrides

log = logging.getLogger("fit_ahs_auto")

FP_DIR = os.path.join(BASE_DIR, "data", "forcedphot")
ATLAS_DIR = os.path.join(BASE_DIR, "data", "atlas")
PAPER_DIR = os.path.join(BASE_DIR, "data", "ahs")
OUT_DIR = os.path.join(BASE_DIR, "data", "ahs_auto")
MIN_POINTS = 30
N_GRID = 400
MIN_DEPTH = 0.05
MIN_DIP_POINTS = 10
MAX_CHI2_RED = 2.5
MAX_DEPTH = 0.95   # total occultations are not expected for these debris dips
MIN_FLUX = 0.02    # model flux (normalised) must stay positive, with a small margin
TAU_BOUNDS = (0.2, 2000.0)


def load_series(name: str, fit: dict | None = None, exclude: list | None = None
                ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """ZTF forced photometry and ATLAS series of one object (each with >= MIN_POINTS points), divided by their
    baselines (normalise.baselines, using the out-of-event points of fit if given): (mjd, y, dy)."""
    series = [x for x in NORM.load_series(name) if x["mjd"].size >= MIN_POINTS]
    return NORM.normalised(series, NORM.baselines(series, fit, exclude))


def shape_file(t: np.ndarray, shape_fn) -> dict:
    """Model on a grid, in the layout normalise.out_of_event reads."""
    grid = np.linspace(t.min(), t.max(), N_GRID)
    return {"mjd": grid.tolist(), "shape_med": shape_fn(grid).tolist()}


def event_window(grid: np.ndarray, shape: np.ndarray) -> list[float]:
    """First and last time at which the model deviates from 1 by more than the normalisation tolerance."""
    dev = np.flatnonzero(np.abs(shape - 1.0) > NORM.EVENT_TOL)
    if dev.size == 0:
        return [float(grid[0]), float(grid[0])]
    return [float(grid[dev[0]]), float(grid[dev[-1]])]


def dip_model(t: np.ndarray, t0: float, d: float, tin: float, teg: float) -> np.ndarray:
    x = t - t0
    div = np.exp(np.clip(x / teg, -700, 700)) + np.exp(np.clip(-x / tin, -700, 700))
    return 1 - 2 * d / div


def chi2(model: np.ndarray, y: np.ndarray, dy: np.ndarray) -> float:
    return float(np.sum(((y - model) / dy) ** 2))


def fit_one(t: np.ndarray, y: np.ndarray, dy: np.ndarray) -> dict | None:
    """Best single dip by grid search followed by least squares; None if no fit beats a flat line."""
    chi0 = chi2(np.ones_like(y), y, dy)
    n = len(y)
    best = None
    for t0 in np.arange(t.min(), t.max() + 1, 10.0):
        for tin in (5.0, 20.0, 80.0, 300.0):
            for teg in (3.0, 15.0, 60.0):
                for d in (0.2, 0.5, 0.8):
                    c = chi2(dip_model(t, t0, d, tin, teg), y, dy)
                    if best is None or c < best[0]:
                        best = (c, [t0, d, tin, teg])
    if best is None:
        return None
    lo = [t.min() - 100, 0.0, 0.1, 0.1]
    hi = [t.max() + 100, 1.0, 3000.0, 3000.0]

    def resid(p: np.ndarray) -> np.ndarray:
        return (y - dip_model(t, p[0], p[1], p[2], p[3])) / dy

    fit = least_squares(resid, best[1], bounds=(lo, hi), x_scale=[10, 0.1, 10, 10])
    t0, d, tin, teg = fit.x
    c1 = chi2(dip_model(t, t0, d, tin, teg), y, dy)
    dchi = chi0 - c1
    in_dip = int(np.sum(dip_model(t, t0, d, tin, teg) < 1 - MIN_DEPTH))
    red = c1 / max(n - 4, 1)
    tau_ok = TAU_BOUNDS[0] < tin < TAU_BOUNDS[1] and TAU_BOUNDS[0] < teg < TAU_BOUNDS[1]
    accepted = (dchi > 4 * np.log(n) + 10 and d >= MIN_DEPTH and in_dip >= MIN_DIP_POINTS
                and red <= MAX_CHI2_RED and tau_ok and d <= MAX_DEPTH)
    return {"t0": float(t0), "d": float(d), "tau_in": float(tin), "tau_eg": float(teg),
            "chi2_flat": chi0, "chi2_dip": c1, "n": n, "dchi2": dchi,
            "chi2_red": c1 / max(n - 4, 1), "dip_points": in_dip, "accepted": bool(accepted)}


def export(name: str, fit: dict, t: np.ndarray) -> None:
    grid = np.linspace(t.min(), t.max(), N_GRID)
    shape = dip_model(grid, fit["t0"], fit["d"], fit["tau_in"], fit["tau_eg"])
    out = {"name": name, "auto": True, "approximate": True,
           "n_dips": 1, "n_samples": 0, "event": event_window(grid, shape),
           "fit_window": [float(t.min()), float(t.max())],
           "mjd": [round(float(x), 3) for x in grid],
           "shape_med": [round(float(x), 5) for x in shape],
           "shape_lo": [round(float(x), 5) for x in shape],
           "shape_hi": [round(float(x), 5) for x in shape],
           "dips": [{"t0": [fit["t0"]] * 3, "tau_in_d": [fit["tau_in"]] * 3, "tau_eg_d": [fit["tau_eg"]] * 3,
                     "d": [fit["d"]] * 3}],
           "chi2_red": round(fit["chi2_red"], 3), "dchi2": round(fit["dchi2"], 1),
           "dip_points": fit["dip_points"], "n_points": fit["n"]}
    os.makedirs(OUT_DIR, exist_ok=True)
    with open(os.path.join(OUT_DIR, f"{name}.json"), "w") as f:
        json.dump(out, f)


def discard(name: str) -> None:
    """Remove a previous automatic output that no longer passes the checks, so it is not published."""
    path = os.path.join(OUT_DIR, f"{name}.json")
    if os.path.exists(path):
        os.remove(path)
        log.info("%s: stale automatic fit removed", name)


def fit_target(name: str, exclude: list | None) -> tuple[dict, np.ndarray] | None:
    """Single-dip fit in two passes (baselines from all points, then from the first fit's out-of-event points).
    Returns (fit, mjd of the fitted points) or None."""
    t, y, dy = load_series(name, None, exclude)
    if len(t) < MIN_POINTS:
        return None
    fit = fit_one(t, y, dy)
    if fit is None:
        return None
    first = shape_file(t, lambda g: dip_model(g, fit["t0"], fit["d"], fit["tau_in"], fit["tau_eg"]))
    t, y, dy = load_series(name, first, exclude)
    fit = fit_one(t, y, dy)
    return None if fit is None else (fit, t)


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    objects = load_objects()
    overrides = load_overrides()
    paper = {os.path.splitext(f)[0] for f in os.listdir(PAPER_DIR)} if os.path.isdir(PAPER_DIR) else set()
    for name in objects["name"]:
        if name in paper:
            log.info("%-16s paper fit exists, skipped", name)
            continue
        ov = overrides.get(name, {})
        if ov.get("auto_fit_dips") == 2:
            main_two(name, ov.get("baseline_exclude"))
            continue
        res = fit_target(name, ov.get("baseline_exclude"))
        if res is None:
            log.info("%-16s no fit (too few points or no dip)", name)
            discard(name)
            continue
        fit, t = res
        log.info("%-16s dchi2 %8.1f  chi2_red %5.2f  t0 %.1f d %.2f tau_in %.1f tau_eg %.1f  dip_pts %d  %s",
                 name, fit["dchi2"], fit["chi2_red"], fit["t0"], fit["d"], fit["tau_in"], fit["tau_eg"],
                 fit["dip_points"], "ACCEPTED" if fit["accepted"] else "rejected")
        if fit["accepted"]:
            export(name, fit, t)
        else:
            discard(name)


def dips_model(t: np.ndarray, params: np.ndarray) -> np.ndarray:
    """Normalised shape with any number of dips, params = [(t0, d, tau_in, tau_eg), ...]."""
    s = np.ones_like(t)
    for k in range(len(params) // 4):
        t0, d, tin, teg = params[4 * k: 4 * k + 4]
        s += dip_model(t, t0, d, tin, teg) - 1   # each dip removes 2d/(...) from the baseline
    return s


def fit_two(t: np.ndarray, y: np.ndarray, dy: np.ndarray) -> tuple[np.ndarray, dict] | None:
    """Two AHS components: the best single dip is kept, a second one is searched on a grid and both are
    refined together by least squares."""
    single = fit_one(t, y, dy)
    if single is None:
        return None
    base = np.array([single["t0"], single["d"], single["tau_in"], single["tau_eg"]])
    best = None
    for t0 in np.arange(t.min(), t.max() + 1, 10.0):
        for tin in (5.0, 20.0, 80.0, 300.0):
            for teg in (3.0, 15.0, 60.0):
                for d in (0.2, 0.5, 0.8):
                    p = np.concatenate([base, [t0, d, tin, teg]])
                    c = chi2(dips_model(t, p), y, dy)
                    if best is None or c < best[0]:
                        best = (c, p)
    lo = np.array([t.min() - 100, 0.0, 0.1, 0.1] * 2)
    hi = np.array([t.max() + 100, 1.0, 3000.0, 3000.0] * 2)
    grid = np.linspace(t.min(), t.max(), 400)

    def resid(p: np.ndarray) -> np.ndarray:
        # the two dips may overlap; a strong penalty keeps the model above MIN_FLUX (no negative flux)
        pen = 1e5 * np.maximum(0.0, MIN_FLUX - dips_model(grid, p))
        return np.concatenate([(y - dips_model(t, p)) / dy, pen])

    fit = least_squares(resid, best[1], bounds=(lo, hi), x_scale=[10, 0.1, 10, 10] * 2)
    # the penalty aims at MIN_FLUX; the fit is accepted while the model stays clearly positive
    if not fit.success or dips_model(grid, fit.x).min() < 0.01:
        log.warning("two-component fit rejected: optimiser success %s, minimum model flux %.3f",
                    fit.success, dips_model(grid, fit.x).min())
        return None
    n = len(y)
    chi_flat = chi2(np.ones_like(y), y, dy)
    chi_two = chi2(dips_model(t, fit.x), y, dy)
    stats = {"chi2_flat": chi_flat, "chi2_dip": chi_two, "n": n, "dchi2": chi_flat - chi_two,
             "chi2_red": chi_two / max(n - 8, 1), "dip_points": int(np.sum(dips_model(t, fit.x) < 1 - MIN_DEPTH))}
    return fit.x, stats


def export_two(name: str, params: np.ndarray, stats: dict, t: np.ndarray) -> None:
    """Website file for a two-component fit (same layout as the single-dip automatic fits)."""
    grid = np.linspace(t.min(), t.max(), N_GRID)
    shape = dips_model(grid, params)
    dips = []
    for k in range(len(params) // 4):
        t0, d, tin, teg = params[4 * k: 4 * k + 4]
        dips.append({"t0": [float(t0)] * 3, "tau_in_d": [float(tin)] * 3, "tau_eg_d": [float(teg)] * 3,
                     "d": [float(d)] * 3})
    out = {"name": name, "auto": True, "approximate": True, "n_dips": len(dips), "n_samples": 0,
           "event": event_window(grid, shape), "fit_window": [float(t.min()), float(t.max())],
           "mjd": [round(float(x), 3) for x in grid],
           "shape_med": [round(float(x), 5) for x in shape],
           "shape_lo": [round(float(x), 5) for x in shape],
           "shape_hi": [round(float(x), 5) for x in shape],
           "dips": dips, "chi2_red": round(stats["chi2_red"], 3), "dchi2": round(stats["dchi2"], 1),
           "dip_points": stats["dip_points"], "n_points": stats["n"]}
    os.makedirs(OUT_DIR, exist_ok=True)
    with open(os.path.join(OUT_DIR, f"{name}.json"), "w") as f:
        json.dump(out, f)


def main_two(name: str, exclude: list | None = None) -> None:
    """Two-component automatic fit for one object (targets with "auto_fit_dips": 2), in two passes like
    fit_target."""
    t, y, dy = load_series(name, None, exclude)
    res = fit_two(t, y, dy)
    if res is not None:
        first = shape_file(t, lambda g: dips_model(g, res[0]))
        t, y, dy = load_series(name, first, exclude)
        res = fit_two(t, y, dy)
    if res is None:
        discard(name)
        log.info("%s: no valid two-component fit; any earlier output removed", name)
        return
    params, stats = res
    log.info("%-16s two-dip: dchi2 %.1f chi2_red %.2f dip_points %d", name, stats["dchi2"], stats["chi2_red"],
             stats["dip_points"])
    for k in range(len(params) // 4):
        t0, d, tin, teg = params[4 * k: 4 * k + 4]
        log.info("  dip %d: t0 %.1f d %.3f tau_in %.1f tau_eg %.1f", k + 1, t0, d, tin, teg)
    export_two(name, params, stats, t)


if __name__ == "__main__":
    main()
