"""
Generate docs/index.html with interactive Plotly light curves.
Data is embedded as JSON; plots are built client-side with Plotly.js
to support toggling between flux/mag and normalized/raw views.
"""

from __future__ import annotations

import os
import json
import datetime
from datetime import timedelta
from urllib.parse import quote
import pandas as pd

import normalise as NORM
from common import load_overrides

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FP_DIR = os.path.join(BASE_DIR, "data", "forcedphot")
ALERTS_DIR = os.path.join(BASE_DIR, "data", "alerts")
ATLAS_DIR = os.path.join(BASE_DIR, "data", "atlas")
LSST_DIR = os.path.join(BASE_DIR, "data", "alerts_lsst")  # Vera Rubin (LSST) light curves from BOOM
AHS_DIR = os.path.join(BASE_DIR, "data", "ahs")          # paper fits
AHS_AUTO_DIR = os.path.join(BASE_DIR, "data", "ahs_auto")  # automatic approximate fits
OBJECT_GROUPS = [
    ("new", "van Roestel et al. 2026", os.path.join(BASE_DIR, "objects_new.csv")),
    ("known", "Other debris systems", os.path.join(BASE_DIR, "objects_known.csv")),
    ("candidates", "Candidates (van Roestel et al. in prep.)", os.path.join(BASE_DIR, "objects_candidates.csv")),
]
OUTPUT_DIR = os.path.join(BASE_DIR, "docs")


def load_json(path):
    if not os.path.exists(path):
        return None
    with open(path) as f:
        return json.load(f)


def slim_data(data):
    """Keep mjd, mag, mag_unc, filter (and flux, flux_unc when stored). Convert JD to MJD."""
    if not data or not data.get("jd"):
        return data
    out = {
        "mjd": [round(j - 2400000.5, 7) for j in data["jd"]],
        "mag": data["mag"],
        "mag_unc": data["mag_unc"],
        "filter": data["filter"],
    }
    if "flux" in data:
        out["flux"] = data["flux"]
        out["flux_unc"] = data["flux_unc"]
    return out


def slim_atlas(data):
    """ATLAS nightly total flux: mjd, mag (null where flux <= 0), flux in site units, per band."""
    if not data or not data.get("jd"):
        return None
    cal = (data.get("reference") or {}).get("calibration") or {}
    return {
        "mjd": [round(j - 2400000.5, 7) for j in data["jd"]],
        "mag": data["mag"],
        "mag_unc": data["mag_unc"],
        "filter": data["filter"],
        "flux": data["flux"],
        "flux_unc": data["flux_unc"],
        # reference-flux error per filter, in site flux units (10^(-0.4 * 23.9) per uJy)
        "sys": {f"ATLAS_{b}": c["err_uJy"] * 10 ** (-0.4 * 23.9) for b, c in cal.items()},
    }


def ahs_fit_html(ahs: dict) -> str:
    """Collapsible table of the model fit: the paper's AHS fit (median and 68 % interval), or an automatic
    one-dip fit flagged as approximate."""
    if ahs.get("auto"):
        rows = "".join(
            f'<tr><td>{k}</td><td>{dp["t0"][0]:.1f}</td><td>{dp["tau_in_d"][0]:.1f}</td>'
            f'<td>{dp["tau_eg_d"][0]:.1f}</td><td>{100 * dp["d"][0]:.0f} %</td></tr>'
            for k, dp in enumerate(ahs["dips"], 1))
        n = ahs["n_dips"]
        title = "one-dip" if n == 1 else f"{n}-dip (two AHS components)" if n == 2 else f"{n}-dip"
        return (
            f'<details class="ahs-fit"><summary>Model: automatic {title} fit (approximate, not reviewed)</summary>'
            '<table><tr><th>dip</th><th>t0 (MJD)</th><th>&tau;<sub>in</sub> (d)</th><th>&tau;<sub>eg</sub> (d)</th>'
            '<th>depth (d)</th></tr>' + rows + '</table>'
            f'<p class="ahs-note">Fitted to all filters together, each normalised to its own median. '
            f'&chi;<sup>2</sup>/N = {ahs["chi2_red"]:.2f}, &Delta;&chi;<sup>2</sup> = {ahs["dchi2"]:.0f} against a flat '
            f'line, {ahs["dip_points"]} points in the dips. Only the dips listed are modelled; '
            f'depth = d is the fractional drop at t0.</p></details>'
        )
    rows = []
    for k, dp in enumerate(ahs["dips"], 1):
        def fmt(v: list, nd: int) -> str:
            return f"{v[0]:.{nd}f} [{v[1]:.{nd}f}, {v[2]:.{nd}f}]"
        depth = 100 * (1 - min(ahs["shape_med"]))
        rows.append(
            f"<tr><td>{k}</td><td>{fmt(dp['t0'], 1)}</td>"
            f"<td>{fmt(dp['tau_in_d'], 1)}</td><td>{fmt(dp['tau_eg_d'], 1)}</td>"
            f"<td>{depth:.0f} %</td></tr>"
        )
    return (
        '<details class="ahs-fit"><summary>AHS fit (van Roestel et al. 2026): model in the plot, parameters below</summary>'
        '<table><tr><th>dip</th><th>t0 (MJD)</th><th>&tau;<sub>in</sub> (d)</th><th>&tau;<sub>eg</sub> (d)</th>'
        '<th>depth</th></tr>' + "".join(rows) + '</table>'
        '<p class="ahs-note">Median and 68&nbsp;% interval over the posterior samples. Depth is the minimum of the '
        'median model. The model is drawn at each series\' out-of-event flux level.</p></details>'
    )


STATUS_PATH = os.path.join(BASE_DIR, "data", "update_status.json")
STALE_HOURS = 48  # the daily job runs at 06:00 UTC; GitHub may delay scheduled runs by several hours
STATUS_SOURCES = [  # (key in update_status.json, label, queried automatically)
    ("ztf_alerts", "ZTF alerts (BOOM)", True),
    ("rubin_alerts", "Rubin alerts (BOOM)", True),
    ("atlas", "ATLAS", True),
    ("ztf_fps", "ZTF forced photometry", False),
]


def mjd_to_date(mjd: float | None) -> str:
    if mjd is None:
        return "none"
    return (datetime.datetime(1858, 11, 17) + timedelta(days=float(mjd))).strftime("%Y-%m-%d")


def status_html(built_utc: str) -> str:
    """Status bar: when the site was built and each source last updated. Ages and the stale (red) state are
    computed in the visitor's browser, so a page that is no longer rebuilt still shows that it is stale."""
    status = load_json(STATUS_PATH) or {}
    items = [f'<span class="st-item">Site built <span class="st-age" data-ts="{built_utc}" '
             f'data-max-h="{STALE_HOURS}">{built_utc}</span></span>']
    for key, label, auto in STATUS_SOURCES:
        e = status.get(key, {})
        newest = f"newest point {mjd_to_date(e.get('newest_epoch_mjd'))}"
        if not auto:
            items.append(f'<span class="st-item">{label}: {newest} (updated manually)</span>')
        elif e.get("last_success_utc"):
            ts = e["last_success_utc"]
            items.append(f'<span class="st-item">{label}: queried <span class="st-age" data-ts="{ts}" '
                         f'data-max-h="{STALE_HOURS}">{ts}</span>, {newest}</span>')
        else:
            items.append(f'<span class="st-item st-stale">{label}: no successful query recorded</span>')
    return '<div class="status-bar" id="status-bar">' + " &middot; ".join(items) + "</div>"


def norm_factors(name: str, lsst_key: str, fit: dict | None, override: dict) -> dict[str, float]:
    """Baseline flux per series ("src|filter") from normalise.py, the same normalisation as the fits."""
    series = NORM.load_series(name, lsst_key=lsst_key)
    base = NORM.baselines(series, fit, override.get("baseline_exclude"))
    return {f"{src}|{filt}": b["flux"] for (src, filt), b in base.items() if b["flux"] > 0}


def main():
    overrides = load_overrides()
    all_data = []
    plot_idx = 0
    for group_id, group_label, csv_path in OBJECT_GROUPS:
        if not os.path.exists(csv_path) or os.path.getsize(csv_path) == 0:
            continue
        objects = pd.read_csv(csv_path, header=None, comment="%",
                              names=["name", "ztf_id", "ra_sex", "dec_sex", "mag"],
                              usecols=[0, 1, 2, 3, 4])
        objects = objects.dropna(subset=["name"])

        for _, obj in objects.iterrows():
            name = obj["name"]
            ztf_id = obj["ztf_id"]

            fp = load_json(os.path.join(FP_DIR, f"{name}.json"))
            alert_key = ztf_id if (ztf_id and ztf_id != "-") else name
            alerts = load_json(os.path.join(ALERTS_DIR, f"{alert_key}.json"))
            atlas = load_json(os.path.join(ATLAS_DIR, f"{name}.json"))
            lsst_raw = load_json(os.path.join(LSST_DIR, f"{alert_key}.json"))
            lsst = slim_data(lsst_raw)
            ahs = load_json(os.path.join(AHS_DIR, f"{name}.json"))
            if ahs is None:
                ahs = load_json(os.path.join(AHS_AUTO_DIR, f"{name}.json"))

            norm = norm_factors(name, alert_key, ahs, overrides.get(name, {}))
            fp = slim_data(fp)
            alerts = slim_data(alerts)
            atlas = slim_atlas(atlas)

            fp_last_jd = max(fp["mjd"]) if fp and fp.get("mjd") else None
            # alert epochs for the summary: ZTF alert detections plus Rubin alert detections (MJD)
            alert_mjd = list(alerts["mjd"]) if alerts and alerts.get("mjd") else []
            alert_mjd += list(lsst_raw.get("alert_mjd", [])) if lsst_raw else []
            alert_last_jd = max(alert_mjd) if alert_mjd else None

            all_data.append({
                "name": name,
                "ztf_id": ztf_id,
                "ra_sex": obj["ra_sex"],
                "dec_sex": obj["dec_sex"],
                "group": group_id,
                "fp": fp,
                "alerts": alerts,
                "atlas": atlas,
                "lsst": lsst,
                "ahs": ahs,
                "norm": norm,
                "fp_last_jd": fp_last_jd,
                "alert_mjd": alert_mjd,
                "alert_last_jd": alert_last_jd,
            })
            plot_idx += 1

    # Collect which groups actually have data
    groups_with_data = []
    for group_id, group_label, _ in OBJECT_GROUPS:
        if any(d["group"] == group_id for d in all_data):
            groups_with_data.append((group_id, group_label))

    now = datetime.datetime.utcnow().strftime("%Y-%m-%d %H:%M UTC")
    status_bar = status_html(datetime.datetime.utcnow().strftime("%Y-%m-%dT%H:%M:%SZ"))
    now_mjd = (datetime.datetime.utcnow() - datetime.datetime(1858, 11, 17)).days \
              + (datetime.datetime.utcnow() - datetime.datetime.utcnow().replace(
                  hour=0, minute=0, second=0, microsecond=0)).total_seconds() / 86400
    cutoff_mjd = now_mjd - 14  # two weeks

    # Build recent alerts summary
    recent_alerts = []
    for i, obj in enumerate(all_data):
        if not obj.get("alert_mjd"):
            continue
        recent_mjds = [m for m in obj["alert_mjd"] if m >= cutoff_mjd]
        if not recent_mjds:
            continue
        last_mjd = max(obj["alert_mjd"])
        days_ago = now_mjd - last_mjd
        if days_ago < 1:
            time_str = f"{days_ago * 24:.0f}h ago"
        else:
            time_str = f"{days_ago:.1f}d ago"
        recent_alerts.append((obj["name"], len(recent_mjds), time_str, days_ago,
                              i, obj["group"]))

    recent_alerts.sort(key=lambda x: x[3])  # most recent first

    if recent_alerts:
        rows = "".join(
            f'<tr><td><a href="#" class="alert-link" data-plot="{idx}" '
            f'data-group="{group}">{name}</a></td>'
            f"<td>{count}</td><td>{time}</td></tr>"
            for name, count, time, _, idx, group in recent_alerts
        )
        recent_html = f"""<div class="recent-alerts">
        <h3>Alerts in the last 2 weeks</h3>
        <table><tr><th>Object</th><th># alerts</th><th>Last alert</th></tr>{rows}</table>
        </div>"""
    else:
        recent_html = '<div class="recent-alerts"><h3>No alerts in the last 2 weeks</h3></div>'

    # Build plot container divs with group attribute; SIMBAD link and
    # last-updated dates live as real HTML above each plot so links work.
    plot_divs = []
    for i, obj in enumerate(all_data):
        coord = f"{obj['ra_sex']} {obj['dec_sex']}"
        simbad_url = (
            "https://simbad.cds.unistra.fr/simbad/sim-coo?"
            f"Coord={quote(coord)}&Radius=5&Radius.unit=arcsec"
        )
        subtitle_parts = []
        mjd_epoch = datetime.datetime(1858, 11, 17)
        if obj.get("fp_last_jd") is not None:
            fp_date = (mjd_epoch + timedelta(days=obj["fp_last_jd"])).strftime("%Y-%m-%d")
            subtitle_parts.append(f"Last FP: {fp_date}")
        if obj.get("alert_last_jd") is not None:
            al_date = (mjd_epoch + timedelta(days=obj["alert_last_jd"])).strftime("%Y-%m-%d")
            subtitle_parts.append(f"Last alert: {al_date}")
        subtitle = " | ".join(subtitle_parts)
        plot_divs.append(
            f'<div class="plot-container" data-group="{obj["group"]}" '
            f'data-plot-idx="{i}" style="min-height:380px">'
            f'<div class="plot-title">'
            f'<a href="{simbad_url}" target="_blank" rel="noopener">{obj["name"]}</a>'
            f'{f" <span>{subtitle}</span>" if subtitle else ""}'
            f'</div>'
            f'<div id="plot-{i}"></div>'
            f'{ahs_fit_html(obj["ahs"]) if obj.get("ahs") else ""}'
            f'</div>'
        )

    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>White Dwarf Debris Monitor</title>
    <script src="https://cdn.plot.ly/plotly-2.35.2.min.js"></script>
    <style>
        :root {{
            --bg: #fafafa;
            --fg: #333;
            --fg2: #555;
            --fg3: #666;
            --fg4: #888;
            --fg5: #999;
            --border: #ddd;
            --border2: #ccc;
            --card-bg: #ffffff;
            --card-shadow: 0 1px 3px rgba(0,0,0,0.1);
            --active-bg: #333;
            --active-fg: #ffffff;
            --link: #333;
            --highlight: #ffe97a;
        }}
        html[data-theme="dark"] {{
            --bg: #15181c;
            --fg: #e6e6e6;
            --fg2: #c8c8c8;
            --fg3: #a8a8a8;
            --fg4: #888;
            --fg5: #666;
            --border: #2a2f35;
            --border2: #3a4049;
            --card-bg: #1e2227;
            --card-shadow: 0 1px 3px rgba(0,0,0,0.5);
            --active-bg: #e6e6e6;
            --active-fg: #15181c;
            --link: #88b8ff;
            --highlight: #554a1f;
        }}
        body {{
            font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
            max-width: 1200px;
            margin: 0 auto;
            padding: 20px;
            background: var(--bg);
            color: var(--fg);
            transition: background 0.2s, color 0.2s;
        }}
        h1 {{
            border-bottom: 2px solid var(--fg);
            padding-bottom: 10px;
        }}
        .subtitle {{
            color: var(--fg3);
            margin-top: -10px;
            margin-bottom: 30px;
        }}
        .subtitle a {{ color: var(--link); }}
        .controls {{
            display: flex;
            gap: 16px;
            align-items: center;
            margin-bottom: 24px;
            flex-wrap: wrap;
        }}
        .toggle-group {{
            display: flex;
            border: 1px solid var(--border2);
            border-radius: 6px;
            overflow: hidden;
        }}
        .toggle-btn {{
            padding: 6px 14px;
            border: none;
            background: var(--card-bg);
            cursor: pointer;
            font-size: 14px;
            color: var(--fg2);
            transition: background 0.15s, color 0.15s;
        }}
        .toggle-btn.active {{
            background: var(--active-bg);
            color: var(--active-fg);
        }}
        .toggle-btn:not(:last-child) {{
            border-right: 1px solid var(--border2);
        }}
        .tab-bar {{
            display: flex;
            gap: 0;
            margin-bottom: 24px;
            border-bottom: 2px solid var(--border);
        }}
        .tab-btn {{
            padding: 8px 20px;
            border: none;
            background: none;
            cursor: pointer;
            font-size: 15px;
            font-weight: 500;
            color: var(--fg4);
            border-bottom: 2px solid transparent;
            margin-bottom: -2px;
            transition: color 0.15s, border-color 0.15s;
        }}
        .tab-btn.active {{
            color: var(--fg);
            border-bottom-color: var(--fg);
        }}
        .plot-container {{
            background: var(--card-bg);
            border-radius: 8px;
            padding: 10px;
            margin-bottom: 30px;
            box-shadow: var(--card-shadow);
            transition: box-shadow 0.3s, outline-color 0.3s;
            outline: 2px solid transparent;
        }}
        .plot-container.highlighted {{
            outline-color: var(--highlight);
            box-shadow: 0 0 0 6px var(--highlight);
        }}
        .plot-title {{
            padding: 4px 10px 0 10px;
            font-size: 16px;
            font-weight: 600;
            color: var(--fg);
        }}
        .plot-title a {{
            color: var(--fg);
            text-decoration: underline;
        }}
        .plot-title a:hover {{
            color: var(--link);
        }}
        .plot-title span {{
            font-size: 12px;
            font-weight: 400;
            color: var(--fg4);
            margin-left: 10px;
        }}
        .status-bar {{
            font-size: 12px;
            color: var(--fg3);
            margin: -4px 0 10px;
            line-height: 1.6;
        }}
        .status-bar .st-item {{ white-space: nowrap; }}
        .status-bar .st-stale, .status-bar .st-stale .st-age {{ color: #d62728; font-weight: 600; }}
        .recent-alerts {{
            margin-bottom: 24px;
        }}
        .recent-alerts h3 {{
            margin: 0 0 8px 0;
            font-size: 15px;
        }}
        .recent-alerts table {{
            border-collapse: collapse;
            font-size: 14px;
        }}
        .recent-alerts th, .recent-alerts td {{
            padding: 4px 16px 4px 0;
            text-align: left;
        }}
        .recent-alerts th {{
            color: var(--fg4);
            font-weight: 500;
        }}
        .alert-link {{
            color: var(--link);
            text-decoration: underline;
        }}
        .footer {{
            text-align: center;
            color: var(--fg5);
            margin-top: 40px;
            padding-top: 20px;
            border-top: 1px solid var(--border);
        }}
        .theme-btn {{
            margin-left: auto;
            padding: 6px 12px;
            border: 1px solid var(--border2);
            border-radius: 6px;
            background: var(--card-bg);
            color: var(--fg2);
            cursor: pointer;
            font-size: 14px;
        }}
        @media (max-width: 720px) {{
            body {{ padding: 12px; }}
            h1 {{ font-size: 22px; }}
            .controls {{ gap: 8px; }}
            .toggle-btn {{ padding: 6px 10px; font-size: 13px; }}
            .tab-btn {{ padding: 8px 12px; font-size: 14px; }}
            .recent-alerts th, .recent-alerts td {{ padding: 4px 8px 4px 0; font-size: 13px; }}
            .plot-container {{ padding: 4px; margin-bottom: 18px; }}
            .theme-btn {{ margin-left: 0; }}
        }}
    </style>
</head>
<body>
    <h1>White Dwarf Debris Monitor</h1>
    <p class="subtitle">ZTF and Rubin (LSST) forced photometry and alert light curves for white dwarfs with transiting debris.</p>
    {status_bar}
    
    <p class="subtitle">Notes:
    <ul style="margin:4px 0 4px 20px; text-align:left; display:inline-block;">
    <li>If you use this page, please cite van Roestel et al. 2026.</li>
    <li>ZTF forced photometry is updated manually once every few months. The forced photometry does not correct for proper motion which can result in long term trends in the lightcurve.</li>
    <li>This page is inspired by <a href="https://zvanderbosch.github.io/debris_monitoring/">zvanderbosch.github.io/debris_monitoring</a>.</li>
    </ul>
    </p>

    {recent_html}

    <div class="tab-bar" id="group-tabs">
        {"".join(f'<button class="tab-btn{" active" if i == 0 else ""}" data-group="{gid}">{glabel}</button>' for i, (gid, glabel) in enumerate(groups_with_data))}
    </div>

    <div class="controls">
        <div class="toggle-group" id="mode-toggle">
            <button class="toggle-btn active" data-mode="norm_flux">Normalised Flux</button>
            <button class="toggle-btn" data-mode="flux">Flux</button>
            <button class="toggle-btn" data-mode="norm_mag">Normalised Mag</button>
            <button class="toggle-btn" data-mode="mag">Magnitude</button>
        </div>
        <div class="toggle-group" id="snr-toggle">
            <button class="toggle-btn" data-snr="true">Remove low SNR</button>
            <button class="toggle-btn" data-snr="false">Show all</button>
        </div>
        <div class="toggle-group" id="bin-toggle">
            <button class="toggle-btn active" data-bin="0">All points</button>
            <button class="toggle-btn" data-bin="1">1 d</button>
            <button class="toggle-btn" data-bin="3">3 d</button>
            <button class="toggle-btn" data-bin="7">7 d</button>
            <button class="toggle-btn" data-bin="14">14 d</button>
        </div>
        <button class="theme-btn" id="theme-btn" aria-label="Toggle dark mode">Dark</button>
    </div>

    {"".join(plot_divs)}

    <div class="footer">
        Data from the Zwicky Transient Facility (ZTF), ATLAS and the Vera C. Rubin Observatory (LSST), via Babamul. Circles: ZTF forced photometry.
        Crosses: ZTF alerts. Diamonds: ATLAS nightly total flux (difference photometry + reference flux, calibrated against simultaneous ZTF forced photometry where possible).
        Squares: Vera C. Rubin (LSST) alerts and forced photometry, total flux.
        Binning: weighted means per filter in bins of 1, 3, 7 or 14 days; ATLAS is always at least nightly.
    </div>

<script>
const DATA = {json.dumps(all_data)};

const FILTER_COLORS = {{"ZTF_g": "#2ca02c", "ZTF_r": "#d62728", "ZTF_i": "#ff7f0e",
                        "ATLAS_c": "#17becf", "ATLAS_o": "#8c564b",
                        "LSST_u": "#7b3294", "LSST_g": "#2b83ba", "LSST_r": "#1a9641",
                        "LSST_i": "#fdae61", "LSST_z": "#d7191c", "LSST_y": "#5e4fa2"}};
const FILTER_LABELS = {{"ZTF_g": "g", "ZTF_r": "r", "ZTF_i": "i", "ATLAS_c": "c", "ATLAS_o": "o",
                       "LSST_u": "u", "LSST_g": "g", "LSST_r": "r", "LSST_i": "i", "LSST_z": "z", "LSST_y": "y"}};
const FILTERS = ["ZTF_g", "ZTF_r", "ZTF_i", "ATLAS_c", "ATLAS_o", "LSST_u", "LSST_g", "LSST_r", "LSST_i", "LSST_z", "LSST_y"];

let currentMode = "norm_flux";
let filterSNR = false;
let binDays = 0;   // 0: all points (ATLAS: nightly)
const BIN_CHOICES = [0, 1, 3, 7, 14];
let currentGroup = "{groups_with_data[0][0] if groups_with_data else "new"}";

function hexToRgba(hex, a) {{
    const n = parseInt(hex.slice(1), 16);
    return "rgba(" + ((n >> 16) & 255) + "," + ((n >> 8) & 255) + "," + (n & 255) + "," + a + ")";
}}

function median(arr) {{
    if (arr.length === 0) return 1;
    const sorted = arr.slice().sort((a, b) => a - b);
    const mid = Math.floor(sorted.length / 2);
    return sorted.length % 2 ? sorted[mid] : (sorted[mid - 1] + sorted[mid]) / 2;
}}

function mjdToDateStr(mjd) {{
    const ms = (mjd - 40587) * 86400000;
    return new Date(ms).toISOString().slice(0, 10);
}}

// Precompute flux, flux_unc, date arrays for each data source
const LN10x04 = 0.4 * Math.LN10;
function enrichSource(src) {{
    if (!src || !src.mjd || src.mjd.length === 0 || src._enriched) return;
    if (!src.flux) {{
        src.flux = src.mag.map(m => Math.pow(10, -0.4 * m));
        src.flux_unc = src.mag.map((m, i) => LN10x04 * src.flux[i] * src.mag_unc[i]);
    }}
    src.date = src.mjd.map(mjdToDateStr);
    src._enriched = true;
}}
DATA.forEach(d => {{ enrichSource(d.fp); enrichSource(d.alerts); enrichSource(d.atlas); enrichSource(d.lsst); }});

// Weighted means per filter in bins of `days` days, in flux space (inverse-variance weights); magnitudes follow
// from flux. For bins longer than a night the error is the larger of the formal error and the standard error from
// the scatter. A reference error shared by all epochs (src.sys, ATLAS) is removed before and added back after.
// Cached on the source object, so toggling is cheap after the first render.
function binSource(src, days) {{
    if (!days || !src || !src.mjd || src.mjd.length === 0) return src;
    src._binned = src._binned || {{}};
    if (src._binned[days]) return src._binned[days];
    const groups = {{}};
    for (let i = 0; i < src.mjd.length; i++) {{
        // Observing night: boundary at 16:00 UT (daytime at Palomar and Haleakala)
        const key = src.filter[i] + "|" + Math.floor((src.mjd[i] - 2 / 3) / days);
        (groups[key] = groups[key] || []).push(i);
    }}
    const out = {{mjd: [], flux: [], flux_unc: [], mag: [], mag_unc: [], filter: [], date: []}};
    for (const key of Object.keys(groups)) {{
        const filt = key.split("|")[0];
        const sys = (src.sys && src.sys[filt]) || 0;
        const used = [];
        let sw = 0, swf = 0, mjdSum = 0;
        for (const i of groups[key]) {{
            const w = 1 / Math.max(src.flux_unc[i] ** 2 - sys ** 2, (1e-3 * src.flux_unc[i]) ** 2);
            if (!isFinite(w)) continue;
            sw += w; swf += w * src.flux[i]; mjdSum += src.mjd[i]; used.push(i);
        }}
        if (sw === 0) continue;
        const n = used.length;
        const f = swf / sw, mjd = mjdSum / n;
        let err = Math.sqrt(1 / sw);
        if (days > 1 && n > 1) {{
            const avg = used.reduce((a, i) => a + src.flux[i], 0) / n;
            const ss = used.reduce((a, i) => a + (src.flux[i] - avg) ** 2, 0);
            err = Math.max(err, Math.sqrt(ss / (n - 1) / n));
        }}
        const fu = Math.hypot(err, sys);
        out.mjd.push(mjd);
        out.flux.push(f);
        out.flux_unc.push(fu);
        out.mag.push(f > 0 ? -2.5 * Math.log10(f) : null);
        out.mag_unc.push(f > 0 ? 1.0857 * fu / f : null);
        out.filter.push(filt);
        out.date.push(mjdToDateStr(mjd));
    }}
    src._binned[days] = out;
    return out;
}}

function getTraces(objData, mode) {{
    const traces = [];

    // Compute per-filter medians from forced photometry (used for normalization)
    const fpFluxMedians = {{}};
    const fpMagMedians = {{}};
    if (objData.fp && objData.fp.mjd) {{
        for (const filt of FILTERS) {{
            const fluxVals = [];
            const magVals = [];
            for (let i = 0; i < objData.fp.filter.length; i++) {{
                if (objData.fp.filter[i] === filt) {{
                    fluxVals.push(objData.fp.flux[i]);
                    if (objData.fp.mag[i] !== null) magVals.push(objData.fp.mag[i]);
                }}
            }}
            // Only filters with forced photometry get a reference median; others fall back to their own
            if (fluxVals.length > 0) {{
                fpFluxMedians[filt] = median(fluxVals);
                fpMagMedians[filt] = median(magVals);
            }}
        }}
    }}

    // Quiescent baseline flux per series (normalise.py): out-of-event median over the common ZTF/ATLAS span.
    // Alerts have no flux; they use the forced-photometry baseline of their filter.
    function baseFlux(key, filt) {{
        const n = objData.norm || {{}};
        const b = n[(key === "alerts" ? "fp" : key) + "|" + filt];
        return (b && b > 0) ? b : null;
    }}

    function addTraces(src, srcLabel, symbol, size, key) {{
        if (!src || !src.mjd || src.mjd.length === 0) return;
        const magMode = mode === "mag" || mode === "norm_mag";
        for (const filt of FILTERS) {{
            // Every point of this series and filter. Thresholds and normalisation baselines use this set,
            // so they do not depend on the view (mode) or on which points a display filter removes.
            const all = [];
            for (let i = 0; i < src.filter.length; i++) {{
                if (src.filter[i] === filt) all.push(i);
            }}
            if (all.length === 0) continue;

            // Low-SNR cut: drop points whose flux uncertainty exceeds 20 % of the median flux of the series.
            let idx = all;
            if (filterSNR) {{
                const typFlux = median(all.map(i => src.flux[i]));
                idx = idx.filter(i => src.flux_unc[i] <= 0.2 * typFlux);
            }}
            // Magnitude views skip points without a magnitude (non-positive flux)
            if (magMode) idx = idx.filter(i => src.mag[i] !== null);
            if (idx.length === 0) continue;

            const x = idx.map(i => src.mjd[i]);
            const dates = idx.map(i => src.date[i]);
            let y, err, hoverTpl;

            if (mode === "mag") {{
                y = idx.map(i => src.mag[i]);
                err = idx.map(i => src.mag_unc[i]);
                hoverTpl = "%{{customdata}}<br>mag=%{{y:.2f}} \u00b1 %{{error_y.array:.2f}}<extra></extra>";
            }} else if (mode === "norm_mag") {{
                const B = baseFlux(key, filt);
                const med = B ? -2.5 * Math.log10(B)
                    : (fpMagMedians[filt] || median(all.filter(i => src.mag[i] !== null).map(i => src.mag[i])));
                y = idx.map(i => src.mag[i] - med);
                err = idx.map(i => src.mag_unc[i]);
                hoverTpl = "%{{customdata}}<br>\u0394mag=%{{y:.3f}} \u00b1 %{{error_y.array:.3f}}<extra></extra>";
            }} else if (mode === "flux") {{
                y = idx.map(i => src.flux[i]);
                err = idx.map(i => src.flux_unc[i]);
                hoverTpl = "%{{customdata}}<br>flux=%{{y:.4e}} \u00b1 %{{error_y.array:.2e}}<extra></extra>";
            }} else {{
                // norm_flux
                const med = baseFlux(key, filt) || fpFluxMedians[filt] || median(all.map(i => src.flux[i]));
                y = idx.map(i => src.flux[i] / med);
                err = idx.map(i => src.flux_unc[i] / med);
                hoverTpl = "%{{customdata}}<br>norm flux=%{{y:.3f}} \u00b1 %{{error_y.array:.3f}}<extra></extra>";
            }}

            traces.push({{
                x: x,
                y: y,
                error_y: {{type: "data", array: err, visible: true, thickness: 1, width: 0}},
                mode: "markers",
                marker: {{size: size, color: FILTER_COLORS[filt], symbol: symbol}},
                name: srcLabel + " (" + FILTER_LABELS[filt] + ")",
                customdata: dates,
                hovertemplate: hoverTpl,
                type: "scatter",
            }});
        }}
    }}

    // Normalisation medians always come from the unbinned forced photometry, so toggling bins does not rescale
    const fpShown = binSource(objData.fp, binDays);
    const alertsShown = binSource(objData.alerts, binDays);
    // ATLAS is already nightly in the data
    const atlasShown = binSource(objData.atlas, binDays > 1 ? binDays : 0);
    addTraces(fpShown, "Forced phot", "circle", 3, "fp");
    addTraces(alertsShown, "Alerts", "x", 7, "alerts");
    addTraces(atlasShown, "ATLAS", "diamond", 5, "atlas");
    addTraces(binSource(objData.lsst, binDays), "Rubin", "square", 5, "lsst");

    // AHS model of the paper: median curve with a 68 % band, drawn per series at its out-of-event flux level,
    // then transformed exactly like the data of the current view
    // One model for the object (all filters assumed to behave alike). The shape is in normalised units;
    // the flux and magnitude views use one baseline for the whole object: the median flux of all points.
    function allFluxOf(o) {{
        const v = [];
        for (const src of [o.fp, o.atlas, o.lsst]) {{
            if (src && src.flux) {{
                for (const f of src.flux) v.push(f);
            }}
        }}
        return v;
    }}

    function addModel() {{
        const ahs = objData.ahs;
        if (!ahs) return;
        // The shape is 1 outside the event. Out-of-event flux of every series, and the normalisation the data use
        // (median per filter), give the level the shape must be scaled to in each view.
        const oot = [];
        const ratios = [];
        for (const src of [objData.fp, objData.atlas, objData.lsst]) {{
            if (!src || !src.flux) continue;
            for (const filt of FILTERS) {{
                const all = [];
                const outs = [];
                for (let i = 0; i < src.filter.length; i++) {{
                    if (src.filter[i] !== filt) continue;
                    all.push(src.flux[i]);
                    if (src.mjd[i] < ahs.event[0] || src.mjd[i] > ahs.event[1]) outs.push(src.flux[i]);
                }}
                if (all.length === 0) continue;
                for (const f of outs) oot.push(f);
                const norm = fpFluxMedians[filt] || median(all);
                if (outs.length >= 3 && norm > 0) ratios.push(median(outs) / norm);
            }}
        }}
        // normalised views: data and fit use the same quiescent baselines (normalise.py), so the shape is drawn at 1
        const rho = objData.norm && Object.keys(objData.norm).length ? 1 : (ratios.length ? median(ratios) : 1);
        const B = oot.length ? median(oot) : median(allFluxOf(objData));   // flux and magnitude views
        const toView = (shp) => ahs.mjd.map((t, k) => {{
            if (mode === "norm_flux") return rho * shp[k];
            if (mode === "norm_mag") return -2.5 * Math.log10(rho * shp[k]);
            const f = B * shp[k];
            if (mode === "flux") return f;
            return -2.5 * Math.log10(f);
        }});
        const grey = "rgb(128,128,128)";
        traces.push({{x: ahs.mjd, y: toView(ahs.shape_lo), mode: "lines", line: {{width: 0}},
                     hoverinfo: "skip", showlegend: false, type: "scatter"}});
        traces.push({{x: ahs.mjd, y: toView(ahs.shape_hi), mode: "lines", line: {{width: 0}},
                     fill: "tonexty", fillcolor: "rgba(128,128,128,0.25)",
                     hoverinfo: "skip", showlegend: false, type: "scatter"}});
        traces.push({{x: ahs.mjd, y: toView(ahs.shape_med), mode: "lines", line: {{color: grey, width: 2}},
                     name: ahs.auto ? "Model (approx.)" : "Model (AHS)", hoverinfo: "skip", type: "scatter"}});
    }}
    addModel();

    // Anchor trace for the secondary (date) x-axis. Without a trace bound to
    // x2, Plotly will not draw the overlaying axis even with matches:"x".
    const anchorX = traces.length ? [traces[0].x[0]] : [50000];
    traces.push({{
        x: anchorX, y: [null],
        xaxis: "x2", yaxis: "y",
        type: "scatter", mode: "markers",
        marker: {{opacity: 0, size: 1}},
        showlegend: false, hoverinfo: "skip",
    }});

    return traces;
}}


function fpMagMedian(objData) {{
    // Median of forced-photometry magnitudes across all filters, used to
    // anchor the y-range for "norm_mag" mode. Returns null if no FP data.
    if (!objData.fp || !objData.fp.mag || objData.fp.mag.length === 0) return null;
    const vals = objData.fp.mag.filter(m => m >= 12 && m <= 23);
    if (vals.length === 0) return null;
    return median(vals);
}}

function getLayout(objData, mode) {{
    let yTitle, yBounds = null, reversed;
    if (mode === "mag") {{
        yTitle = "Magnitude";
        reversed = true;
        // Bound the autorange: outliers outside [12, 23] never expand the view
        yBounds = {{min: 12, max: 23}};
    }} else if (mode === "norm_mag") {{
        yTitle = "\u0394 Magnitude";
        reversed = true;
        const med = fpMagMedian(objData);
        yBounds = med !== null ? {{min: 12 - med, max: 23 - med}}
                               : {{min: -3, max: 5}};
    }} else if (mode === "flux") {{
        yTitle = "Flux";
        reversed = false;
    }} else {{
        yTitle = "Normalised Flux";
        reversed = false;
    }}

    // Current MJD: MJD epoch is 40587 for Unix epoch (1970-01-01)
    const nowMJD = (Date.now() / 86400000) + 40587;

    const shapes = [{{
        type: "line",
        x0: nowMJD, x1: nowMJD,
        y0: 0, y1: 1,
        yref: "paper",
        line: {{color: "#888", width: 1, dash: "dot"}},
    }}];
    const annotations = [{{
        x: nowMJD, y: 0.98, yref: "paper", yanchor: "top",
        xanchor: "left", xshift: 3,
        text: "Today", showarrow: false,
        font: {{size: 10, color: "#888"}},
    }}];

    // Pre-compute initial date ticks from the data MJD range so the secondary
    // axis renders with visible labels before plotly_relayout fires.
    let initR0 = null, initR1 = null;
    for (const src of [objData.fp, objData.alerts, objData.atlas, objData.lsst]) {{
        if (!src || !src.mjd || src.mjd.length === 0) continue;
        for (const m of src.mjd) {{
            if (initR0 === null || m < initR0) initR0 = m;
            if (initR1 === null || m > initR1) initR1 = m;
        }}
    }}
    const initTicks = (initR0 !== null && initR1 !== null && initR1 > initR0)
        ? computeDateTicks(initR0, initR1)
        : {{vals: [], text: []}};

    const isDark = document.documentElement.getAttribute("data-theme") === "dark";
    const isMobile = window.matchMedia("(max-width: 720px)").matches;
    const fg = isDark ? "#e6e6e6" : "#333";
    const gridColor = isDark ? "#2a2f35" : "#e6e6e6";
    const paper = isDark ? "#1e2227" : "#ffffff";

    return {{
        xaxis: {{title: "MJD", color: fg, gridcolor: gridColor, zerolinecolor: gridColor}},
        xaxis2: {{
            overlaying: "x", side: "top", matches: "x", anchor: "y",
            tickmode: "array", tickvals: initTicks.vals, ticktext: initTicks.text,
            showgrid: false, zeroline: false, showline: false,
            color: fg, ticks: "outside", ticklen: 4,
            tickfont: {{size: 10, color: fg}},
        }},
        yaxis: {{title: yTitle,
                 autorange: reversed ? "reversed" : true,
                 ...(yBounds ? {{autorangeoptions: {{
                     clipmin: yBounds.min, clipmax: yBounds.max,
                 }}}} : {{}}),
                 color: fg, gridcolor: gridColor, zerolinecolor: gridColor}},
        shapes: shapes,
        annotations: annotations,
        paper_bgcolor: paper,
        plot_bgcolor: paper,
        font: {{color: fg}},
        height: isMobile ? 280 : 380,
        margin: isMobile ? {{l: 50, r: 10, t: 50, b: 40}} : {{l: 60, r: 30, t: 50, b: 50}},
        legend: {{orientation: "h", yanchor: "bottom", y: 1.10, xanchor: "right", x: 1,
                  font: {{color: fg}}}},
    }};
}}

// Compute 6 evenly-spaced calendar-date ticks across the current MJD range
function computeDateTicks(r0, r1) {{
    const n = 6;
    const vals = [], text = [];
    for (let k = 0; k < n; k++) {{
        const v = r0 + (r1 - r0) * (k / (n - 1));
        vals.push(v);
        text.push(mjdToDateStr(v));
    }}
    return {{vals, text}};
}}

const _updatingDateAxis = new WeakSet();
function updateDateAxis(el) {{
    if (_updatingDateAxis.has(el)) return;
    const fl = el._fullLayout;
    if (!fl || !fl.xaxis || !fl.xaxis.range) return;
    const [r0, r1] = fl.xaxis.range;
    const ticks = computeDateTicks(r0, r1);
    _updatingDateAxis.add(el);
    Plotly.relayout(el, {{"xaxis2.tickvals": ticks.vals, "xaxis2.ticktext": ticks.text}})
        .finally(() => _updatingDateAxis.delete(el));
}}

function updateVisibility() {{
    document.querySelectorAll(".plot-container").forEach(el => {{
        el.style.display = el.dataset.group === currentGroup ? "" : "none";
    }});
}}

// Lazy render: each plot is rendered when scrolled into view; re-rendered when
// the "render key" (mode, snr, group, theme, breakpoint) changes.
const _renderedKey = new Map();   // plotIdx -> last key it was rendered with
function _currentKey() {{
    const theme = document.documentElement.getAttribute("data-theme") || "light";
    const mobile = window.matchMedia("(max-width: 720px)").matches;
    return [currentMode, filterSNR, binDays, currentGroup, theme, mobile].join("|");
}}

function renderPlot(i) {{
    if (DATA[i].group !== currentGroup) return;
    const el = document.getElementById("plot-" + i);
    if (!el) return;
    Plotly.purge(el);
    const traces = getTraces(DATA[i], currentMode);
    const layout = getLayout(DATA[i], currentMode);
    Plotly.newPlot(el, traces, layout, {{responsive: true}}).then(() => {{
        updateDateAxis(el);
        el.on("plotly_relayout", () => updateDateAxis(el));
    }});
    _renderedKey.set(i, _currentKey());
}}

function _purgePlot(i) {{
    const el = document.getElementById("plot-" + i);
    if (el) Plotly.purge(el);
    _renderedKey.delete(i);
}}

function _isInViewport(container) {{
    const r = container.getBoundingClientRect();
    return r.bottom > -200 && r.top < window.innerHeight + 200;
}}

const _plotObserver = ("IntersectionObserver" in window) ? new IntersectionObserver(
    (entries) => {{
        const key = _currentKey();
        for (const e of entries) {{
            if (!e.isIntersecting) continue;
            const c = e.target;
            if (c.dataset.group !== currentGroup) continue;
            const i = parseInt(c.dataset.plotIdx, 10);
            if (_renderedKey.get(i) !== key) renderPlot(i);
        }}
    }},
    {{rootMargin: "200px"}}
) : null;

function renderAll() {{
    updateVisibility();
    const key = _currentKey();
    requestAnimationFrame(function() {{
        for (let i = 0; i < DATA.length; i++) {{
            const container = document.querySelector('.plot-container[data-plot-idx="' + i + '"]');
            if (!container) continue;
            if (DATA[i].group !== currentGroup) {{
                // Free memory for off-tab plots
                if (_renderedKey.has(i)) _purgePlot(i);
                continue;
            }}
            // Visible group: render if in viewport AND stale, else clear so it
            // re-renders fresh when scrolled into view.
            if (_isInViewport(container)) {{
                if (_renderedKey.get(i) !== key) renderPlot(i);
            }} else if (_renderedKey.has(i)) {{
                _purgePlot(i);
            }}
        }}
    }});
}}

// Toggle buttons
document.getElementById("mode-toggle").addEventListener("click", function(e) {{
    const btn = e.target.closest(".toggle-btn");
    if (!btn) return;
    const mode = btn.dataset.mode;
    if (mode === currentMode) return;
    currentMode = mode;
    document.querySelectorAll("#mode-toggle .toggle-btn").forEach(b => b.classList.remove("active"));
    btn.classList.add("active");
    renderAll();
}});

document.getElementById("bin-toggle").addEventListener("click", function(e) {{
    const btn = e.target.closest(".toggle-btn");
    if (!btn) return;
    const val = Number(btn.dataset.bin);
    if (val === binDays) return;
    binDays = val;
    document.querySelectorAll("#bin-toggle .toggle-btn").forEach(b => b.classList.remove("active"));
    btn.classList.add("active");
    renderAll();
}});

document.getElementById("snr-toggle").addEventListener("click", function(e) {{
    const btn = e.target.closest(".toggle-btn");
    if (!btn) return;
    const val = btn.dataset.snr === "true";
    if (val === filterSNR) return;
    filterSNR = val;
    document.querySelectorAll("#snr-toggle .toggle-btn").forEach(b => b.classList.remove("active"));
    btn.classList.add("active");
    renderAll();
}});

document.getElementById("group-tabs").addEventListener("click", function(e) {{
    const btn = e.target.closest(".tab-btn");
    if (!btn) return;
    const group = btn.dataset.group;
    if (group === currentGroup) return;
    currentGroup = group;
    document.querySelectorAll("#group-tabs .tab-btn").forEach(b => b.classList.remove("active"));
    btn.classList.add("active");
    renderAll();
}});

document.querySelectorAll(".alert-link").forEach(link => {{
    link.addEventListener("click", function(e) {{
        e.preventDefault();
        const group = this.dataset.group;
        const plotIdx = this.dataset.plot;
        const objName = this.textContent.trim();
        const groupChanged = group !== currentGroup;
        if (groupChanged) {{
            currentGroup = group;
            document.querySelectorAll("#group-tabs .tab-btn").forEach(b => b.classList.remove("active"));
            document.querySelector('#group-tabs .tab-btn[data-group="' + group + '"]').classList.add("active");
            renderAll();
        }}
        // Update hash to include focused object (for sharing)
        if (typeof writeHash === "function") {{
            const parts = [
                "mode=" + encodeURIComponent(currentMode),
                "snr=" + (filterSNR ? "true" : "false"),
                "bin=" + binDays,
                "group=" + encodeURIComponent(currentGroup),
                "obj=" + encodeURIComponent(objName),
            ];
            suppressHashUpdate = true;
            history.replaceState(null, "", "#" + parts.join("&"));
            suppressHashUpdate = false;
        }}
        // Scroll + highlight after render
        const doScroll = function() {{
            const idx = parseInt(plotIdx, 10);
            if (_renderedKey.get(idx) !== _currentKey()) renderPlot(idx);
            const container = document.querySelector('.plot-container[data-plot-idx="' + plotIdx + '"]');
            container.scrollIntoView({{behavior: "smooth", block: "center"}});
            container.classList.remove("highlighted");
            // Force reflow so re-adding the class restarts the transition
            void container.offsetWidth;
            container.classList.add("highlighted");
            setTimeout(() => container.classList.remove("highlighted"), 2000);
        }};
        if (groupChanged) requestAnimationFrame(() => requestAnimationFrame(doScroll));
        else requestAnimationFrame(doScroll);
    }});
}});

// Data status: age of each update, red when older than data-max-h hours
(function() {{
    document.querySelectorAll("#status-bar .st-age").forEach(function(el) {{
        const t = Date.parse(el.dataset.ts);
        if (isNaN(t)) return;
        const h = (Date.now() - t) / 3.6e6;
        const age = h < 1 ? "<1 h ago" : (h < 48 ? Math.round(h) + " h ago" : (h / 24).toFixed(0) + " d ago");
        el.textContent = el.dataset.ts.slice(0, 16).replace("T", " ") + " UTC (" + age + ")";
        if (h > parseFloat(el.dataset.maxH)) {{
            el.parentElement.classList.add("st-stale");
            el.textContent += " \u2013 stale";
        }}
    }});
}})();

// Dark mode toggle (persisted in localStorage)
const themeBtn = document.getElementById("theme-btn");
function applyTheme(t) {{
    document.documentElement.setAttribute("data-theme", t);
    themeBtn.textContent = t === "dark" ? "Light" : "Dark";
}}
const savedTheme = localStorage.getItem("wd-theme")
    || (window.matchMedia("(prefers-color-scheme: dark)").matches ? "dark" : "light");
applyTheme(savedTheme);
themeBtn.addEventListener("click", function() {{
    const next = document.documentElement.getAttribute("data-theme") === "dark" ? "light" : "dark";
    localStorage.setItem("wd-theme", next);
    applyTheme(next);
    renderAll();
}});

// Re-render on mobile/desktop breakpoint changes so plot sizing updates
let lastMobile = window.matchMedia("(max-width: 720px)").matches;
window.addEventListener("resize", function() {{
    const isMobile = window.matchMedia("(max-width: 720px)").matches;
    if (isMobile !== lastMobile) {{
        lastMobile = isMobile;
        renderAll();
    }}
}});

// ── URL hash state ──
// Encodes mode, snr, group, and (optionally) the focused object
// e.g. #mode=norm_flux&snr=false&group=known&obj=SBSS1232%2B563
const VALID_MODES = new Set(["norm_flux", "flux", "norm_mag", "mag"]);
const VALID_GROUPS = new Set(Array.from(document.querySelectorAll("#group-tabs .tab-btn")).map(b => b.dataset.group));
let suppressHashUpdate = false;

function parseHash() {{
    const h = window.location.hash.replace(/^#/, "");
    const params = {{}};
    for (const part of h.split("&")) {{
        if (!part) continue;
        const [k, v] = part.split("=");
        if (k) params[k] = decodeURIComponent(v || "");
    }}
    return params;
}}

function writeHash() {{
    if (suppressHashUpdate) return;
    const parts = [
        "mode=" + encodeURIComponent(currentMode),
        "snr=" + (filterSNR ? "true" : "false"),
        "bin=" + binDays,
        "group=" + encodeURIComponent(currentGroup),
    ];
    // keep a focused object (set by a shared link) when only the view controls change
    const focused = parseHash().obj;
    if (focused) parts.push("obj=" + encodeURIComponent(focused));
    const newHash = "#" + parts.join("&");
    if (window.location.hash !== newHash) {{
        history.replaceState(null, "", newHash);
    }}
}}

function applyHashState() {{
    const p = parseHash();
    if (p.mode && VALID_MODES.has(p.mode)) currentMode = p.mode;
    if (p.snr === "true") filterSNR = true;
    else if (p.snr === "false") filterSNR = false;
    // "true"/"false": links from the earlier two-state toggle
    if (p.bin === "true") binDays = 1;
    else if (p.bin === "false") binDays = 0;
    else if (p.bin && BIN_CHOICES.includes(Number(p.bin))) binDays = Number(p.bin);
    if (p.group && VALID_GROUPS.has(p.group)) currentGroup = p.group;

    // Sync button active states
    document.querySelectorAll("#mode-toggle .toggle-btn").forEach(b => {{
        b.classList.toggle("active", b.dataset.mode === currentMode);
    }});
    document.querySelectorAll("#snr-toggle .toggle-btn").forEach(b => {{
        b.classList.toggle("active", (b.dataset.snr === "true") === filterSNR);
    }});
    document.querySelectorAll("#bin-toggle .toggle-btn").forEach(b => {{
        b.classList.toggle("active", Number(b.dataset.bin) === binDays);
    }});
    document.querySelectorAll("#group-tabs .tab-btn").forEach(b => {{
        b.classList.toggle("active", b.dataset.group === currentGroup);
    }});
    return p.obj;
}}

// Wrap state-changing handlers to update the hash
const _origRenderAll = renderAll;
renderAll = function() {{ _origRenderAll(); writeHash(); }};

window.addEventListener("hashchange", function() {{
    suppressHashUpdate = true;
    applyHashState();
    _origRenderAll();
    suppressHashUpdate = false;
}});

// Wire up the IntersectionObserver to lazy-render plots on scroll
if (_plotObserver) {{
    document.querySelectorAll(".plot-container").forEach(c => _plotObserver.observe(c));
}}

// Initial state from hash, then render + optional scroll-to-object
const initialObj = applyHashState();
_origRenderAll();
writeHash();
if (initialObj) {{
    const match = DATA.findIndex(d => d.name === initialObj && d.group === currentGroup);
    if (match >= 0) {{
        // Ensure the target plot exists before scrolling
        if (_renderedKey.get(match) !== _currentKey()) renderPlot(match);
        requestAnimationFrame(() => requestAnimationFrame(() => {{
            const container = document.querySelector('.plot-container[data-plot-idx="' + match + '"]');
            container.scrollIntoView({{behavior: "smooth", block: "center"}});
            container.classList.add("highlighted");
            setTimeout(() => container.classList.remove("highlighted"), 2000);
        }}));
    }}
}}
</script>
</body>
</html>"""

    os.makedirs(OUTPUT_DIR, exist_ok=True)
    outpath = os.path.join(OUTPUT_DIR, "index.html")
    with open(outpath, "w") as f:
        f.write(html)
    print(f"Wrote {outpath}")


if __name__ == "__main__":
    main()
