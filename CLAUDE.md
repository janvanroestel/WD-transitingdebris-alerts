# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

GitHub Pages site displaying interactive Plotly light curves for white dwarfs with transiting debris, using ZTF forced photometry, ZTF alerts (Babamul/BOOM) and ATLAS forced photometry. A daily GitHub Actions cron job fetches new alerts from Babamul and rebuilds the site.

## Build Commands

Python env: conda base — run scripts with `~/miniconda3/bin/python scripts/<script>.py`.

```bash
python scripts/fetch_alerts.py         # Query Babamul/BOOM -> data/alerts/*.json (ZTF alerts)
python scripts/process_forcedphot.py   # Parse ztffps/ files -> data/forcedphot/*.json
python scripts/process_atlas.py        # ATLAS difference LC -> total flux -> data/atlas/*.json
python scripts/process_atlas.py --incremental   # daily: only epochs since the last query, only if observable (Sun); new targets: full history
python scripts/process_atlas.py --fetch --use-cache   # also query the ATLAS server for missing raw files
python scripts/build_site.py           # Generate docs/index.html from JSON data
```

## Architecture

- **`objects_new.csv`**, **`objects_known.csv`**, **`objects_candidates.csv`** — Target lists (headerless CSV): `name, ZTF_id, RA(sexagesimal), Dec(sexagesimal), magnitude[, notes]`. Each file is one tab on the site (`OBJECT_GROUPS` in `build_site.py`). `-` = no ZTF id.
- **`scripts/common.py`** — shared object loader (`load_objects`) and per-target overrides (`load_overrides`, `data/target_overrides.json`).
- **`data/target_overrides.json`** — per-target: fixed ZTF reference mags (`ztf_magnr`), accepted ZTF procstatus codes, ATLAS bands, Gaia DR3 source id. Provenance: `WD_debris/paper2/paper_analysis/scripts/common.py`.
- **`ztffps/`** — Raw ZTF forced photometry files (v3.8, v3.9, v6.0, v6.1 formats; differ in column naming). Files are matched to objects by header coordinates (5").
- **`scripts/boom_client.py`** — minimal BOOM (Babamul) API client. **`scripts/fetch_alerts.py`** — cone search (3") on ZTF alerts per object, and on Rubin/LSST alerts (`data/alerts_lsst/`: reliability >= 0.5, bad-pixel flags excluded, forced photometry added, total flux from `scienceFlux` in nJy); total flux = F_ref(magnr) + sign·F_diff(magpsf); magnr only used when the reference source is within 2" of the catalogue position (per-target fixed reference via overrides).
- **`scripts/process_forcedphot.py`** — forced photometry → total magnitude `mag = zpdiff - 2.5*log10(F_ref + F_diff)`, per-target procstatus/reference overrides, duplicate rows removed.
- **`scripts/process_atlas.py`** — ATLAS forced difference photometry (raw server tables committed in `data/atlas_raw/`; `--incremental` merges new epochs by Obs id, skips targets not observable from any ATLAS unit since the last query (night + airmass < 2), logs the last query per target in `query_state.json`, and keeps unfinished server jobs in `pending_tasks.json`) + reference flux: calibrated against simultaneous ZTF forced photometry where >= 10 shared nights (F_ref = median(k·F_ZTF − F_diff), k = SED colour ATLAS band / PS1 g or r), else the SED reference (PS1 DR2 mean PSF photometry, or DELVE/DES/LS dossier photometry south of Dec -30) in the ATLAS c/o top-hats. Quality cuts follow the paper analysis; epochs with extreme error or flux are dropped; nightly bins in flux space. Reference provenance cached in `data/atlas_ref/`.
- **`data/alerts/{ztf_id}.json`**, **`data/forcedphot/{name}.json`**, **`data/atlas/{name}.json`** (flux µJy-based site flux, mag null where flux ≤ 0), **`data/atlas_ref/{name}.json`** (reference provenance and fluxes).
- **`scripts/normalise.py`** — shared normalisation (site and fits): each series (survey + filter) divided by its quiescent baseline = median of out-of-event points (fitted model within 1 % of 1) within the common ZTF-FPS/ATLAS time span, minus manual `baseline_exclude` windows (overrides); restrictions relaxed if < 10 points.
- **`scripts/fit_ahs_auto.py`** — automatic AHS dip fits (daily in CI), two passes so baselines use the first fit's out-of-event points; `auto_fit_dips: 2` override for two components; event window taken from the model.
- **`scripts/build_site.py`** — static Plotly site (`docs/index.html`): ZTF forced photometry (circles), ZTF alerts (crosses), ATLAS c/o (diamonds). Normalised views use the `normalise.py` baselines (embedded per object as `norm`); models are drawn at 1.
- **`.github/workflows/update.yml`** — daily cron (06:00 UTC) + manual dispatch: fetch alerts (BOOM) → incremental ATLAS update (optional; on failure the committed ATLAS data are restored) → process forced phot → build site → commit.

## Key Dependencies

`requests`, `astropy`, `astroquery` (Gaia/PS1 lookups for new targets; cached in `data/atlas_ref/`), `scipy` (AHS fits), `pandas`, `numpy`, `plotly`

## Secrets

Never committed. `.gitignore` covers `*token*`, `login*.txt`, `secrets*.json`, `.env`, `.env.*`.
- BOOM: env vars `BOOM_USERNAME`/`BOOM_PASSWORD` (GitHub Actions secrets for the cron job), or a login file `~/Documents/Projects/BOOM/login.txt` (local).
- ATLAS forced photometry: env var `ATLASFORCED_SECRET_KEY` (local, and as a GitHub Actions secret for the daily incremental update).
