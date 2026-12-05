# VALORANT Eval Engine

> **Stockfish / Chess.com Game Review + Live Broadcast Eval Bar for VALORANT**  
> Built for **Cloud9 × JetBrains: Sky's The Limit Hackathon 2026** (Category 1: VALORANT / Game Changers) & **Bonus Prize: Best AI-Powered Workflow Story**.

**VALORANT Eval Engine** brings Chess.com-style Game Review and real-time tournament Evaluation Bars to professional VALORANT. Trained on **1,206,215 tactical snapshots across all 817 valid GRID VALORANT series**, it evaluates every second and combat event in a round, classifies turning points (`!! BRILLIANT`, `?! INACCURACY`, `?? BLUNDER`) relative to a selected Team POV, explains *why* win probability shifted via **`ΔSHAP`**, projects every player onto **official Riot 2D minimaps**, and runs a **real-time Live Broadcast Eval Bar + OBS Studio Overlay** directly from 1080p VCT video streams or GRID match replays.

---

## Model Performance (All 817 Valid GRID Series)

Both models were trained with **strict series-grouped zero-leakage splits** (`489` train-fit series / `164` isotonic calibration series / `164` held-out test series; `1,206,215` total snapshots, filtering strictly on `session_valid == True`).

| Model | Features | Trees | Held-Out Test ROC-AUC | Held-Out Test Log-Loss | Held-Out Test Brier | 5-Fold GroupKFold OOF AUC | Use Case |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **Full Tactical Model** (`src/train.py`) | **63** (HP/Armor, Economy, Weapons, Utility, Positions, Spike Geometry, Map) | 253 | **0.8572** | **0.4574** | **0.1537** | 0.8559 | Post-match **Chess.com Game Review** on GRID telemetry |
| **Broadcast-Lite Model** (`src/train_broadcast.py`) | **13** (HUD-visible only: Alive, HP/EHP, Spike Planted, Clock, Score Diff, Ults Ready) | 330 | **0.8530** | **0.4626** | **0.1558** | 0.8517 | **Live VCT Broadcast Eval Bar** & OBS `/overlay` |

> **Key Finding:** The 13-feature **Broadcast-Lite** model retains **99.5% of the Full Tactical Model's ROC-AUC** (`0.8530` vs `0.8572`) while requiring **zero `(x, y)` coordinates or economy telemetry**—making real-time computer-vision broadcast evaluation practical on live 1080p VCT streams.

**Top Global SHAP Drivers (Full Tactical Model):**
1. `ehp_diff` (Effective HP differential: `mean |SHAP| = 0.842`)
2. `alive_diff` (Man-advantage differential: `0.457`)
3. `spike_planted` (Post-plant state transition: `0.226`)
4. `def_can_reach_spike_margin` (Spatial defender reachability vs. defuse clock: `0.116`)
5. `loadout_diff` (Team weapon/buy differential: `0.103`)

---

## Architecture Overview

```mermaid
flowchart LR
    subgraph Data["External GRID Data (STL_DATA_DIR — Never Committed)"]
        ZST["817 Valid Series\nevents_*.jsonl.zst"]
        META["meta/games.csv\n& ability supplements"]
    end

    subgraph Core["Streaming State & ML Core (src/)"]
        ST["SeriesStateTracker\nZero-decompression .zst stream\n+ VALORANT 66% armor physics"]
        FE["Feature Extractor\n63 Tactical / 13 Broadcast-Lite"]
        LGBM["LightGBM + Isotonic Calibration\n+ TreeSHAP ΔSHAP Explainer"]
    end

    subgraph Live["Live 1080p Broadcast Mode (src/hud_reader.py)"]
        VID["1080p VCT Clip / yt-dlp URL /\nGRID 1× Live Replay"]
        CV["Calibrated OpenCV HUD Reader\n(1–2 FPS Anchor-Edge HP Bars,\nUlt Pills, Spike Pulse, RapidOCR)"]
    end

    subgraph App["FastAPI + Interactive Web UI (backend/ & frontend/)"]
        API["FastAPI REST + WS /ws/live\n(backend/main.py)"]
        UI["Game Review Studio (/)\n2D Riot Minimap + Eval Bar\n+ POV Turning Points + ΔSHAP"]
        OBS["OBS Broadcast Overlay (/overlay)\nTransparent Chroma/Browser Source"]
    end

    ZST --> ST --> FE --> LGBM --> API
    META --> API
    VID --> CV --> LGBM
    API --> UI
    API --> OBS
```

### Architecture Highlights

- **Zero-Decompression Streaming `.zst` Engine (`src/data_loader.py`, `src/state_tracker.py`):** Streams ~160 GB of compressed GRID `events_*.jsonl.zst` logs directly in memory via `zstandard.open` + incremental `seriesStateDelta` state reconstruction—zero disk decompression and exact VALORANT 66% armor-absorption damage physics (`_apply_valorant_damage`).
- **Official Riot 2D Minimap Alignment (`scripts/fetch_map_assets.py`, `frontend/assets/maps/`, `frontend/app.js`):** Caches official Riot map radar images and affine transforms (`xMultiplier`, `yMultiplier`, `xScalarToAdd`, `yScalarToAdd`) locally from `valorant-api.com`, projecting raw world coordinates onto the exact bombsites and spawn zones:
  - `u = raw_y * xMultiplier + xScalarToAdd`
  - `v = raw_x * yMultiplier + yScalarToAdd`
- **POV-Aligned Move Grading & `ΔSHAP` (`backend/engine.py`):** Flip evaluation polarity to any team (defaulting to **Cloud9** whenever Cloud9 is in the match). A clutch kill or plant by the selected POV registers as `!! BRILLIANT` (`+ΔP >= 20%`), while losing an advantaged fight registers as `?? BLUNDER` (`-ΔP <= -15%`). Plain damage skirmishes are capped so they never trigger false brilliants, and every turning point surfaces the exact **`ΔSHAP` driver** (feature-level SHAP delta between frames) that caused the win-probability swing.
- **Calibrated 1080p VCT Broadcast HUD Reader + OBS Overlay (`src/hud_reader.py`, `frontend/overlay.html`):** Extracts all 10 player cards, contiguous anchor-edge HP bar fill ratios, Ult-Ready white pills, pulsing red Spike icon, and throttled RapidOCR round clock/scores at 1–2 FPS with temporal debouncing and observer-cutaway guards. Streams over `WS /ws/live` to both the in-app **Live Broadcast** tab and a transparent **`/overlay`** OBS Browser Source.
- **Cross-Version Calibration Portability:** Automatically extracts pure NumPy `(X_thresholds_, y_thresholds_)` monotone curves from `IsotonicRegression` calibrators (`_extract_isotonic_curves`), guaranteeing seamless model portability between Google Colab training runtimes and local Python 3.12 / scikit-learn inference.

---

## Project Structure

```text
valorant-eval-engine/
├── .idea/                          # Shared PyCharm Professional config & Run Configurations
│   └── runConfigurations/          # One-click FastAPI, Full Train, and Broadcast-Lite Train configs
├── backend/
│   ├── main.py                     # FastAPI REST API + WS /ws/live + static frontend / OBS overlay
│   └── engine.py                   # On-demand round evaluator, POV move grader, ΔSHAP & isotonic bridge
├── frontend/
│   ├── index.html                  # Game Review Studio + Live Broadcast UI
│   ├── overlay.html                # Transparent OBS Studio Browser Source (/overlay)
│   ├── app.js                      # 2D Riot minimap renderer, winrate graph, POV feed, WebSocket client
│   ├── styles.css                  # VCT-inspired dark esports HUD styling
│   └── assets/maps/                # Cached official Riot 2D minimap PNGs & maps_meta.json
├── scripts/
│   └── fetch_map_assets.py         # One-time offline asset fetcher for Riot minimap transforms
├── src/
│   ├── config.py                   # STL_DATA_DIR & MODEL_OUT_DIR environment configuration
│   ├── data_loader.py              # Valid series loader (meta/games.csv, session_valid == True)
│   ├── state_tracker.py            # Streaming .zst parser & VALORANT round state machine
│   ├── features.py                 # 63-feature Tactical & 13-feature Broadcast-Lite extraction
│   ├── train.py                    # Full Tactical LightGBM + Isotonic + SHAP training pipeline
│   ├── train_broadcast.py          # Broadcast-Lite 13-feature HUD model training pipeline
│   └── hud_reader.py               # 1080p VCT OpenCV HUD reader, smoother & GRID 1× live simulator
├── AI_WORKFLOW_STORY.md            # Bonus Prize narrative: PyCharm Professional + JetBrains Air (Codex)
├── pyproject.toml                  # uv / Python 3.12 dependency specification
└── README.md
```

---

## Quickstart (with `uv`)

### Prerequisites
- Python `>= 3.12` and [`uv`](https://docs.astral.sh/uv/)
- Local clone of the official hackathon GRID starter dataset (`stl-hackathon-2026-grid-starter`), referenced via `STL_DATA_DIR` (**never copied into or committed to this repo**).

### 1. Install Dependencies
```bash
uv sync
```

### 2. Configure Data & Model Paths
By default, `src/config.py` resolves `STL_DATA_DIR` to `../stl-hackathon-2026-grid-starter` and `MODEL_OUT_DIR` to `./models`. Override them via environment variables if your paths differ:

```bash
export STL_DATA_DIR="/path/to/stl-hackathon-2026-grid-starter"
export MODEL_OUT_DIR="./models"
```

### 3. Train Models (Smoke Test or Full 817-Series Run)
Use `--max-series 20` for a ~1-minute local smoke test, or `--max-series 0` to train on all **817 valid VALORANT series**:

```bash
# Train the 63-feature Full Tactical Model (Game Review)
uv run python -m src.train --max-series 20 --workers 4

# Train the 13-feature Broadcast-Lite Model (Live VCT Broadcast & OBS Overlay)
uv run python -m src.train_broadcast --max-series 20 --workers 4
```

*(Optional)* Official Riot 2D minimap assets are already bundled in `frontend/assets/maps/`. To refresh them:
```bash
uv run python scripts/fetch_map_assets.py
```

### 4. Launch the Web App & Live Broadcast Server
```bash
uv run uvicorn backend.main:app --reload --host 127.0.0.1 --port 8000
```

- **Game Review Studio & Live Broadcast Tab:** `http://127.0.0.1:8000/`
- **OBS Studio Transparent Broadcast Overlay:** `http://127.0.0.1:8000/overlay?mode=grid&series_id=2748746&round=1&speed=1.0`
- **Health & Model Metrics Endpoints:** `GET /health`, `GET /api/model-info`, `GET /api/broadcast-info`

### 5. Using the OBS Studio Broadcast Overlay (`/overlay`)
Add a **Browser Source** in OBS Studio (`1920×1080`, transparent background) pointing to:
- **Live GRID 1× Replay Demo:**  
  `http://127.0.0.1:8000/overlay?mode=grid&series_id=2748746&round=1&speed=1.0`
- **Local 1080p VCT Clip (`.mp4`):**  
  `http://127.0.0.1:8000/overlay?mode=video&source=/absolute/path/to/vct_1080p.mp4&fps=2`
- **Live Stream / YouTube VOD URL (`yt-dlp`):**  
  `http://127.0.0.1:8000/overlay?mode=url&source=https://www.youtube.com/watch?v=...&fps=1.5`

---

## API Reference

| Endpoint | Description |
| :--- | :--- |
| `GET /health` | Server health, `STL_DATA_DIR` availability, and Full + Broadcast-Lite model readiness |
| `GET /api/model-info` | Full Tactical Model split stats, test metrics, and top global SHAP drivers |
| `GET /api/broadcast-info` | Broadcast-Lite Model metrics and 13 HUD feature definitions |
| `GET /api/matches` | Valid GRID matches from `meta/games.csv` (filterable by `team`, `map`, `event`, `cloud9_only`) |
| `GET /api/match/{series_id}/game/{game_id}/rounds` | Per-round summary with POV-aligned `!! Brilliant` and `?? Blunder` counts |
| `GET /api/match/{series_id}/game/{game_id}/round/{round_number}` | Full per-frame evaluation timeline, Riot map coordinates, turning points, and `ΔSHAP` explanations |
| `WS /ws/live` | Real-time WebSocket stream supporting `mode=grid`, `mode=video`, and `mode=url` |

---

## Built with JetBrains: PyCharm Professional + JetBrains Air (with Codex)

This project was engineered end-to-end inside **PyCharm Professional** paired with **JetBrains Air (powered by Codex)** as an agentic pair-programming partner:

- **Shared PyCharm Project & Run Configurations (`.idea/`):** The repository tracks PyCharm's project metadata and three one-click shared Run Configurations under [`.idea/runConfigurations/`](.idea/runConfigurations/)—**Run FastAPI Server**, **Train Full Tactical Model**, and **Train Broadcast-Lite**—while keeping local IDE state (`workspace.xml`) cleanly excluded via `.idea/.gitignore`.
- **Interactive Debugging & Profiling in PyCharm:** PyCharm's debugger, integrated Python console, and `uv` `.venv` interpreter integration made it fast to inspect raw GRID `seriesStateDelta` JSON payloads, verify Riot minimap coordinate projections, and validate annotated 1080p OpenCV HUD ROI overlays.
- **Agentic Acceleration with JetBrains Air (Codex):** JetBrains Air worked directly alongside PyCharm to architect the streaming `.zst` parser, uncover subtle domain bugs (negative HP on armored damage events, Colab→local isotonic unpickling mismatch, 1080p VCT molly-pixel bleed on dead HUD cards, and a Chromium HiDPI `<canvas>` resize loop), and keep `ruff` + JS syntax checks green across every commit.

👉 **Read the full engineering breakdown in [`AI_WORKFLOW_STORY.md`](AI_WORKFLOW_STORY.md)** (submitted for the **Bonus Prize: Best AI-Powered Workflow Story**).

---

## Data Hygiene & Compliance

- **Zero GRID data is stored or redistributed** in this repository. All raw `.zst`, `.jsonl`, `meta/`, `.parquet`, `.mp4`, and trained `models/` binaries are strictly excluded via `.gitignore` and verified with `git ls-files`.
- All data access reads exclusively from the user's external `STL_DATA_DIR` path.
- Official 2D minimap visuals in `frontend/assets/maps/` are fetched from the public community [VALORANT-API](https://valorant-api.com) endpoint.

## License

MIT License — see [`LICENSE`](LICENSE).
