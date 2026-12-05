# AI-Powered Engineering Workflow Story

> **Submission for the Bonus Prize: Best AI-Powered Workflow Story**  
> **Project:** VALORANT Eval Engine — *Cloud9 × JetBrains: Sky's The Limit Hackathon 2026*  
> **Tools Used:** **PyCharm Professional** + **JetBrains Air (with Codex)**

Building a Chess.com-grade Game Review engine and a real-time 1080p VCT Broadcast Eval Bar over ~160 GB of compressed GRID telemetry in a hackathon window requires moving fast *without* shipping silent data bugs. Rather than treating AI as a one-shot code generator, we used **PyCharm Professional** and **JetBrains Air (powered by Codex)** in a tight **inspect → hypothesize → implement → verify** loop.

PyCharm Professional provided the rock-solid IDE foundation—`uv` `.venv` interpreter integration, shared [`.idea/runConfigurations/`](.idea/runConfigurations/), structured code navigation, Git tooling, and interactive inspection of raw JSON/PNG diagnostics—while **JetBrains Air (Codex)** operated as an autonomous engineering partner inside the workspace, reading real data streams, running experiments, diagnosing edge cases, and keeping `ruff` and frontend syntax checks clean after every iteration.

Below are **five concrete engineering wins** where this human + PyCharm + JetBrains Air workflow turned multi-hour blockers into verified, production-grade fixes.

---

## 1. Streaming 160 GB of `.zst` GRID Logs with Zero Disk Decompression

### The Challenge
The official hackathon dataset contains **817 valid VALORANT series** stored as compressed `events_*.jsonl.zst` files (totalling ~160 GB compressed and well over a terabyte if naively decompressed to disk). Furthermore, GRID events are incremental **`seriesStateDelta`** patches rather than full game snapshots, and the dataset mixes invalid/incomplete sessions alongside valid ones.

### How PyCharm + JetBrains Air Solved It
- **Direct Memory Streaming:** In [`src/data_loader.py`](src/data_loader.py) and [`src/state_tracker.py`](src/state_tracker.py), JetBrains Air designed a pure-streaming pipeline using `zstandard.open` + line-by-line JSON parsing so a full series can be scanned in RAM with **0 bytes of temporary disk decompression**.
- **Strict Validity Filtering & State Reconstruction:** Filtering strictly on `session_valid == True` from `meta/games.csv`, `SeriesStateTracker` incrementally merges partial `seriesStateDelta` objects by team/player ID without wiping absent fields (such as weapons, armor, or positions) and fuses ability casts from `val-ability-supplements/*.jsonl.zst`.
- **Preventing Multiprocessing Deadlocks:** When scaling feature extraction across all 817 series (1,206,215 tactical snapshots) in [`src/train.py`](src/train.py) and [`src/train_broadcast.py`](src/train_broadcast.py), using Python's default `fork` start method alongside Polars' internal Rayon thread pool risks silent worker deadlocks on Linux. Switching explicitly to `spawn` worker pools + per-series worker isolation enabled clean parallel builds locally in PyCharm and full 817-series training on Colab (`ROC-AUC 0.8572` Full Tactical / `0.8530` Broadcast-Lite).

---

## 2. Catching the Negative-HP Armor Bug in `player-damaged-player`

### The Challenge
During early PyCharm validation of reconstructed round timelines, we noticed impossible Effective HP (`ehp_atk` / `ehp_def`) drops during gunfights—and because `ehp_diff` turned out to be the **#1 global SHAP feature** (`mean |SHAP| = 0.842`), noisy HP values directly corrupted win-probability calibration.

### The Root Cause Discovered Together
Inspecting raw GRID `player-damaged-player` payloads revealed a subtle telemetry quirk: on damage events, GRID subtracts raw damage directly from `currentHealth` *without* reducing `currentArmor`, allowing `currentHealth` to dip negative while `currentArmor` stays fixed at `50` until a later state sync.

### The Fix
In [`src/state_tracker.py`](src/state_tracker.py) (`merge_partial_game` and `_apply_valorant_damage`):
- Ignored raw `currentHealth`/`currentArmor` overwrites on `_DAMAGE_EVENTS`.
- Implemented exact **VALORANT 66% armor-absorption physics** (`armor_absorbed = min(player.current_armor, int(round(raw_damage * 0.66)))`, remainder deducted from `current_health`, clamped at `>= 0`).
- Verified across full rounds that EHP transitions smoothly on every tag and resets accurately on kill/revive/round-start events.

---

## 3. Fixing the Colab → Local `scikit-learn` Isotonic Unpickling Mismatch

### The Challenge
To train on all **817 valid series** (1.2M+ rows) rapidly, we ran full LightGBM + 5-fold GroupKFold + Isotonic Calibration training on Google Colab and downloaded the resulting `.joblib` artifacts to our local PyCharm environment (`Python 3.12`, `scikit-learn 1.9.x`). On local FastAPI startup, calling `calibrator.predict_proba(...)` failed due to internal `CalibratedClassifierCV` / `IsotonicRegression` attribute differences across `scikit-learn` versions.

### The Fix
Rather than pinning legacy versions or retraining locally for hours, JetBrains Air inspected the unpickled estimator tree and implemented `_extract_isotonic_curves()` in both [`backend/engine.py`](backend/engine.py) and [`src/hud_reader.py`](src/hud_reader.py):
- Extracts the fitted monotone `(X_thresholds_, y_thresholds_)` NumPy arrays directly from each underlying isotonic calibrator.
- Evaluates calibrated probabilities using pure `np.interp(raw_probs, x_th, y_th)` averaged across calibrators—zero `scikit-learn` version coupling, faster inference per frame, and bit-exact parity with the Colab evaluation metrics (`Log-Loss 0.4574`, `Brier 0.1537`).

---

## 4. Calibrating 1080p VCT Broadcast ROIs on Real Champions Seoul Footage

### The Challenge
Translating the 13-feature **Broadcast-Lite** model (`ROC-AUC 0.8530`) to live VCT video broadcasts meant reading 10 player cards, HP bars, Ult-Ready badges, team scores, the round timer, and the pulsing Spike icon purely from 1080p video pixels—fast enough for real-time 1–2 FPS WebSocket streaming.

### The Visual Debug Loop (PyCharm + Codex + Real VCT Footage)
We downloaded a real 1080p VCT clip (Champions Seoul Grand Final, Team Heretics vs. EDward Gaming, Bind Round 24) and ran [`src/hud_reader.py`](src/hud_reader.py) end-to-end while rendering annotated ROI debug frames (`draw_hud_debug_overlay`). That single visual feedback loop exposed four real-world broadcast edge cases that synthetic tests never would have caught:

1. **Clipped 2-Digit Scores:** Initial top-bar ROIs sliced `12-11` into `7-1`. Adjusting `TOP_LEFT_SCORE_ROI` and `TOP_RIGHT_SCORE_ROI` restored exact `12-11` → `13-11` RapidOCR reads.
2. **Brimstone Molly Pixel Bleed on Dead Cards:** Dead player cards on the VCT HUD are semi-transparent dark overlays, not opaque black. When a bright red Brimstone molly filled the gameplay behind a dead attacker's card at `t = 68s`, naive red-pixel counting misread a `2v3` as a `5v3`!
   - **Fix:** Switched to strict UI-color thresholding (`_ui_bar_mask`) combined with **contiguous outer-edge HP run measurement** across the exact `106px` vertical card stride and `311px` HP bar span—eliminating gameplay bleed completely.
3. **White Ult-Ready Pills:** Detected each agent's glowing white Ultimate-ready pill directly below the HP bar (`ults_ready_atk`, `ults_ready_def`).
4. **Observer Cutaways & Instant Swing Detection:** Added a scoreboard/cutaway guard so player-cam cuts hold the last valid state instead of collapsing the Eval Bar to `50%`, and verified the live detector nailed **ZmjjKK's 3K (`5v3 → 2v3`, `P(ATK)` drop `88.9% → 42.5%`, `ΔP = -46.4%`, `?? BLUNDER`)**, the post-plant Spike pulse, and the un-defusable 3-second Spike lock (`31.5% → 91.3%`, `!! BRILLIANT`).

---

## 5. Squashing the Chromium HiDPI `<canvas>` Infinite-Height Resize Loop

### The Challenge
When opening the **Live Broadcast** tab in Chromium on a HiDPI display, the `LIVE WIN PROBABILITY` sparkline card exploded vertically into a giant white box and crashed the canvas renderer.

### The Root Cause & Fix
JetBrains Air traced the bug in seconds to a classic HiDPI canvas feedback loop in [`frontend/app.js`](frontend/app.js) and [`frontend/styles.css`](frontend/styles.css):
- On every WebSocket tick, `renderLiveSparkline()` read `canvas.getBoundingClientRect().height` and assigned `canvas.height = Math.round(rect.height * dpr)`.
- Without a fixed-height CSS wrapper, increasing the backing-store `canvas.height` increased the intrinsic aspect height of the `<canvas>`, which grew `getBoundingClientRect().height` on the *next* tick—doubling the canvas height every second until Chromium hit its GPU texture limit.
- **Fix:** Locked `.live-sparkline-card .chart-canvas-wrap` to `height: 180px; max-height: 180px; overflow: hidden;`, set `#live-sparkline-canvas` to `display: block; width: 100%; height: 100%;`, and measured dimensions exclusively from the fixed parent wrapper.
- **Automated Verification:** Verified directly in headless Chromium via Playwright MCP at both `1×` and `2×` device pixel ratios—confirming the canvas stayed rock-solid at `166px` CSS height across 25 consecutive live WebSocket redraws.

---

## Workflow Takeaways

| Stage | PyCharm Professional Role | JetBrains Air (Codex) Role |
| :--- | :--- | :--- |
| **Data & State Engine** | `.venv` management, raw JSON inspection, fast symbol navigation | Streaming `.zst` parser, 66% armor physics, `spawn` multiprocessing |
| **ML & Explainability** | Shared Run Configurations (`.idea/runConfigurations/`), metric review | 63-feature & 13-feature LightGBM pipelines, `ΔSHAP`, pure-NumPy isotonic bridge |
| **Frontend & Minimap** | Integrated Git workflow, side-by-side CSS/JS/Python editing | Official Riot map projection, POV-aligned grading, Playwright HiDPI canvas verification |
| **Live VCT Broadcast** | Visual inspection of annotated 1080p ROI PNGs & local server runs | Calibrated OpenCV HUD reader, molly-bleed fix, `WS /ws/live`, OBS `/overlay` |

Pairing **PyCharm Professional** with **JetBrains Air (Codex)** allowed a solo developer to ship a full-stack ML + Computer Vision + Real-Time Broadcast platform trained on 1.2M+ esports states—while maintaining strict data hygiene, clean linting (`ruff`), and end-to-end visual verification at every step.
