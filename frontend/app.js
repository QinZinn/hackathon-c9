/* Valorant Eval Engine — Interactive Game Review Frontend */

const state = {
  matches: [],
  availableMaps: [],
  cloud9Only: false,
  teamFilter: "",
  mapFilter: "",
  selectedMatch: null, // { series_id, game_id, ... }
  gameRoundsData: null,
  povTeamId: null,
  selectedRound: null,
  roundData: null,
  frameIdx: 0,
  playing: false,
  playSpeed: 1.0,
  playTimer: null,
  feedTab: "turning", // "turning" | "all"
  hoveredPlayer: null,
  chartPoints: [],
  mapMeta: {},
  mapImages: {},
};

// ── DOM References ──────────────────────────────────────────────────────
const dom = {
  btnC9Toggle: document.getElementById("btn-c9-toggle"),
  inputTeam: document.getElementById("input-team-search"),
  selectMap: document.getElementById("select-map"),
  selectMatch: document.getElementById("select-match"),
  btnPovTeam1: document.getElementById("btn-pov-team1"),
  btnPovTeam2: document.getElementById("btn-pov-team2"),
  modelBadgeText: document.getElementById("model-badge-text"),
  statusDot: document.querySelector(".status-dot"),

  eventLabel: document.getElementById("match-event-label"),
  scoreSummary: document.getElementById("match-score-summary"),
  roundRibbon: document.getElementById("round-ribbon"),

  sbAtkWrap: document.getElementById("sb-atk-wrap"),
  sbDefWrap: document.getElementById("sb-def-wrap"),
  sbAtkName: document.getElementById("sb-atk-name"),
  sbAtkStats: document.getElementById("sb-atk-stats"),
  sbAtkScore: document.getElementById("sb-atk-score"),
  sbDefName: document.getElementById("sb-def-name"),
  sbDefStats: document.getElementById("sb-def-stats"),
  sbDefScore: document.getElementById("sb-def-score"),
  sbRoundLabel: document.getElementById("sb-round-label"),
  sbClock: document.getElementById("sb-clock"),
  sbSpikePill: document.getElementById("sb-spike-pill"),

  evalTopTag: document.getElementById("eval-top-tag"),
  evalTopPct: document.getElementById("eval-top-pct"),
  evalBotTag: document.getElementById("eval-bot-tag"),
  evalBotPct: document.getElementById("eval-bot-pct"),
  evalTrack: document.getElementById("eval-track"),
  evalFillTop: document.getElementById("eval-fill-top"),
  evalDeltaBadge: document.getElementById("eval-delta-badge"),

  minimapMapName: document.getElementById("minimap-map-name"),
  roundOutcomePill: document.getElementById("round-outcome-pill"),
  minimapCanvas: document.getElementById("minimap-canvas"),
  minimapTooltip: document.getElementById("minimap-tooltip"),
  loadingOverlay: document.getElementById("loading-overlay"),
  loadingText: document.getElementById("loading-text"),

  btnPlay: document.getElementById("btn-play"),
  btnPrevFrame: document.getElementById("btn-prev-frame"),
  btnNextFrame: document.getElementById("btn-next-frame"),
  btnPrevTp: document.getElementById("btn-prev-tp"),
  btnNextTp: document.getElementById("btn-next-tp"),
  selectSpeed: document.getElementById("select-speed"),
  scrubber: document.getElementById("timeline-scrubber"),
  scrubberMarkers: document.getElementById("scrubber-markers"),
  timeReadout: document.getElementById("time-readout"),

  rosterAtkTitle: document.getElementById("roster-atk-title"),
  rosterDefTitle: document.getElementById("roster-def-title"),
  rosterAtkList: document.getElementById("roster-atk-list"),
  rosterDefList: document.getElementById("roster-def-list"),

  chartTitle: document.getElementById("chart-title"),
  winprobCanvas: document.getElementById("winprob-canvas"),
  shapCardTitle: document.getElementById("shap-card-title"),
  currentMoveBadge: document.getElementById("current-move-badge"),
  currentEventTime: document.getElementById("current-event-time"),
  currentEventProb: document.getElementById("current-event-prob"),
  currentEventDelta: document.getElementById("current-event-delta"),
  currentEventLabel: document.getElementById("current-event-label"),
  shapFactorsList: document.getElementById("shap-factors-list"),

  tabTurning: document.getElementById("tab-turning"),
  tabAll: document.getElementById("tab-all"),
  tpCount: document.getElementById("tp-count"),
  allCount: document.getElementById("all-count"),
  swingSummary: document.getElementById("round-swing-summary"),
  eventFeed: document.getElementById("event-feed"),
};

// ── Utilities ───────────────────────────────────────────────────────────
function formatClock(seconds) {
  const s = Math.max(0, Math.ceil(Number(seconds) || 0));
  const mins = Math.floor(s / 60);
  const secs = s % 60;
  return `${String(mins).padStart(2, "0")}:${String(secs).padStart(2, "0")}`;
}

function formatPct(prob) {
  return `${(prob * 100).toFixed(1)}%`;
}

function formatDeltaPct(delta) {
  const pct = (delta * 100).toFixed(1);
  return delta >= 0 ? `+${pct}%` : `${pct}%`;
}

function moveBadgeInfo(tag) {
  if (tag === "brilliant") return { text: "!! BRILLIANT", cls: "brilliant", short: "!!" };
  if (tag === "good") return { text: "! GOOD", cls: "good", short: "!" };
  if (tag === "blunder") return { text: "?? BLUNDER", cls: "blunder", short: "??" };
  if (tag === "inaccuracy") return { text: "?! INACCURACY", cls: "inaccuracy", short: "?!" };
  return { text: "EVAL", cls: "neutral", short: "" };
}

function setLoading(visible, message = "Streaming GRID feed & computing SHAP...") {
  dom.loadingText.textContent = message;
  dom.loadingOverlay.classList.toggle("hidden", !visible);
}

async function apiGet(url) {
  const resp = await fetch(url);
  if (!resp.ok) {
    let detail = `${resp.status} ${resp.statusText}`;
    try {
      const body = await resp.json();
      if (body.detail) detail = body.detail;
    } catch (_) {
      // ignore json parse failure
    }
    throw new Error(detail);
  }
  return resp.json();
}

function getPovSideForRound(roundNumber) {
  const rounds = state.gameRoundsData?.rounds || [];
  const r = rounds.find((item) => Number(item.round_number) === Number(roundNumber));
  if (!r || !state.povTeamId) return null;
  if (String(r.defender_team_id) === String(state.povTeamId)) return "defender";
  if (String(r.attacker_team_id) === String(state.povTeamId)) return "attacker";
  return null;
}

function updatePovSelectorUI() {
  const gd = state.gameRoundsData;
  if (!gd) return;

  const rd = state.roundData;
  const sideForTeam = (teamId) => {
    if (rd) {
      if (String(rd.attacker_team_id) === String(teamId)) return "attacker";
      if (String(rd.defender_team_id) === String(teamId)) return "defender";
    }
    const r = (gd.rounds || []).find((x) => Number(x.round_number) === Number(state.selectedRound)) || gd.rounds?.[0];
    if (r) {
      if (String(r.attacker_team_id) === String(teamId)) return "attacker";
      if (String(r.defender_team_id) === String(teamId)) return "defender";
    }
    return null;
  };

  const applyBtn = (btn, teamId, teamName) => {
    const side = sideForTeam(teamId);
    const sideLabel = side === "attacker" ? "ATK" : side === "defender" ? "DEF" : "";
    const isC9 = (teamName || "").toLowerCase().includes("cloud9");
    const isActive = String(state.povTeamId) === String(teamId);
    btn.dataset.teamId = String(teamId || "");
    btn.textContent = `${isC9 ? "★ " : ""}${teamName || "Team"}${sideLabel ? ` (${sideLabel})` : ""}`;
    btn.className = `pov-btn${isActive ? " active" : ""}${side ? ` side-${side === "attacker" ? "atk" : "def"}` : ""}`;
  };

  applyBtn(dom.btnPovTeam1, gd.team1_id, gd.team1_name);
  applyBtn(dom.btnPovTeam2, gd.team2_id, gd.team2_name);

  if (rd) {
    dom.sbAtkWrap.classList.toggle("pov-active", rd.pov_side === "attacker");
    dom.sbDefWrap.classList.toggle("pov-active", rd.pov_side === "defender");
  }
}

async function setPovTeam(teamId) {
  if (!state.selectedMatch || !teamId || String(teamId) === String(state.povTeamId)) return;
  stopPlayback();
  state.povTeamId = String(teamId);
  const keepFrameIdx = state.frameIdx;
  const { series_id, game_id } = state.selectedMatch;

  setLoading(true, "Switching Team POV & recomputing turning points...");
  try {
    const roundsData = await apiGet(
      `/api/match/${series_id}/game/${game_id}/rounds?pov_team_id=${encodeURIComponent(state.povTeamId)}`
    );
    state.gameRoundsData = roundsData;
    renderRoundRibbon(roundsData.rounds || []);

    if (state.selectedRound !== null) {
      for (const el of dom.roundRibbon.querySelectorAll(".round-pill")) {
        el.classList.toggle("active", Number(el.dataset.round) === Number(state.selectedRound));
      }
      await selectRound(state.selectedRound, keepFrameIdx);
    } else {
      updatePovSelectorUI();
    }
  } catch (err) {
    dom.currentEventLabel.textContent = `Error switching POV: ${err.message}`;
  } finally {
    setLoading(false);
  }
}

// ── Initialization & Data Loading ───────────────────────────────────────
async function loadModelInfo() {
  try {
    const info = await apiGet("/api/model-info");
    if (info.model_loaded) {
      const m = info.test_metrics_calibrated || {};
      const s = info.split_summary || {};
      const auc = m.roc_auc ? m.roc_auc.toFixed(3) : "—";
      const brier = m.brier_score ? m.brier_score.toFixed(3) : "—";
      const series = s.total_series || "—";
      dom.modelBadgeText.textContent = `LightGBM+Iso · AUC ${auc} · Brier ${brier} · ${series} Series`;
      dom.statusDot.classList.remove("error");
    } else {
      dom.modelBadgeText.textContent = "Model artifacts missing";
      dom.statusDot.classList.add("error");
    }
  } catch (err) {
    dom.modelBadgeText.textContent = "Backend unreachable";
    dom.statusDot.classList.add("error");
  }
}

async function loadMatches(autoSelectFirst = false) {
  const params = new URLSearchParams();
  if (state.cloud9Only) params.set("cloud9_only", "true");
  if (state.teamFilter.trim()) params.set("team", state.teamFilter.trim());
  if (state.mapFilter) params.set("map", state.mapFilter);
  params.set("limit", "250");

  try {
    const data = await apiGet(`/api/matches?${params.toString()}`);
    state.matches = data.matches || [];

    // Populate map filter once
    if (state.availableMaps.length === 0 && Array.isArray(data.available_maps)) {
      state.availableMaps = data.available_maps;
      dom.selectMap.innerHTML = `<option value="">All Maps (${state.availableMaps.length})</option>`;
      for (const mp of state.availableMaps) {
        const opt = document.createElement("option");
        opt.value = mp;
        opt.textContent = mp.charAt(0).toUpperCase() + mp.slice(1);
        dom.selectMap.appendChild(opt);
      }
    }

    dom.selectMatch.innerHTML = "";
    if (state.matches.length === 0) {
      const opt = document.createElement("option");
      opt.value = "";
      opt.textContent = "No matching VCT games found";
      dom.selectMatch.appendChild(opt);
      return;
    }

    for (const m of state.matches) {
      const opt = document.createElement("option");
      opt.value = `${m.series_id}::${m.game_id}`;
      const prefix = m.is_cloud9 ? "★ " : "";
      opt.textContent = `${prefix}${m.team1_name} vs ${m.team2_name} · ${m.map_label} (${m.team1_score}-${m.team2_score}) [${m.event}]`;
      dom.selectMatch.appendChild(opt);
    }

    if (autoSelectFirst && state.matches.length > 0) {
      // Prefer series 2748746 (NRG vs Cloud9 Fracture) if in list, else first match
      const preferred =
        state.matches.find((m) => m.series_id === "2748746") || state.matches[0];
      dom.selectMatch.value = `${preferred.series_id}::${preferred.game_id}`;
      await selectMatch(preferred);
    }
  } catch (err) {
    dom.selectMatch.innerHTML = `<option value="">Error: ${err.message}</option>`;
  }
}

async function selectMatch(matchObj) {
  stopPlayback();
  state.selectedMatch = matchObj;
  state.povTeamId = null;
  setLoading(true, `Streaming ${matchObj.team1_name} vs ${matchObj.team2_name} (${matchObj.map_label})...`);

  try {
    const data = await apiGet(`/api/match/${matchObj.series_id}/game/${matchObj.game_id}/rounds`);
    state.gameRoundsData = data;
    state.povTeamId = data.default_pov_team_id || data.pov_team_id || data.team1_id;
    dom.eventLabel.textContent = `${data.event}${data.stage ? " · " + data.stage : ""}`;
    dom.scoreSummary.textContent = `${data.team1_name} ${data.team1_score}–${data.team2_score} ${data.team2_name} · ${data.map_label}`;
    renderRoundRibbon(data.rounds || []);
    updatePovSelectorUI();

    // Auto-select the most dramatic round (highest blunders + brilliants, then max_swing)
    const rounds = data.rounds || [];
    if (rounds.length > 0) {
      const dramatic =
        [...rounds].sort((a, b) => (b.blunders + b.brilliants) - (a.blunders + a.brilliants) || b.max_swing - a.max_swing)[0];
      await selectRound(dramatic.round_number);
    }
  } catch (err) {
    dom.currentEventLabel.textContent = `Error loading match: ${err.message}`;
  } finally {
    setLoading(false);
  }
}

function renderRoundRibbon(rounds) {
  const povName = state.gameRoundsData?.pov_team_name || "POV";
  dom.roundRibbon.innerHTML = "";
  for (const r of rounds) {
    if (r.round_number === 13 || r.round_number === 25) {
      const div = document.createElement("div");
      div.className = "round-divider";
      div.title = r.round_number === 13 ? "Halftime Side Swap" : "Overtime";
      dom.roundRibbon.appendChild(div);
    }
    const btn = document.createElement("button");
    btn.className = `round-pill ${r.winner_side === "attacker" ? "win-atk" : "win-def"}`;
    btn.dataset.round = String(r.round_number);
    const povSideLbl = r.pov_side === "defender" ? "DEF" : "ATK";
    btn.title = `Round ${r.round_number} (${r.score}) · ${povName} (${povSideLbl}) — ${r.winner} won via ${r.win_type_label} | ${r.brilliants} Brilliant, ${r.blunders} Blunder`;

    const dots = [];
    if (r.brilliants > 0) dots.push(`<span class="mini-dot brilliant"></span>`);
    if (r.blunders > 0) dots.push(`<span class="mini-dot blunder"></span>`);
    btn.innerHTML = `<span>R${r.round_number}</span><div class="round-pill-dots">${dots.join("")}</div>`;
    btn.addEventListener("click", () => selectRound(r.round_number));
    dom.roundRibbon.appendChild(btn);
  }
}

async function selectRound(roundNumber, preserveFrameIdx = 0) {
  if (!state.selectedMatch) return;
  stopPlayback();
  state.selectedRound = roundNumber;

  for (const el of dom.roundRibbon.querySelectorAll(".round-pill")) {
    el.classList.toggle("active", Number(el.dataset.round) === Number(roundNumber));
  }

  setLoading(true, `Analyzing Round ${roundNumber} with LightGBM + SHAP...`);
  try {
    const { series_id, game_id } = state.selectedMatch;
    const povSide = getPovSideForRound(roundNumber);
    const qs = povSide ? `?pov=${encodeURIComponent(povSide)}` : "";
    const data = await apiGet(`/api/match/${series_id}/game/${game_id}/round/${roundNumber}${qs}`);
    state.roundData = data;
    if (data.pov_team_id) state.povTeamId = String(data.pov_team_id);

    const maxIdx = Math.max(0, (data.timeline || []).length - 1);
    const targetIdx = Math.max(0, Math.min(maxIdx, preserveFrameIdx));
    state.frameIdx = targetIdx;

    setupScrubber(data);
    renderRoundMeta(data);
    updatePovSelectorUI();
    renderFeed();
    jumpToFrame(targetIdx);
  } catch (err) {
    dom.currentEventLabel.textContent = `Error loading round: ${err.message}`;
  } finally {
    setLoading(false);
  }
}

function renderRoundMeta(data) {
  dom.sbAtkName.textContent = data.attacker_name || "Attackers";
  dom.sbDefName.textContent = data.defender_name || "Defenders";
  dom.sbAtkScore.textContent = String(data.attacker_score);
  dom.sbDefScore.textContent = String(data.defender_score);
  dom.sbRoundLabel.textContent = `ROUND ${data.round_number} · ${data.map_label.toUpperCase()}`;
  dom.minimapMapName.textContent = `${data.map_label.toUpperCase()} · TACTICAL RADAR`;
  dom.rosterAtkTitle.textContent = `ATTACKERS · ${data.attacker_name.toUpperCase()}`;
  dom.rosterDefTitle.textContent = `DEFENDERS · ${data.defender_name.toUpperCase()}`;

  const povTag = data.pov_side === "defender" ? "DEF" : "ATK";
  dom.chartTitle.textContent = `WIN PROBABILITY · ${(data.pov_team_name || "POV").toUpperCase()} (${povTag})`;

  dom.roundOutcomePill.textContent = `${data.winner} won · ${data.win_type_label}`;
  dom.roundOutcomePill.className = `outcome-pill ${data.winner_side === "attacker" ? "atk" : "def"}`;

  const sc = data.summary_counts || {};
  dom.tpCount.textContent = String((data.turning_points || []).length);
  dom.allCount.textContent = String((data.timeline || []).length);
  dom.swingSummary.innerHTML =
    `<span style="color:var(--brilliant)" title="Brilliant plays (≥+20% high-impact)">!! ${sc.brilliants || 0}</span>` +
    `<span style="color:var(--good)" title="Good plays (+10% to +20%)">! ${sc.goods || 0}</span>` +
    `<span style="color:var(--blunder)" title="Blunders (≤-15% high-impact)">?? ${sc.blunders || 0}</span>` +
    `<span style="color:var(--inaccuracy)" title="Inaccuracies (-8% to -15%)">?! ${sc.inaccuracies || 0}</span>`;
}

function setupScrubber(data) {
  const frames = data.timeline || [];
  const maxIdx = Math.max(0, frames.length - 1);
  dom.scrubber.min = "0";
  dom.scrubber.max = String(maxIdx);
  dom.scrubber.value = "0";

  dom.scrubberMarkers.innerHTML = "";
  if (maxIdx === 0) return;

  for (const f of frames) {
    let cls = null;
    if (f.move_tag === "blunder") cls = "blunder";
    else if (f.move_tag === "brilliant") cls = "brilliant";
    else if (f.event_type === "player-completed-plantBomb") cls = "plant";
    if (!cls) continue;

    const tick = document.createElement("div");
    tick.className = `scrubber-tick ${cls}`;
    tick.style.left = `${(f.idx / maxIdx) * 100}%`;
    dom.scrubberMarkers.appendChild(tick);
  }
}

// ── Frame Rendering ─────────────────────────────────────────────────────
function jumpToFrame(idx) {
  const frames = state.roundData?.timeline || [];
  if (frames.length === 0) return;
  const clamped = Math.max(0, Math.min(frames.length - 1, idx));
  state.frameIdx = clamped;
  dom.scrubber.value = String(clamped);

  const frame = frames[clamped];
  renderScoreboardFrame(frame);
  renderEvalBar(frame);
  renderMinimap(frame);
  renderRosters(frame);
  renderWinProbChart();
  renderShapBreakdown(frame);
  highlightFeedItem(clamped);

  dom.timeReadout.textContent = `${frame.t_sec.toFixed(1)}s / ${state.roundData.duration_sec.toFixed(1)}s`;
}

function renderScoreboardFrame(frame) {
  dom.sbAtkStats.textContent = `${frame.alive_atk} alive · ${frame.ehp_atk} eHP · $${frame.loadout_atk.toLocaleString()}`;
  dom.sbDefStats.textContent = `${frame.alive_def} alive · ${frame.ehp_def} eHP · $${frame.loadout_def.toLocaleString()}`;

  const isPlanted = frame.spike_state === "planted";
  dom.sbClock.textContent = formatClock(frame.time_remaining);
  dom.sbClock.classList.toggle("planted", isPlanted);

  if (frame.spike_defusing) {
    dom.sbSpikePill.textContent = frame.spike_half_defused ? "DEFUSING (HALF)" : "DEFUSING SPIKE";
    dom.sbSpikePill.className = "spike-pill defusing";
  } else if (isPlanted) {
    dom.sbSpikePill.textContent = frame.spike_half_defused ? "SPIKE PLANTED · 50%" : "SPIKE PLANTED";
    dom.sbSpikePill.className = "spike-pill planted";
  } else if (frame.spike_state === "dropped") {
    dom.sbSpikePill.textContent = "SPIKE DROPPED";
    dom.sbSpikePill.className = "spike-pill dropped";
  } else {
    dom.sbSpikePill.textContent = "SPIKE CARRIED";
    dom.sbSpikePill.className = "spike-pill carried";
  }
}

function renderEvalBar(frame) {
  const povSide = state.roundData?.pov_side || "attacker";
  const isAtkPov = povSide === "attacker";
  const povProb = frame.pov_win_prob !== undefined ? frame.pov_win_prob : frame.atk_win_prob;
  const oppProb = 1.0 - povProb;

  const topCls = isAtkPov ? "atk" : "def";
  const botCls = isAtkPov ? "def" : "atk";

  dom.evalTopTag.textContent = isAtkPov ? "ATK" : "DEF";
  dom.evalTopTag.className = `side-tag ${topCls}`;
  dom.evalTopPct.textContent = formatPct(povProb);
  dom.evalTopPct.className = `eval-pct ${topCls}`;

  dom.evalBotTag.textContent = isAtkPov ? "DEF" : "ATK";
  dom.evalBotTag.className = `side-tag ${botCls}`;
  dom.evalBotPct.textContent = formatPct(oppProb);
  dom.evalBotPct.className = `eval-pct ${botCls}`;

  dom.evalTrack.className = `eval-track opp-${botCls}`;
  dom.evalFillTop.className = `eval-fill-top side-${topCls}`;
  dom.evalFillTop.style.height = `${Math.max(2, Math.min(98, povProb * 100))}%`;

  if (Math.abs(frame.delta_p) >= 0.04) {
    dom.evalDeltaBadge.textContent = formatDeltaPct(frame.delta_p);
    dom.evalDeltaBadge.className = `eval-delta-badge ${frame.delta_p >= 0 ? "pos" : "neg"}`;
    dom.evalDeltaBadge.classList.remove("hidden");
  } else {
    dom.evalDeltaBadge.classList.add("hidden");
  }
}

function renderRosters(frame) {
  const atkPlayers = frame.players.filter((p) => p.side === "attacker");
  const defPlayers = frame.players.filter((p) => p.side === "defender");

  const renderList = (el, list) => {
    el.innerHTML = list
      .map((p) => {
        const hpPct = Math.max(0, Math.min(100, p.hp));
        const lowCls = hpPct <= 35 ? "low" : "";
        const spikeTag = p.has_spike ? `<span class="spike-inline" title="Carrying Spike">◆</span>` : "";
        const ultTag = p.alive && p.ultimate_ready ? `<span class="ult-pip">ULT</span>` : "";
        return `
          <div class="roster-row ${p.alive ? "" : "dead"}">
            <div class="player-ident">
              <span class="agent-chip">${p.agent.slice(0, 4).toUpperCase()}</span>
              <span class="player-name">${p.name}</span>
              ${spikeTag}
              ${ultTag}
            </div>
            <span class="weapon-tag">${p.alive ? p.weapon : "ELIM"}</span>
            <div class="vitals">
              <div class="hp-bar-mini"><div class="hp-bar-fill ${lowCls}" style="width:${p.alive ? hpPct : 0}%"></div></div>
              <span>${p.alive ? `${p.hp}${p.armor > 0 ? "+" + p.armor : ""}` : "0"}</span>
              <span style="color:var(--text-muted)">·${p.utility_charges}u</span>
            </div>
          </div>
        `;
      })
      .join("");
  };

  renderList(dom.rosterAtkList, atkPlayers);
  renderList(dom.rosterDefList, defPlayers);
}

// ── 2D Tactical Minimap Canvas (Official Riot Minimaps + Exact Projection) ──
async function loadMapMeta() {
  try {
    state.mapMeta = await apiGet("/static/assets/maps/maps_meta.json");
  } catch (_) {
    state.mapMeta = {};
  }
}

function ensureMapImage(mapKey) {
  if (!mapKey) return null;
  const key = mapKey.toLowerCase();
  const meta = state.mapMeta?.[key];
  if (!meta || !meta.image_url) return null;

  if (!state.mapImages[key]) {
    const img = new Image();
    img._failed = false;
    img.onload = () => {
      const curFrame = state.roundData?.timeline?.[state.frameIdx];
      if (curFrame && (state.roundData?.map || "").toLowerCase() === key) {
        renderMinimap(curFrame);
      }
    };
    img.onerror = () => {
      img._failed = true;
    };
    img.src = meta.image_url;
    state.mapImages[key] = img;
  }
  return state.mapImages[key];
}

function isMapImageReady(mapKey) {
  const key = (mapKey || "").toLowerCase();
  const img = state.mapImages[key];
  return Boolean(img && img.complete && img.naturalWidth > 0 && !img._failed);
}

function getMinimapLayout(w, h, useOfficial) {
  const pad = useOfficial ? 12 : 34;
  const boxSize = Math.max(100, Math.min(w, h) - pad * 2);
  const boxX = (w - boxSize) / 2;
  const boxY = (h - boxSize) / 2;
  return { pad, boxX, boxY, boxSize };
}

function projectToMinimap(rawX, rawY, normX, normY, mapKey, layout, useOfficial) {
  const key = (mapKey || "").toLowerCase();
  const meta = state.mapMeta?.[key];
  if (
    useOfficial &&
    meta &&
    rawX !== null &&
    rawX !== undefined &&
    rawY !== null &&
    rawY !== undefined
  ) {
    // Official Riot VALORANT world-to-minimap transform:
    // u = raw_y * xMultiplier + xScalarToAdd
    // v = raw_x * yMultiplier + yScalarToAdd
    const u = rawY * meta.xMultiplier + meta.xScalarToAdd;
    const v = rawX * meta.yMultiplier + meta.yScalarToAdd;
    return {
      cx: layout.boxX + u * layout.boxSize,
      cy: layout.boxY + v * layout.boxSize,
    };
  }

  // Graceful fallback to GRID map.bounds normalized coordinates
  const nx = normX !== null && normX !== undefined ? normX : 0.5;
  const ny = normY !== null && normY !== undefined ? normY : 0.5;
  return {
    cx: layout.boxX + nx * layout.boxSize,
    cy: layout.boxY + (1 - ny) * layout.boxSize,
  };
}

function renderMinimap(frame) {
  const canvas = dom.minimapCanvas;
  const dpr = window.devicePixelRatio || 1;
  const rect = canvas.getBoundingClientRect();
  const w = Math.max(300, Math.round(rect.width));
  const h = Math.max(300, Math.round(rect.height));

  if (canvas.width !== w * dpr || canvas.height !== h * dpr) {
    canvas.width = w * dpr;
    canvas.height = h * dpr;
  }

  const ctx = canvas.getContext("2d");
  ctx.save();
  ctx.scale(dpr, dpr);

  // Dark radar background
  const bg = ctx.createRadialGradient(w * 0.5, h * 0.5, 20, w * 0.5, h * 0.5, w * 0.65);
  bg.addColorStop(0, "#101a2b");
  bg.addColorStop(1, "#06090f");
  ctx.fillStyle = bg;
  ctx.fillRect(0, 0, w, h);

  const mapKey = (state.roundData?.map || "").toLowerCase();
  const meta = state.mapMeta?.[mapKey] || null;
  const mapImg = ensureMapImage(mapKey);
  const useOfficial = Boolean(meta && isMapImageReady(mapKey));
  const layout = getMinimapLayout(w, h, useOfficial);

  if (useOfficial && mapImg) {
    // Subtle coordinate grid behind official minimap
    ctx.strokeStyle = "rgba(148, 163, 184, 0.05)";
    ctx.lineWidth = 1;
    const gridN = 8;
    for (let i = 0; i <= gridN; i++) {
      const gx = layout.boxX + (layout.boxSize * i) / gridN;
      const gy = layout.boxY + (layout.boxSize * i) / gridN;
      ctx.beginPath();
      ctx.moveTo(gx, layout.boxY);
      ctx.lineTo(gx, layout.boxY + layout.boxSize);
      ctx.stroke();
      ctx.beginPath();
      ctx.moveTo(layout.boxX, gy);
      ctx.lineTo(layout.boxX + layout.boxSize, gy);
      ctx.stroke();
    }

    // Draw official Riot 2D minimap floorplan
    ctx.save();
    ctx.globalAlpha = 0.88;
    ctx.drawImage(mapImg, layout.boxX, layout.boxY, layout.boxSize, layout.boxSize);
    ctx.restore();

    // Draw subtle bombsite callout badges (A, B, C)
    if (Array.isArray(meta.sites)) {
      ctx.font = "700 13px Rajdhani, sans-serif";
      ctx.textAlign = "center";
      ctx.textBaseline = "middle";
      for (const site of meta.sites) {
        const sx = layout.boxX + site.u * layout.boxSize;
        const sy = layout.boxY + site.v * layout.boxSize;
        ctx.beginPath();
        ctx.arc(sx, sy, 11, 0, Math.PI * 2);
        ctx.fillStyle = "rgba(9, 13, 20, 0.62)";
        ctx.fill();
        ctx.strokeStyle = "rgba(251, 191, 36, 0.5)";
        ctx.lineWidth = 1.2;
        ctx.stroke();
        ctx.fillStyle = "rgba(251, 191, 36, 0.92)";
        ctx.fillText(String(site.label || "").toUpperCase(), sx, sy + 0.5);
      }
    }
  } else {
    // Fallback tactical grid when official map image is unavailable
    ctx.strokeStyle = "rgba(148, 163, 184, 0.08)";
    ctx.lineWidth = 1;
    const gridN = 8;
    for (let i = 0; i <= gridN; i++) {
      const gx = layout.boxX + (layout.boxSize * i) / gridN;
      const gy = layout.boxY + (layout.boxSize * i) / gridN;
      ctx.beginPath();
      ctx.moveTo(gx, layout.boxY);
      ctx.lineTo(gx, layout.boxY + layout.boxSize);
      ctx.stroke();
      ctx.beginPath();
      ctx.moveTo(layout.boxX, gy);
      ctx.lineTo(layout.boxX + layout.boxSize, gy);
      ctx.stroke();
    }

    ctx.strokeStyle = "rgba(148, 163, 184, 0.22)";
    ctx.lineWidth = 1.5;
    ctx.strokeRect(layout.boxX, layout.boxY, layout.boxSize, layout.boxSize);

    ctx.fillStyle = "rgba(148, 163, 184, 0.06)";
    ctx.font = `700 ${Math.round(w * 0.11)}px Rajdhani, sans-serif`;
    ctx.textAlign = "center";
    ctx.textBaseline = "middle";
    ctx.fillText((state.roundData?.map_label || "").toUpperCase(), w / 2, h / 2);
  }

  // Draw Spike beacon (dropped or planted)
  if (frame.spike_pos) {
    const { cx: sx, cy: sy } = projectToMinimap(
      frame.spike_pos.raw_x,
      frame.spike_pos.raw_y,
      frame.spike_pos.x,
      frame.spike_pos.y,
      mapKey,
      layout,
      useOfficial
    );
    if (frame.spike_state === "planted") {
      // Blast / site control ring
      ctx.beginPath();
      ctx.arc(sx, sy, 30, 0, Math.PI * 2);
      ctx.fillStyle = "rgba(255, 70, 85, 0.14)";
      ctx.fill();
      ctx.strokeStyle = "rgba(255, 70, 85, 0.72)";
      ctx.setLineDash([5, 4]);
      ctx.lineWidth = 1.6;
      ctx.stroke();
      ctx.setLineDash([]);

      if (frame.spike_defusing) {
        ctx.beginPath();
        ctx.arc(sx, sy, 20, 0, Math.PI * 2);
        ctx.strokeStyle = "#14e2c2";
        ctx.lineWidth = 3;
        ctx.stroke();
      }

      // Spike diamond
      ctx.save();
      ctx.translate(sx, sy);
      ctx.rotate(Math.PI / 4);
      ctx.fillStyle = "#ff4655";
      ctx.strokeStyle = "#fff";
      ctx.lineWidth = 1.8;
      ctx.fillRect(-6.5, -6.5, 13, 13);
      ctx.strokeRect(-6.5, -6.5, 13, 13);
      ctx.restore();
    } else if (frame.spike_state === "dropped") {
      ctx.save();
      ctx.translate(sx, sy);
      ctx.rotate(Math.PI / 4);
      ctx.fillStyle = "#fbbf24";
      ctx.strokeStyle = "#090d14";
      ctx.lineWidth = 1.5;
      ctx.fillRect(-6, -6, 12, 12);
      ctx.strokeRect(-6, -6, 12, 12);
      ctx.restore();
    }
  }

  // Draw eliminated players first (crisp X markers with dark backing)
  for (const p of frame.players) {
    if (p.alive) continue;
    const { cx, cy } = projectToMinimap(
      p.raw_x,
      p.raw_y,
      p.x,
      p.y,
      mapKey,
      layout,
      useOfficial
    );
    const col = p.side === "attacker" ? "rgba(255, 70, 85, 0.55)" : "rgba(20, 226, 194, 0.55)";
    ctx.strokeStyle = "rgba(9, 13, 20, 0.8)";
    ctx.lineWidth = 4;
    ctx.beginPath();
    ctx.moveTo(cx - 5, cy - 5);
    ctx.lineTo(cx + 5, cy + 5);
    ctx.moveTo(cx + 5, cy - 5);
    ctx.lineTo(cx - 5, cy + 5);
    ctx.stroke();

    ctx.strokeStyle = col;
    ctx.lineWidth = 2;
    ctx.beginPath();
    ctx.moveTo(cx - 5, cy - 5);
    ctx.lineTo(cx + 5, cy + 5);
    ctx.moveTo(cx + 5, cy - 5);
    ctx.lineTo(cx - 5, cy + 5);
    ctx.stroke();
  }

  // Draw alive players with HP/Armor ring & agent initials
  for (const p of frame.players) {
    if (!p.alive) continue;
    const { cx, cy } = projectToMinimap(
      p.raw_x,
      p.raw_y,
      p.x,
      p.y,
      mapKey,
      layout,
      useOfficial
    );
    const isAtk = p.side === "attacker";
    const baseColor = isAtk ? "#ff4655" : "#14e2c2";

    // Gold halo if carrying spike
    if (p.has_spike) {
      ctx.beginPath();
      ctx.arc(cx, cy, 16, 0, Math.PI * 2);
      ctx.strokeStyle = "#fbbf24";
      ctx.lineWidth = 2.2;
      ctx.stroke();
    }

    // Outer HP ring track
    ctx.beginPath();
    ctx.arc(cx, cy, 12.5, 0, Math.PI * 2);
    ctx.strokeStyle = "rgba(9, 13, 20, 0.92)";
    ctx.lineWidth = 3.8;
    ctx.stroke();

    // Active HP arc
    const hpFrac = Math.max(0, Math.min(1, p.hp / 100));
    ctx.beginPath();
    ctx.arc(cx, cy, 12.5, -Math.PI / 2, -Math.PI / 2 + hpFrac * Math.PI * 2);
    ctx.strokeStyle = hpFrac > 0.35 ? "#f8fafc" : "#fbbf24";
    ctx.lineWidth = 2.5;
    ctx.stroke();

    // Inner player body
    ctx.beginPath();
    ctx.arc(cx, cy, 9, 0, Math.PI * 2);
    ctx.fillStyle = baseColor;
    ctx.fill();

    // Agent 2-letter code
    ctx.fillStyle = isAtk ? "#ffffff" : "#051916";
    ctx.font = "700 8.5px JetBrains Mono, monospace";
    ctx.textAlign = "center";
    ctx.textBaseline = "middle";
    ctx.fillText((p.agent || "?").slice(0, 2).toUpperCase(), cx, cy + 0.5);

    // Compact outlined player name below marker (legible over bright floorplan lines)
    ctx.font = "600 10px Inter, sans-serif";
    ctx.lineWidth = 3;
    ctx.strokeStyle = "rgba(6, 9, 15, 0.92)";
    ctx.lineJoin = "round";
    ctx.strokeText(p.name, cx, cy + 20);
    ctx.fillStyle = "#f8fafc";
    ctx.fillText(p.name, cx, cy + 20);
  }

  ctx.restore();
}

function handleMinimapHover(evt) {
  const frames = state.roundData?.timeline || [];
  const frame = frames[state.frameIdx];
  if (!frame) return;

  const rect = dom.minimapCanvas.getBoundingClientRect();
  const mx = evt.clientX - rect.left;
  const my = evt.clientY - rect.top;
  const w = rect.width;
  const h = rect.height;

  const mapKey = (state.roundData?.map || "").toLowerCase();
  const useOfficial = Boolean(state.mapMeta?.[mapKey] && isMapImageReady(mapKey));
  const layout = getMinimapLayout(w, h, useOfficial);

  let closest = null;
  let bestDist = 20;
  for (const p of frame.players) {
    const { cx, cy } = projectToMinimap(
      p.raw_x,
      p.raw_y,
      p.x,
      p.y,
      mapKey,
      layout,
      useOfficial
    );
    const d = Math.hypot(mx - cx, my - cy);
    if (d < bestDist) {
      bestDist = d;
      closest = { player: p, cx, cy };
    }
  }

  if (!closest) {
    dom.minimapTooltip.classList.add("hidden");
    return;
  }

  const p = closest.player;
  const sideCol = p.side === "attacker" ? "var(--atk)" : "var(--def)";
  dom.minimapTooltip.innerHTML = `
    <div style="font-weight:700;color:${sideCol}">${p.name} · ${p.agent}</div>
    <div>Status: <b>${p.alive ? `${p.hp} HP / ${p.armor} Armor` : "Eliminated"}</b></div>
    <div>Weapon: <b>${p.weapon}</b> ($${p.loadout_value.toLocaleString()})</div>
    <div>Utility: ${p.utility_charges} charges${p.ultimate_ready ? " · <b style='color:var(--spike)'>ULT READY</b>" : ""}</div>
  `;
  const left = Math.min(w - 175, Math.max(8, closest.cx + 14));
  const top = Math.min(h - 90, Math.max(8, closest.cy - 20));
  dom.minimapTooltip.style.left = `${left}px`;
  dom.minimapTooltip.style.top = `${top}px`;
  dom.minimapTooltip.classList.remove("hidden");
}

// ── Win Probability Line Chart ──────────────────────────────────────────
function renderWinProbChart() {
  const data = state.roundData;
  const frames = data?.timeline || [];
  const canvas = dom.winprobCanvas;
  const dpr = window.devicePixelRatio || 1;
  const rect = canvas.getBoundingClientRect();
  const w = Math.max(300, Math.round(rect.width));
  const h = Math.max(160, Math.round(rect.height));

  if (canvas.width !== w * dpr || canvas.height !== h * dpr) {
    canvas.width = w * dpr;
    canvas.height = h * dpr;
  }

  const ctx = canvas.getContext("2d");
  ctx.save();
  ctx.scale(dpr, dpr);
  ctx.clearRect(0, 0, w, h);

  const padL = 36;
  const padR = 14;
  const padT = 14;
  const padB = 22;
  const plotW = w - padL - padR;
  const plotH = h - padT - padB;

  if (frames.length === 0) {
    ctx.restore();
    return;
  }

  const maxT = Math.max(1, data.duration_sec || frames[frames.length - 1].t_sec || 1);
  const toX = (t) => padL + (t / maxT) * plotW;
  const toY = (p) => padT + (1 - p) * plotH;

  // Post-plant shaded background
  if (data.plant_t_sec !== null && data.plant_t_sec !== undefined) {
    const px = toX(data.plant_t_sec);
    ctx.fillStyle = "rgba(255, 70, 85, 0.06)";
    ctx.fillRect(px, padT, w - padR - px, plotH);
    ctx.strokeStyle = "rgba(251, 191, 36, 0.55)";
    ctx.setLineDash([4, 4]);
    ctx.lineWidth = 1.2;
    ctx.beginPath();
    ctx.moveTo(px, padT);
    ctx.lineTo(px, padT + plotH);
    ctx.stroke();
    ctx.setLineDash([]);
  }

  // Horizontal grid lines (0%, 25%, 50%, 75%, 100%)
  ctx.font = "500 10px JetBrains Mono, monospace";
  ctx.textAlign = "right";
  ctx.textBaseline = "middle";
  for (const pct of [0, 0.25, 0.5, 0.75, 1.0]) {
    const y = toY(pct);
    ctx.strokeStyle = pct === 0.5 ? "rgba(241, 245, 249, 0.26)" : "rgba(148, 163, 184, 0.08)";
    ctx.lineWidth = pct === 0.5 ? 1.2 : 1;
    ctx.beginPath();
    ctx.moveTo(padL, y);
    ctx.lineTo(w - padR, y);
    ctx.stroke();
    ctx.fillStyle = "rgba(148, 163, 184, 0.75)";
    ctx.fillText(`${Math.round(pct * 100)}%`, padL - 6, y);
  }

  // Time axis labels
  ctx.textAlign = "center";
  ctx.textBaseline = "top";
  const ticks = 4;
  for (let i = 0; i <= ticks; i++) {
    const t = (maxT * i) / ticks;
    ctx.fillStyle = "rgba(148, 163, 184, 0.65)";
    ctx.fillText(`${t.toFixed(0)}s`, toX(t), padT + plotH + 6);
  }

  // Store point coordinates for click hit-testing (POV-aligned win probability)
  const isDefPov = data.pov_side === "defender";
  state.chartPoints = frames.map((f) => {
    const p = f.pov_win_prob !== undefined ? f.pov_win_prob : f.atk_win_prob;
    return {
      idx: f.idx,
      x: toX(f.t_sec),
      y: toY(p),
      tag: f.move_tag,
    };
  });

  // Gradient area fill under curve (top = POV side color, bottom = opponent side color)
  const areaGrad = ctx.createLinearGradient(0, padT, 0, padT + plotH);
  areaGrad.addColorStop(0, isDefPov ? "rgba(20, 226, 194, 0.30)" : "rgba(255, 70, 85, 0.32)");
  areaGrad.addColorStop(0.5, "rgba(148, 163, 184, 0.04)");
  areaGrad.addColorStop(1, isDefPov ? "rgba(255, 70, 85, 0.26)" : "rgba(20, 226, 194, 0.25)");

  ctx.beginPath();
  ctx.moveTo(state.chartPoints[0].x, toY(0.5));
  for (const pt of state.chartPoints) ctx.lineTo(pt.x, pt.y);
  ctx.lineTo(state.chartPoints[state.chartPoints.length - 1].x, toY(0.5));
  ctx.closePath();
  ctx.fillStyle = areaGrad;
  ctx.fill();

  // Main probability curve
  ctx.beginPath();
  state.chartPoints.forEach((pt, i) => {
    if (i === 0) ctx.moveTo(pt.x, pt.y);
    else ctx.lineTo(pt.x, pt.y);
  });
  ctx.strokeStyle = "#f8fafc";
  ctx.lineWidth = 2;
  ctx.stroke();

  // Clickable Blunder / Brilliant markers
  for (const pt of state.chartPoints) {
    if (pt.tag !== "blunder" && pt.tag !== "brilliant") continue;
    const isBril = pt.tag === "brilliant";
    ctx.beginPath();
    ctx.arc(pt.x, pt.y, 6, 0, Math.PI * 2);
    ctx.fillStyle = isBril ? "#22d3ee" : "#ff4655";
    ctx.fill();
    ctx.strokeStyle = "#090d14";
    ctx.lineWidth = 1.5;
    ctx.stroke();

    ctx.fillStyle = "#090d14";
    ctx.font = "700 8px JetBrains Mono, monospace";
    ctx.textAlign = "center";
    ctx.textBaseline = "middle";
    ctx.fillText(isBril ? "!!" : "??", pt.x, pt.y + 0.5);
  }

  // Active playhead
  const cur = state.chartPoints[state.frameIdx];
  if (cur) {
    ctx.strokeStyle = "rgba(255, 255, 255, 0.7)";
    ctx.lineWidth = 1.5;
    ctx.beginPath();
    ctx.moveTo(cur.x, padT);
    ctx.lineTo(cur.x, padT + plotH);
    ctx.stroke();

    ctx.beginPath();
    ctx.arc(cur.x, cur.y, 4.5, 0, Math.PI * 2);
    ctx.fillStyle = "#ffffff";
    ctx.fill();
  }

  ctx.restore();
}

function handleChartClick(evt) {
  if (!state.chartPoints.length) return;
  const rect = dom.winprobCanvas.getBoundingClientRect();
  const mx = evt.clientX - rect.left;
  const my = evt.clientY - rect.top;

  // Prefer clicking directly on a blunder/brilliant marker first
  let bestIdx = 0;
  let bestDist = Infinity;
  for (const pt of state.chartPoints) {
    if (pt.tag === "blunder" || pt.tag === "brilliant") {
      const d = Math.hypot(mx - pt.x, my - pt.y);
      if (d < 14 && d < bestDist) {
        bestDist = d;
        bestIdx = pt.idx;
      }
    }
  }
  if (bestDist < Infinity) {
    jumpToFrame(bestIdx);
    return;
  }

  // Otherwise snap to nearest X timestamp
  for (const pt of state.chartPoints) {
    const dx = Math.abs(mx - pt.x);
    if (dx < bestDist) {
      bestDist = dx;
      bestIdx = pt.idx;
    }
  }
  jumpToFrame(bestIdx);
}

// ── SHAP Tactical Breakdown ─────────────────────────────────────────────
function renderShapBreakdown(frame) {
  const rd = state.roundData || {};
  const povName = rd.pov_team_name || (rd.pov_side === "defender" ? "DEF" : "ATK");
  const povProb = frame.pov_win_prob !== undefined ? frame.pov_win_prob : frame.atk_win_prob;
  const badge = moveBadgeInfo(frame.move_tag);

  dom.shapCardTitle.textContent =
    frame.shap_mode === "delta" ? "WHY EVAL SHIFTED (ΔSHAP)" : "STATE DRIVERS (SHAP)";

  dom.currentMoveBadge.textContent =
    frame.move_tag ? `${badge.text} ${formatDeltaPct(frame.delta_p)}` : "LIVE EVAL";
  dom.currentMoveBadge.className = `move-badge ${badge.cls}`;

  dom.currentEventTime.textContent = `t = ${frame.t_sec.toFixed(1)}s`;
  dom.currentEventProb.textContent = `P(${povName}) = ${formatPct(povProb)}`;
  dom.currentEventDelta.textContent = `ΔP = ${formatDeltaPct(frame.delta_p)}`;
  const deltaPillCls =
    frame.delta_p >= 0.2 ? "pos" : frame.delta_p >= 0.08 ? "good" : frame.delta_p <= -0.08 ? "neg" : "";
  dom.currentEventDelta.className = `mono-pill${deltaPillCls ? " " + deltaPillCls : ""}`;
  dom.currentEventLabel.textContent = frame.event_label;

  const factors = frame.top_shap_factors || [];
  if (factors.length === 0) {
    dom.shapFactorsList.innerHTML = `<div class="empty-state">No SHAP attributions available.</div>`;
    return;
  }

  const maxAbs = Math.max(0.2, ...factors.map((f) => Math.abs(f.shap_value)));
  dom.shapFactorsList.innerHTML = factors
    .map((f) => {
      const helps = f.helps_pov !== undefined ? f.helps_pov : f.shap_value >= 0;
      const cls = helps ? "pos" : "neg";
      const widthPct = Math.min(50, (Math.abs(f.shap_value) / maxAbs) * 50);
      const signScore = f.shap_value >= 0 ? `+${f.shap_value.toFixed(3)}` : f.shap_value.toFixed(3);
      const unit = f.is_delta ? "ΔSHAP" : "SHAP";
      return `
        <div class="shap-row">
          <div class="shap-row-top">
            <div>
              <span class="shap-label">${f.label}</span>
              <span class="shap-val-chip"> · ${f.value}</span>
            </div>
            <span class="shap-score ${cls}">${signScore} ${unit}</span>
          </div>
          <div class="shap-bar-track">
            <div class="shap-bar-mid"></div>
            <div class="shap-bar-fill ${cls}" style="width:${widthPct}%"></div>
          </div>
          <div class="shap-expl">${f.explanation}</div>
        </div>
      `;
    })
    .join("");
}

// ── Event & Turning Points Feed ─────────────────────────────────────────
function renderFeed() {
  const data = state.roundData;
  if (!data) return;

  const isTurning = state.feedTab === "turning";
  const items = isTurning
    ? (data.turning_points || []).map((tp) => ({
        idx: tp.frame_idx,
        t_sec: tp.t_sec,
        event_label: tp.event_label,
        move_tag: tp.move_tag,
        pov_win_prob: tp.pov_win_prob !== undefined ? tp.pov_win_prob : tp.atk_win_prob,
        delta_p: tp.delta_p,
        reason: tp.top_shap_factors?.[0]?.explanation || "",
      }))
    : (data.timeline || []).map((f) => ({
        idx: f.idx,
        t_sec: f.t_sec,
        event_label: f.event_label,
        move_tag: f.move_tag,
        pov_win_prob: f.pov_win_prob !== undefined ? f.pov_win_prob : f.atk_win_prob,
        delta_p: f.delta_p,
        reason: f.top_shap_factors?.[0]?.explanation || "",
      }));

  if (items.length === 0) {
    dom.eventFeed.innerHTML = `<div class="empty-state">${
      isTurning
        ? "No high-impact Blunders (≤−15%) or Brilliants (≥+20%) in this round — switch to All Events to inspect every play."
        : "No live frames recorded for this round."
    }</div>`;
    return;
  }

  dom.eventFeed.innerHTML = items
    .map((item) => {
      const b = moveBadgeInfo(item.move_tag);
      const badgeHtml = item.move_tag
        ? `<span class="move-badge ${b.cls}" style="font-size:10px;padding:1px 6px">${b.short} ${item.move_tag.toUpperCase()}</span>`
        : "";
      const deltaCls =
        item.move_tag === "brilliant"
          ? "pos"
          : item.move_tag === "good" || item.delta_p >= 0.1
            ? "good"
            : item.move_tag === "blunder" || item.delta_p <= -0.15
              ? "neg"
              : item.delta_p <= -0.08
                ? "warn"
                : "";
      return `
        <div class="feed-item" data-idx="${item.idx}">
          <div class="feed-time">${item.t_sec.toFixed(1)}s</div>
          <div class="feed-main">
            <div class="feed-title">${badgeHtml}<span>${item.event_label}</span></div>
            <div class="feed-reason">${item.reason}</div>
          </div>
          <div class="feed-prob">
            <span>${formatPct(item.pov_win_prob)}</span>
            <span class="feed-delta ${deltaCls}">${formatDeltaPct(item.delta_p)}</span>
          </div>
        </div>
      `;
    })
    .join("");

  for (const row of dom.eventFeed.querySelectorAll(".feed-item")) {
    row.addEventListener("click", () => jumpToFrame(Number(row.dataset.idx)));
  }
  highlightFeedItem(state.frameIdx);
}

function highlightFeedItem(idx) {
  for (const row of dom.eventFeed.querySelectorAll(".feed-item")) {
    const active = Number(row.dataset.idx) === idx;
    row.classList.toggle("active", active);
    if (active) {
      row.scrollIntoView({ block: "nearest", behavior: "smooth" });
    }
  }
}

// ── Playback Controls ───────────────────────────────────────────────────
function startPlayback() {
  const frames = state.roundData?.timeline || [];
  if (frames.length <= 1) return;
  if (state.frameIdx >= frames.length - 1) {
    jumpToFrame(0);
  }
  state.playing = true;
  dom.btnPlay.textContent = "⏸ Pause";
  dom.btnPlay.classList.add("playing");
  scheduleNextFrame();
}

function stopPlayback() {
  state.playing = false;
  if (state.playTimer) {
    clearTimeout(state.playTimer);
    state.playTimer = null;
  }
  dom.btnPlay.textContent = "▶ Play";
  dom.btnPlay.classList.remove("playing");
}

function scheduleNextFrame() {
  if (!state.playing) return;
  const frames = state.roundData?.timeline || [];
  if (state.frameIdx >= frames.length - 1) {
    stopPlayback();
    return;
  }
  const curT = frames[state.frameIdx].t_sec;
  const nextT = frames[state.frameIdx + 1].t_sec;
  const dtMs = Math.max(180, Math.min(1800, ((nextT - curT) * 1000) / state.playSpeed));
  state.playTimer = setTimeout(() => {
    jumpToFrame(state.frameIdx + 1);
    scheduleNextFrame();
  }, dtMs);
}

function jumpTurningPoint(direction) {
  const tps = state.roundData?.turning_points || [];
  if (tps.length === 0) return;
  if (direction > 0) {
    const next = tps.find((tp) => tp.frame_idx > state.frameIdx) || tps[0];
    jumpToFrame(next.frame_idx);
  } else {
    const prev = [...tps].reverse().find((tp) => tp.frame_idx < state.frameIdx) || tps[tps.length - 1];
    jumpToFrame(prev.frame_idx);
  }
}

// ── Event Listeners ─────────────────────────────────────────────────────
let teamDebounce = null;

dom.btnC9Toggle.addEventListener("click", () => {
  state.cloud9Only = !state.cloud9Only;
  dom.btnC9Toggle.classList.toggle("active", state.cloud9Only);
  loadMatches(true);
});

dom.inputTeam.addEventListener("input", () => {
  clearTimeout(teamDebounce);
  teamDebounce = setTimeout(() => {
    state.teamFilter = dom.inputTeam.value;
    loadMatches(false);
  }, 260);
});

dom.selectMap.addEventListener("change", () => {
  state.mapFilter = dom.selectMap.value;
  loadMatches(false);
});

dom.selectMatch.addEventListener("change", () => {
  const val = dom.selectMatch.value;
  if (!val) return;
  const [sid, gid] = val.split("::");
  const match = state.matches.find((m) => m.series_id === sid && m.game_id === gid);
  if (match) selectMatch(match);
});

dom.btnPovTeam1.addEventListener("click", () => {
  setPovTeam(dom.btnPovTeam1.dataset.teamId);
});

dom.btnPovTeam2.addEventListener("click", () => {
  setPovTeam(dom.btnPovTeam2.dataset.teamId);
});

dom.scrubber.addEventListener("input", () => {
  stopPlayback();
  jumpToFrame(Number(dom.scrubber.value));
});

dom.btnPlay.addEventListener("click", () => {
  if (state.playing) stopPlayback();
  else startPlayback();
});

dom.btnPrevFrame.addEventListener("click", () => {
  stopPlayback();
  jumpToFrame(state.frameIdx - 1);
});

dom.btnNextFrame.addEventListener("click", () => {
  stopPlayback();
  jumpToFrame(state.frameIdx + 1);
});

dom.btnPrevTp.addEventListener("click", () => {
  stopPlayback();
  jumpTurningPoint(-1);
});

dom.btnNextTp.addEventListener("click", () => {
  stopPlayback();
  jumpTurningPoint(1);
});

dom.selectSpeed.addEventListener("change", () => {
  state.playSpeed = Number(dom.selectSpeed.value) || 1.0;
});

dom.tabTurning.addEventListener("click", () => {
  state.feedTab = "turning";
  dom.tabTurning.classList.add("active");
  dom.tabAll.classList.remove("active");
  renderFeed();
});

dom.tabAll.addEventListener("click", () => {
  state.feedTab = "all";
  dom.tabAll.classList.add("active");
  dom.tabTurning.classList.remove("active");
  renderFeed();
});

dom.winprobCanvas.addEventListener("click", handleChartClick);
dom.minimapCanvas.addEventListener("mousemove", handleMinimapHover);
dom.minimapCanvas.addEventListener("mouseleave", () => dom.minimapTooltip.classList.add("hidden"));

window.addEventListener("resize", () => {
  if (state.roundData?.timeline?.[state.frameIdx]) {
    renderMinimap(state.roundData.timeline[state.frameIdx]);
    renderWinProbChart();
  }
});

window.addEventListener("keydown", (evt) => {
  if (evt.target && ["INPUT", "SELECT", "TEXTAREA"].includes(evt.target.tagName)) return;
  if (evt.code === "Space") {
    evt.preventDefault();
    if (state.playing) stopPlayback();
    else startPlayback();
  } else if (evt.key === "ArrowLeft") {
    evt.preventDefault();
    stopPlayback();
    jumpToFrame(state.frameIdx - 1);
  } else if (evt.key === "ArrowRight") {
    evt.preventDefault();
    stopPlayback();
    jumpToFrame(state.frameIdx + 1);
  } else if (evt.key === "[") {
    stopPlayback();
    jumpTurningPoint(-1);
  } else if (evt.key === "]") {
    stopPlayback();
    jumpTurningPoint(1);
  }
});

// Boot
(async function init() {
  await Promise.all([loadModelInfo(), loadMapMeta()]);
  await loadMatches(true);
})();
