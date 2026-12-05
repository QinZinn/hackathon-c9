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

    populateLiveMatchSelect(state.matches);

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
  if (liveState.activeTab === "live") {
    renderLiveSparkline();
  }
});

window.addEventListener("keydown", (evt) => {
  if (liveState.activeTab !== "review") return;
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

// ════════════════════════════════════════════════════════════════════════
// Stage 4B: Live VCT Broadcast Mode (WebSocket + Sparkline + OBS Overlay)
// ════════════════════════════════════════════════════════════════════════

const liveState = {
  activeTab: "review", // "review" | "live"
  ws: null,
  streaming: false,
  currentRound: null,
  sparkline: [], // { t_sec, pov_win_prob, pov_side, move_tag, delta_p }
  ticker: [],
  videoObjectUrl: null,
};

const liveDom = {
  btnModeReview: document.getElementById("btn-mode-review"),
  btnModeLive: document.getElementById("btn-mode-live"),
  reviewControls: document.getElementById("review-controls"),
  roundRibbonWrap: document.getElementById("round-ribbon-wrap"),
  reviewWorkspace: document.getElementById("review-workspace"),
  liveWorkspace: document.getElementById("live-workspace"),

  statusPill: document.getElementById("live-status-pill"),
  modeSelect: document.getElementById("live-mode-select"),
  povSelect: document.getElementById("live-pov-select"),
  speedSelect: document.getElementById("live-speed-select"),
  gridControls: document.getElementById("live-grid-controls"),
  matchSelect: document.getElementById("live-match-select"),
  startRound: document.getElementById("live-start-round"),
  sourceControls: document.getElementById("live-source-controls"),
  sourceLabel: document.getElementById("live-source-label"),
  sourceInput: document.getElementById("live-source-input"),
  leftSide: document.getElementById("live-left-side"),
  fpsSelect: document.getElementById("live-fps-select"),
  btnToggle: document.getElementById("btn-live-toggle"),
  videoFileWrap: document.getElementById("live-video-file-wrap"),
  videoFileInput: document.getElementById("live-video-file"),
  btnCopyOverlay: document.getElementById("btn-copy-overlay"),
  btnOpenOverlay: document.getElementById("btn-open-overlay"),

  videoPreview: document.getElementById("live-video-preview"),
  simHud: document.getElementById("live-sim-hud"),
  simAtkName: document.getElementById("sim-atk-name"),
  simAtkScore: document.getElementById("sim-atk-score"),
  simDefName: document.getElementById("sim-def-name"),
  simDefScore: document.getElementById("sim-def-score"),
  simRoundMeta: document.getElementById("sim-round-meta"),
  simClock: document.getElementById("sim-clock"),
  simSpikeBadge: document.getElementById("sim-spike-badge"),
  simAtkPips: document.getElementById("sim-atk-pips"),
  simDefPips: document.getElementById("sim-def-pips"),
  simAtkMetrics: document.getElementById("sim-atk-metrics"),
  simDefMetrics: document.getElementById("sim-def-metrics"),
  simMapBadge: document.getElementById("sim-map-badge"),
  simHeadline: document.getElementById("sim-headline"),
  simSubline: document.getElementById("sim-subline"),
  simSourcePill: document.getElementById("sim-source-pill"),
  simModelPill: document.getElementById("sim-model-pill"),

  evalTopTag: document.getElementById("live-eval-top-tag"),
  evalTopPct: document.getElementById("live-eval-top-pct"),
  evalBotTag: document.getElementById("live-eval-bot-tag"),
  evalBotPct: document.getElementById("live-eval-bot-pct"),
  evalTrack: document.getElementById("live-eval-track"),
  evalFillTop: document.getElementById("live-eval-fill-top"),
  evalDeltaBadge: document.getElementById("live-eval-delta-badge"),

  moveBadge: document.getElementById("live-move-badge"),
  povTeam: document.getElementById("live-pov-team"),
  povPct: document.getElementById("live-pov-pct"),
  deltaChip: document.getElementById("live-delta-chip"),
  eventLabel: document.getElementById("live-event-label"),
  topDriver: document.getElementById("live-top-driver"),
  chipAlive: document.getElementById("live-chip-alive"),
  chipEhp: document.getElementById("live-chip-ehp"),
  chipUlts: document.getElementById("live-chip-ults"),
  chipSpike: document.getElementById("live-chip-spike"),

  sparklineTitle: document.getElementById("live-sparkline-title"),
  sparklineCanvas: document.getElementById("live-sparkline-canvas"),
  tickerCount: document.getElementById("live-ticker-count"),
  tickerList: document.getElementById("live-ticker-list"),
};

function populateLiveMatchSelect(matches) {
  if (!liveDom.matchSelect || !Array.isArray(matches) || matches.length === 0) return;
  const prevVal = liveDom.matchSelect.value;
  liveDom.matchSelect.innerHTML = "";
  for (const m of matches.slice(0, 120)) {
    const opt = document.createElement("option");
    opt.value = `${m.series_id}|${m.game_id}`;
    const prefix = m.is_cloud9 ? "★ " : "";
    opt.textContent = `${prefix}${m.team1_name} vs ${m.team2_name} · ${m.map_label} (Series ${m.series_id})`;
    liveDom.matchSelect.appendChild(opt);
  }
  if (prevVal && [...liveDom.matchSelect.options].some((o) => o.value === prevVal)) {
    liveDom.matchSelect.value = prevVal;
  } else {
    const c9Demo = [...liveDom.matchSelect.options].find((o) => o.value.startsWith("2748746|"));
    if (c9Demo) liveDom.matchSelect.value = c9Demo.value;
  }
  updateOverlayLinks();
}

async function loadBroadcastInfo() {
  if (!liveDom.simModelPill) return;
  try {
    const info = await apiGet("/api/broadcast-info");
    if (info.model_loaded) {
      const m = info.test_metrics_calibrated || {};
      const auc = m.roc_auc ? m.roc_auc.toFixed(3) : "—";
      const brier = m.brier_score ? m.brier_score.toFixed(3) : "—";
      liveDom.simModelPill.textContent = `BROADCAST-LITE · AUC ${auc} · BRIER ${brier}`;
    } else {
      liveDom.simModelPill.textContent = "BROADCAST-LITE MODEL MISSING";
    }
  } catch (_) {
    liveDom.simModelPill.textContent = "BROADCAST-LITE OFFLINE";
  }
}

function buildLiveQueryParams() {
  const mode = liveDom.modeSelect.value || "grid";
  const params = new URLSearchParams();
  params.set("mode", mode);
  params.set("speed", liveDom.speedSelect.value || "1");
  if (liveDom.povSelect.value) params.set("pov", liveDom.povSelect.value);

  if (mode === "grid") {
    const [sid, gid] = (liveDom.matchSelect.value || "2748746|").split("|");
    params.set("series_id", sid || "2748746");
    if (gid) params.set("game_id", gid);
    params.set("round", String(Math.max(1, Number(liveDom.startRound.value) || 1)));
  } else {
    if (liveDom.sourceInput.value.trim()) {
      params.set("source", liveDom.sourceInput.value.trim());
    }
    params.set("left_side", liveDom.leftSide.value || "auto");
    params.set("fps", liveDom.fpsSelect.value || "2");
  }
  return params;
}

function updateOverlayLinks() {
  const qs = buildLiveQueryParams().toString();
  const relUrl = `/overlay?${qs}`;
  if (liveDom.btnOpenOverlay) liveDom.btnOpenOverlay.href = relUrl;
  return `${window.location.origin}${relUrl}`;
}

function setLiveModeInputsVisibility() {
  const mode = liveDom.modeSelect.value || "grid";
  const isGrid = mode === "grid";
  liveDom.gridControls.classList.toggle("hidden", !isGrid);
  liveDom.sourceControls.classList.toggle("hidden", isGrid);
  liveDom.videoFileWrap.classList.toggle("hidden", mode !== "video");
  if (mode === "video") {
    liveDom.sourceLabel.textContent = "Local Video File Path (Server-Readable .mp4)";
    liveDom.sourceInput.placeholder = "/path/to/vct_broadcast_clip.mp4";
    liveDom.simSourcePill.textContent = "MODE: LOCAL VIDEO HUD READER";
  } else if (mode === "url") {
    liveDom.sourceLabel.textContent = "Live Stream / VOD URL (YouTube or Twitch via yt-dlp)";
    liveDom.sourceInput.placeholder = "https://www.youtube.com/watch?v=...";
    liveDom.simSourcePill.textContent = "MODE: LIVE URL (YT-DLP + OPENCV)";
  } else {
    liveDom.simSourcePill.textContent = "MODE: GRID REPLAY SIMULATOR";
  }
  if (isGrid && liveDom.videoPreview) {
    liveDom.videoPreview.classList.add("hidden");
    liveDom.simHud.classList.remove("hidden");
  }
  updateOverlayLinks();
}

function setAppTab(tab) {
  liveState.activeTab = tab;
  const isLive = tab === "live";

  liveDom.btnModeReview.classList.toggle("active", !isLive);
  liveDom.btnModeReview.setAttribute("aria-selected", String(!isLive));
  liveDom.btnModeLive.classList.toggle("active", isLive);
  liveDom.btnModeLive.classList.toggle("live-active", isLive);
  liveDom.btnModeLive.setAttribute("aria-selected", String(isLive));

  liveDom.reviewControls.classList.toggle("hidden", isLive);
  liveDom.roundRibbonWrap.classList.toggle("hidden", isLive);
  liveDom.reviewWorkspace.classList.toggle("hidden", isLive);
  liveDom.liveWorkspace.classList.toggle("hidden", !isLive);

  if (isLive) {
    stopPlayback();
    setLiveModeInputsVisibility();
    renderSimPips(5, 5);
    renderLiveSparkline();
  } else {
    stopLiveStream();
    if (state.roundData?.timeline?.[state.frameIdx]) {
      renderMinimap(state.roundData.timeline[state.frameIdx]);
      renderWinProbChart();
    }
  }
}

function setLiveStatus(statusKey, label) {
  liveDom.statusPill.className = `live-status-pill ${statusKey}`;
  liveDom.statusPill.textContent = label;
}

function renderSimPips(aliveAtk, aliveDef) {
  if (!liveDom.simAtkPips || !liveDom.simDefPips) return;
  liveDom.simAtkPips.innerHTML = "";
  liveDom.simDefPips.innerHTML = "";
  for (let i = 0; i < 5; i += 1) {
    const a = document.createElement("span");
    a.className = `sim-pip atk${i < aliveAtk ? " alive" : ""}`;
    liveDom.simAtkPips.appendChild(a);

    const d = document.createElement("span");
    d.className = `sim-pip def${i < aliveDef ? " alive" : ""}`;
    liveDom.simDefPips.appendChild(d);
  }
}

function stopLiveStream() {
  if (liveState.ws) {
    try {
      liveState.ws.close();
    } catch (_) {
      // ignore close errors
    }
    liveState.ws = null;
  }
  liveState.streaming = false;
  if (liveDom.btnToggle) {
    liveDom.btnToggle.textContent = "▶ Start Live Eval";
    liveDom.btnToggle.classList.remove("streaming");
  }
  if (liveDom.statusPill && liveDom.statusPill.textContent !== "ERROR") {
    setLiveStatus("idle", "IDLE");
  }
}

function startLiveStream() {
  stopLiveStream();
  const params = buildLiveQueryParams();
  const mode = params.get("mode");
  if ((mode === "video" || mode === "url") && !params.get("source")) {
    setLiveStatus("error", "MISSING SOURCE");
    liveDom.eventLabel.textContent = "Enter a local .mp4 path or YouTube/Twitch URL first.";
    return;
  }

  liveState.currentRound = null;
  liveState.sparkline = [];
  liveState.ticker = [];
  liveDom.tickerList.innerHTML = `<div class="empty-state">Connecting to live broadcast feed...</div>`;
  liveDom.tickerCount.textContent = "0 events";
  renderLiveSparkline();

  const proto = window.location.protocol === "https:" ? "wss:" : "ws:";
  const wsUrl = `${proto}//${window.location.host}/ws/live?${params.toString()}`;
  updateOverlayLinks();

  setLiveStatus("connecting", "CONNECTING");
  liveDom.btnToggle.textContent = "■ Stop Live Eval";
  liveDom.btnToggle.classList.add("streaming");
  liveState.streaming = true;

  const ws = new WebSocket(wsUrl);
  liveState.ws = ws;

  ws.onopen = () => {
    setLiveStatus("live", "● LIVE");
    if (!liveDom.videoPreview.classList.contains("hidden")) {
      liveDom.videoPreview.play().catch(() => {});
    }
  };

  ws.onmessage = (evt) => {
    try {
      const msg = JSON.parse(evt.data);
      if (msg.type === "eval_tick") {
        handleLiveTick(msg);
      } else if (msg.type === "status") {
        if (msg.status === "ended") {
          setLiveStatus("idle", "ENDED");
          liveDom.btnToggle.textContent = "▶ Start Live Eval";
          liveDom.btnToggle.classList.remove("streaming");
          liveState.streaming = false;
        }
      } else if (msg.type === "error") {
        setLiveStatus("error", "ERROR");
        liveDom.eventLabel.textContent = msg.detail || "Live stream error.";
        liveDom.simHeadline.textContent = msg.detail || "Stream error";
      }
    } catch (_) {
      // ignore malformed messages
    }
  };

  ws.onerror = () => {
    setLiveStatus("error", "WS ERROR");
  };

  ws.onclose = () => {
    if (liveState.ws === ws) {
      liveState.ws = null;
      liveState.streaming = false;
      liveDom.btnToggle.textContent = "▶ Start Live Eval";
      liveDom.btnToggle.classList.remove("streaming");
      if (liveDom.statusPill.textContent === "● LIVE" || liveDom.statusPill.textContent === "CONNECTING") {
        setLiveStatus("idle", "DISCONNECTED");
      }
    }
  };
}

function handleLiveTick(msg) {
  const povSide = msg.pov_side || "attacker";
  const oppSide = povSide === "attacker" ? "defender" : "attacker";
  const povProb = Number(msg.pov_win_prob ?? msg.atk_win_prob ?? 0.5);
  const oppProb = 1 - povProb;
  const delta = Number(msg.delta_p ?? 0);

  // Reset sparkline on round transition
  if (liveState.currentRound !== msg.round_number) {
    liveState.currentRound = msg.round_number;
    liveState.sparkline = [];
    pushLiveTicker({
      round: msg.round_number,
      t_sec: msg.t_sec,
      tag: null,
      title: `Round ${msg.round_number} Live · ${msg.attacker_name} (ATK) vs ${msg.defender_name} (DEF)`,
      driver: `${msg.map_label || "Broadcast"} · Score ${msg.score_atk}-${msg.score_def}`,
      prob: povProb,
      delta: 0,
    });
  }

  liveState.sparkline.push({
    t_sec: Number(msg.t_sec || 0),
    pov_win_prob: povProb,
    pov_side: povSide,
    move_tag: msg.move_tag,
    delta_p: delta,
  });
  if (liveState.sparkline.length > 200) {
    liveState.sparkline.shift();
  }

  // 1. Update Simulated VCT Broadcast Monitor
  liveDom.simAtkName.textContent = msg.attacker_name || "Attackers";
  liveDom.simDefName.textContent = msg.defender_name || "Defenders";
  liveDom.simAtkScore.textContent = String(msg.score_atk ?? 0);
  liveDom.simDefScore.textContent = String(msg.score_def ?? 0);
  liveDom.simRoundMeta.textContent = `ROUND ${msg.round_number || 1} · ${String(msg.map_label || "LIVE").toUpperCase()}`;
  liveDom.simClock.textContent = formatClock(msg.time_remaining);
  liveDom.simSpikeBadge.textContent = msg.spike_planted ? "SPIKE PLANTED" : "PRE-PLANT";
  liveDom.simSpikeBadge.classList.toggle("planted", Boolean(msg.spike_planted));
  renderSimPips(Number(msg.alive_atk || 0), Number(msg.alive_def || 0));
  liveDom.simAtkMetrics.textContent = `${msg.alive_atk} alive · ${msg.ehp_atk} eHP · ${msg.ults_ready_atk} Ults`;
  liveDom.simDefMetrics.textContent = `${msg.alive_def} alive · ${msg.ehp_def} eHP · ${msg.ults_ready_def} Ults`;
  liveDom.simMapBadge.textContent = `${msg.map_label || "VCT LIVE"} · POV: ${msg.pov_team_name || povSide}`;
  liveDom.simHeadline.textContent = msg.event_label || `${msg.alive_atk}v${msg.alive_def}`;
  liveDom.simSubline.textContent = msg.top_driver || "";

  // 2. Update Live Vertical Eval Bar
  const topShort = (msg.pov_team_name || (povSide === "attacker" ? "ATK" : "DEF")).slice(0, 6).toUpperCase();
  const botShort = (msg.opponent_team_name || (oppSide === "attacker" ? "ATK" : "DEF")).slice(0, 6).toUpperCase();
  liveDom.evalTopTag.textContent = topShort;
  liveDom.evalTopTag.className = `side-tag ${povSide === "attacker" ? "atk" : "def"}`;
  liveDom.evalTopPct.textContent = formatPct(povProb);
  liveDom.evalTopPct.className = `eval-pct ${povSide === "attacker" ? "atk" : "def"}`;

  liveDom.evalBotTag.textContent = botShort;
  liveDom.evalBotTag.className = `side-tag ${oppSide === "attacker" ? "atk" : "def"}`;
  liveDom.evalBotPct.textContent = formatPct(oppProb);
  liveDom.evalBotPct.className = `eval-pct ${oppSide === "attacker" ? "atk" : "def"}`;

  liveDom.evalFillTop.style.height = `${Math.max(4, Math.min(96, povProb * 100))}%`;
  liveDom.evalFillTop.className = `eval-fill-top side-${povSide === "attacker" ? "atk" : "def"}`;
  liveDom.evalTrack.className = `eval-track opp-${oppSide === "attacker" ? "atk" : "def"}`;

  if (Math.abs(delta) >= 0.03) {
    liveDom.evalDeltaBadge.textContent = formatDeltaPct(delta);
    liveDom.evalDeltaBadge.className = `eval-delta-badge ${delta >= 0 ? "pos" : "neg"}`;
  } else {
    liveDom.evalDeltaBadge.classList.add("hidden");
  }

  // 3. Update Live Callout & ΔSHAP Card
  const badge = moveBadgeInfo(msg.move_tag);
  liveDom.moveBadge.textContent = badge.text;
  liveDom.moveBadge.className = `move-badge ${badge.cls}`;
  liveDom.povTeam.textContent = `${msg.pov_team_name || "POV"} (${povSide === "attacker" ? "ATK" : "DEF"})`;
  liveDom.povPct.textContent = formatPct(povProb);
  liveDom.deltaChip.textContent = `ΔP ${formatDeltaPct(delta)}`;
  liveDom.deltaChip.className = `live-delta-chip${delta >= 0.03 ? " pos" : delta <= -0.03 ? " neg" : ""}`;
  liveDom.eventLabel.textContent = msg.event_label || `${msg.alive_atk}v${msg.alive_def}`;
  liveDom.topDriver.textContent = `${msg.shap_mode === "delta" ? "ΔSHAP: " : "SHAP: "}${msg.top_driver || "—"}`;

  const ehpDiffPov = (Number(msg.ehp_atk || 0) - Number(msg.ehp_def || 0)) * (povSide === "attacker" ? 1 : -1);
  liveDom.chipAlive.textContent = `${msg.alive_atk}v${msg.alive_def}`;
  liveDom.chipEhp.textContent = `ΔeHP ${ehpDiffPov >= 0 ? "+" : ""}${ehpDiffPov}`;
  liveDom.chipUlts.textContent = `Ults ${msg.ults_ready_atk}-${msg.ults_ready_def}`;
  liveDom.chipSpike.textContent = msg.spike_planted ? "Spike Planted" : "Pre-Plant";

  // 4. Push notable swings/kills/plants to Live Ticker
  const isNotable =
    Boolean(msg.move_tag) ||
    Math.abs(delta) >= 0.08 ||
    ["player-killed-player", "player-completed-plantBomb", "player-completed-beginDefuseBomb"].includes(
      msg.event_type
    );
  if (isNotable) {
    pushLiveTicker({
      round: msg.round_number,
      t_sec: msg.t_sec,
      tag: msg.move_tag,
      title: msg.event_label || `${msg.alive_atk}v${msg.alive_def}`,
      driver: msg.top_driver || "",
      prob: povProb,
      delta,
    });
  }

  // 5. Redraw Real-Time Sparkline
  liveDom.sparklineTitle.textContent = `LIVE WIN PROBABILITY · R${msg.round_number || 1} (${msg.pov_team_name || povSide})`;
  renderLiveSparkline();
}

function pushLiveTicker(item) {
  liveState.ticker.unshift(item);
  if (liveState.ticker.length > 40) liveState.ticker.pop();
  liveDom.tickerCount.textContent = `${liveState.ticker.length} events`;

  liveDom.tickerList.innerHTML = "";
  for (const row of liveState.ticker) {
    const el = document.createElement("div");
    el.className = "feed-item";
    const badge = moveBadgeInfo(row.tag);
    const badgeHtml = row.tag ? `<span class="move-badge ${badge.cls}">${badge.short}</span>` : "";
    const deltaCls =
      row.tag === "brilliant"
        ? "pos"
        : row.tag === "good"
        ? "good"
        : row.tag === "blunder"
        ? "neg"
        : row.tag === "inaccuracy"
        ? "warn"
        : "";
    el.innerHTML = `
      <div class="feed-time">R${row.round} · ${Number(row.t_sec || 0).toFixed(0)}s</div>
      <div class="feed-main">
        <div class="feed-title">${badgeHtml}<span>${row.title}</span></div>
        <div class="feed-reason">${row.driver}</div>
      </div>
      <div class="feed-prob">
        <span>${formatPct(row.prob)}</span>
        <span class="feed-delta ${deltaCls}">${formatDeltaPct(row.delta)}</span>
      </div>
    `;
    liveDom.tickerList.appendChild(el);
  }
}

function renderLiveSparkline() {
  const canvas = liveDom.sparklineCanvas;
  if (!canvas) return;
  const ctx = canvas.getContext("2d");
  const dpr = Math.min(window.devicePixelRatio || 1, 2);
  const wrap = canvas.parentElement;
  const wrapStyle = wrap ? window.getComputedStyle(wrap) : null;
  const padX = wrapStyle
    ? (parseFloat(wrapStyle.paddingLeft) || 0) + (parseFloat(wrapStyle.paddingRight) || 0)
    : 0;
  const padY = wrapStyle
    ? (parseFloat(wrapStyle.paddingTop) || 0) + (parseFloat(wrapStyle.paddingBottom) || 0)
    : 0;
  const rawW = wrap ? wrap.clientWidth - padX : 540;
  const rawH = wrap ? wrap.clientHeight - padY : 166;
  const w = Math.max(280, Math.round(rawW > 0 ? rawW : 540));
  const h = Math.max(120, Math.min(220, Math.round(rawH > 0 ? rawH : 166)));
  const targetW = Math.round(w * dpr);
  const targetH = Math.round(h * dpr);
  if (canvas.width !== targetW || canvas.height !== targetH) {
    canvas.width = targetW;
    canvas.height = targetH;
  }
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  ctx.clearRect(0, 0, w, h);

  const pad = { top: 14, right: 16, bottom: 24, left: 38 };
  const plotW = w - pad.left - pad.right;
  const plotH = h - pad.top - pad.bottom;

  // Grid & 50% line
  ctx.strokeStyle = "rgba(148, 163, 184, 0.14)";
  ctx.lineWidth = 1;
  for (const pct of [0, 0.25, 0.5, 0.75, 1]) {
    const y = pad.top + plotH * (1 - pct);
    ctx.beginPath();
    if (pct === 0.5) ctx.setLineDash([4, 4]);
    else ctx.setLineDash([]);
    ctx.moveTo(pad.left, y);
    ctx.lineTo(pad.left + plotW, y);
    ctx.stroke();

    ctx.fillStyle = "rgba(148, 163, 184, 0.7)";
    ctx.font = "600 10px JetBrains Mono, monospace";
    ctx.textAlign = "right";
    ctx.fillText(`${Math.round(pct * 100)}%`, pad.left - 6, y + 3);
  }
  ctx.setLineDash([]);

  const pts = liveState.sparkline;
  if (!pts.length) {
    ctx.fillStyle = "rgba(148, 163, 184, 0.65)";
    ctx.font = "500 12px Inter, sans-serif";
    ctx.textAlign = "center";
    ctx.fillText("Waiting for live Broadcast-Lite stream...", pad.left + plotW / 2, pad.top + plotH / 2 + 4);
    return;
  }

  const lastSide = pts[pts.length - 1].pov_side || "attacker";
  const strokeColor = lastSide === "attacker" ? "#ff4655" : "#14e2c2";
  const fillTop = lastSide === "attacker" ? "rgba(255, 70, 85, 0.28)" : "rgba(20, 226, 194, 0.28)";
  const minT = pts[0].t_sec;
  const maxT = Math.max(minT + 15, pts[pts.length - 1].t_sec);
  const toX = (t) => pad.left + ((t - minT) / (maxT - minT)) * plotW;
  const toY = (p) => pad.top + plotH * (1 - Math.max(0, Math.min(1, p)));

  // Area fill
  const grad = ctx.createLinearGradient(0, pad.top, 0, pad.top + plotH);
  grad.addColorStop(0, fillTop);
  grad.addColorStop(1, "rgba(15, 23, 42, 0.0)");

  ctx.beginPath();
  ctx.moveTo(toX(pts[0].t_sec), pad.top + plotH);
  for (const pt of pts) ctx.lineTo(toX(pt.t_sec), toY(pt.pov_win_prob));
  ctx.lineTo(toX(pts[pts.length - 1].t_sec), pad.top + plotH);
  ctx.closePath();
  ctx.fillStyle = grad;
  ctx.fill();

  // Line
  ctx.beginPath();
  pts.forEach((pt, idx) => {
    const x = toX(pt.t_sec);
    const y = toY(pt.pov_win_prob);
    if (idx === 0) ctx.moveTo(x, y);
    else ctx.lineTo(x, y);
  });
  ctx.strokeStyle = strokeColor;
  ctx.lineWidth = 2.4;
  ctx.stroke();

  // Move markers
  for (const pt of pts) {
    if (!pt.move_tag) continue;
    const x = toX(pt.t_sec);
    const y = toY(pt.pov_win_prob);
    const col =
      pt.move_tag === "brilliant"
        ? "#22d3ee"
        : pt.move_tag === "good"
        ? "#34d399"
        : pt.move_tag === "blunder"
        ? "#ff4655"
        : "#f59e0b";
    ctx.beginPath();
    ctx.arc(x, y, 4.2, 0, Math.PI * 2);
    ctx.fillStyle = col;
    ctx.fill();
    ctx.strokeStyle = "#090d14";
    ctx.lineWidth = 1.5;
    ctx.stroke();
  }

  // Live pulse head
  const head = pts[pts.length - 1];
  ctx.beginPath();
  ctx.arc(toX(head.t_sec), toY(head.pov_win_prob), 4.5, 0, Math.PI * 2);
  ctx.fillStyle = "#fff";
  ctx.fill();
  ctx.strokeStyle = strokeColor;
  ctx.lineWidth = 2;
  ctx.stroke();
}

// Live Broadcast Event Listeners
if (liveDom.btnModeReview && liveDom.btnModeLive) {
  liveDom.btnModeReview.addEventListener("click", () => setAppTab("review"));
  liveDom.btnModeLive.addEventListener("click", () => setAppTab("live"));

  liveDom.modeSelect.addEventListener("change", setLiveModeInputsVisibility);
  [liveDom.povSelect, liveDom.speedSelect, liveDom.matchSelect, liveDom.startRound, liveDom.sourceInput, liveDom.leftSide, liveDom.fpsSelect].forEach(
    (ctrl) => {
      if (ctrl) ctrl.addEventListener("change", updateOverlayLinks);
      if (ctrl && ctrl.tagName === "INPUT") ctrl.addEventListener("input", updateOverlayLinks);
    }
  );

  liveDom.btnToggle.addEventListener("click", () => {
    if (liveState.streaming) stopLiveStream();
    else startLiveStream();
  });

  liveDom.btnCopyOverlay.addEventListener("click", async () => {
    const fullUrl = updateOverlayLinks();
    try {
      await navigator.clipboard.writeText(fullUrl);
      const orig = liveDom.btnCopyOverlay.textContent;
      liveDom.btnCopyOverlay.textContent = "✓ Copied OBS URL";
      setTimeout(() => {
        liveDom.btnCopyOverlay.textContent = orig;
      }, 1800);
    } catch (_) {
      window.prompt("OBS Browser Source URL:", fullUrl);
    }
  });

  liveDom.videoFileInput.addEventListener("change", (evt) => {
    const file = evt.target.files?.[0];
    if (!file) return;
    if (liveState.videoObjectUrl) URL.revokeObjectURL(liveState.videoObjectUrl);
    liveState.videoObjectUrl = URL.createObjectURL(file);
    liveDom.videoPreview.src = liveState.videoObjectUrl;
    liveDom.videoPreview.classList.remove("hidden");
    liveDom.simHud.classList.add("hidden");
  });
}

// Boot
(async function init() {
  await Promise.all([loadModelInfo(), loadBroadcastInfo(), loadMapMeta()]);
  await loadMatches(true);
  renderSimPips(5, 5);
})();
