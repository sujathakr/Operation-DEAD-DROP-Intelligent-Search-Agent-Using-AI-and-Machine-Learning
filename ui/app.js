/* Operation DEAD DROP – replay UI.
 * Plays back window.REPLAYS (recorded from the real agent by record_replay.py). */
(function () {
  "use strict";
  const SVGNS = "http://www.w3.org/2000/svg";
  const N = 8, C = 100;                       // 8x8 board, 100 svg units per cell
  const $ = (id) => document.getElementById(id);
  const key = (r, c) => r + "," + c;
  const cx = (col) => (col - 0.5) * C;        // col (1..8, may be fractional) -> x
  const cy = (row) => (N - row + 0.5) * C;    // row (1 = south/bottom) -> y
  const CLUSTER_COLORS = ["#5aa9ff", "#c084fc", "#34d399", "#fb7185", "#fbbf24", "#22d3ee"];

  const state = { map: "map_A", i: 0, phase: 5, playing: false, token: 0, layers: {}, hl: null, speed: 1 };
  let R, frames;

  const svg = $("board");
  const gCells = mk("g"), gHeat = mk("g"), gOver = mk("g"), gPath = mk("g"), gMark = mk("g"), gTok = mk("g");
  [gCells, gHeat, gOver, gPath, gMark, gTok].forEach((g) => svg.appendChild(g));
  const token = mk("g", { class: "token" });
  gTok.appendChild(token);

  function mk(tag, attrs, parent) {
    const e = document.createElementNS(SVGNS, tag);
    for (const k in attrs || {}) e.setAttribute(k, attrs[k]);
    if (parent) parent.appendChild(e);
    return e;
  }
  function txt(parent, x, y, s, attrs) {
    const t = mk("text", Object.assign({ x, y, "text-anchor": "middle", "font-family": "ui-monospace,Menlo,Consolas,monospace" }, attrs), parent);
    t.textContent = s;
    return t;
  }
  const parseCell = (s) => (s || "").replace(/[()\s]/g, "").split(",").map(Number);

  // ---------------------------------------------------------------- data
  function load(name) {
    state.map = name;
    R = window.REPLAYS[name];
    const S = R.steps;
    frames = S.length + 1;                    // one extra frame: the state after the last action
    state.i = 0; state.phase = 5; stop();
    $("scrub").max = frames - 1;
    buildTables();
    render();
  }

  // The state shown at frame i. The last frame is the outcome after the final action.
  function frame(i) {
    const S = R.steps;
    if (i < S.length) return S[i];
    const last = S[S.length - 1], f = R.final;
    return Object.assign({}, last, {
      pos: f.pos, last_result: f.result, alive: f.alive, has_file: f.has_file, left: f.left,
      decision: {}, notes: [], target_proof: [], step_proof: [], action: null, tremor: false, signal: "NONE", risk: {},
      visited: last.visited.includes(key(f.pos[0], f.pos[1])) ? last.visited : last.visited.concat(key(f.pos[0], f.pos[1])),
    });
  }

  // ---------------------------------------------------------------- board
  function drawBoard() {
    const i = state.i, F = frame(i), ph = state.phase, L = state.layers;
    [gCells, gHeat, gOver, gPath, gMark].forEach((g) => (g.textContent = ""));
    const visited = new Set(F.visited), safe = new Set(F.safe), mines = new Set(F.mines);
    const cands = new Set(F.file_cands);
    const readings = {};                       // what the agent felt on each visited cell
    for (let j = 0; j <= Math.min(i, R.steps.length - 1); j++) {
      const s = R.steps[j];
      readings[key(s.pos[0], s.pos[1])] = { tremor: s.tremor, signal: s.signal };
    }
    // file belief = ML prior restricted to the cells logic has not excluded, renormalised
    const fw = R.static.file_w; let tot = 0, mx = 0;
    cands.forEach((k) => (tot += fw[k]));
    cands.forEach((k) => (mx = Math.max(mx, fw[k] / (tot || 1))));
    const mp = R.static.mine_p; let mpMax = 0.0001;
    for (const k in mp) mpMax = Math.max(mpMax, mp[k]);

    for (let r = N; r >= 1; r--) for (let c = 1; c <= N; c++) {
      const k = key(r, c), x = (c - 1) * C, y = (N - r) * C;
      const isMine = mines.has(k), isV = visited.has(k), isS = safe.has(k);
      let fill = "#0c121b", stroke = "#1a2535", sd = "";
      if (isV) { fill = "rgba(61,219,192,.16)"; stroke = "#2fb9a2"; }
      else if (isMine) { fill = "rgba(255,77,94,.30)"; stroke = "#ff4d5e"; }
      else if (isS) { fill = "rgba(74,222,128,.07)"; stroke = "#2f8f56"; sd = "5 4"; }
      const rect = mk("rect", { x: x + 2, y: y + 2, width: C - 4, height: C - 4, rx: 8, fill, stroke, "stroke-width": 1.5, "stroke-dasharray": sd }, gCells);
      if (state.hl === k) { rect.setAttribute("stroke", "#fff"); rect.setAttribute("stroke-width", 3); }
      if (r === 1 && c === 1) txt(gCells, x + 50, y + 90, "MP", { fill: "#3ddbc0", "font-size": 13, "font-weight": 700 });
      txt(gCells, x + 14, y + 17, r + "," + c, { fill: "#34455b", "font-size": 10 });

      if (L.file && !isV && cands.has(k) && tot > 0) {
        const share = fw[k] / tot, a = Math.min(0.85, 0.08 + 0.8 * (share / (mx || 1)));
        mk("rect", { x: x + 4, y: y + 4, width: C - 8, height: C - 8, rx: 7, fill: "rgba(255,176,32," + a.toFixed(3) + ")" }, gHeat);
        if (share >= 0.02) txt(gHeat, x + 50, y + 58, Math.round(share * 100) + "%", { fill: "#fff", "font-size": 20, "font-weight": 700 });
      }
      if (L.mineprior && !isV) {
        const a = Math.min(0.8, mp[k] / mpMax * 0.75);
        mk("rect", { x: x + 4, y: y + 4, width: C - 8, height: C - 8, rx: 7, fill: "rgba(255,77,94," + a.toFixed(3) + ")" }, gHeat);
        if (mp[k] >= 0.1) txt(gHeat, x + 50, y + 58, mp[k].toFixed(2), { fill: "#fff", "font-size": 17, "font-weight": 700 });
      }
      if (L.risk && !isV && !isS && !isMine && F.risk && F.risk[k] !== undefined) {
        const v = F.risk[k], col = v > 0.3 ? "#ff4d5e" : v > 0.12 ? "#ffb020" : "#9fb3c8";
        txt(gOver, x + 50, y + 86, "risk " + v.toFixed(2), { fill: col, "font-size": 13, "font-weight": 600 });
      }
      if (isMine) txt(gOver, x + 50, y + 66, "✕", { fill: "#ff4d5e", "font-size": 44, "font-weight": 700 });

      const rd = readings[k];
      if (rd) {
        if (rd.tremor) txt(gOver, x + 84, y + 20, "≈", { fill: "#ffb020", "font-size": 22, "font-weight": 700 });
        const dots = rd.signal === "STRONG" ? "●●" : rd.signal === "WEAK" ? "●" : "";
        if (dots) txt(gOver, x + 50, y + 90, dots, { fill: "#ffb020", "font-size": 14 });
      }
      if (L.intel) {
        const rs = R.static.reports.filter((q) => q.row === r && q.col === c);
        rs.slice(0, 4).forEach((q, n) => {
          const col = q.claim === "MINE" ? "#ff4d5e" : q.claim === "CLEAR" ? "#4ade80" : "#ffb020";
          txt(gOver, x + 50, y + 34 + n * 14, q.claim[0] + " " + q.p.toFixed(2), { fill: col, "font-size": 12, "font-weight": 600 });
        });
      }
    }

    // SIGINT pings, DBSCAN clusters, listening posts
    if (L.pings) {
      const st = R.static;
      st.pings.forEach((p) => {
        const col = p.cluster >= 0 ? CLUSTER_COLORS[p.cluster % CLUSTER_COLORS.length] : "#8394a8";
        mk("circle", { cx: cx(p.x), cy: cy(p.y), r: 7, fill: p.cluster >= 0 ? col : "none", stroke: col, "stroke-width": 2, opacity: 0.9 }, gMark);
      });
      for (const k in st.centres) {
        const [x, y] = st.centres[k], col = CLUSTER_COLORS[+k % CLUSTER_COLORS.length];
        mk("circle", { cx: cx(x), cy: cy(y), r: 40, fill: "none", stroke: col, "stroke-width": 2, "stroke-dasharray": "6 5" }, gMark);
        txt(gMark, cx(x), cy(y) - 46, "cluster " + k, { fill: col, "font-size": 13, "font-weight": 700 });
      }
    }
    if (L.posts) {
      R.static.posts.forEach((p) => {
        mk("circle", { cx: cx(p.col), cy: cy(p.row), r: p.dist * C, fill: "rgba(90,169,255,.04)", stroke: "#5aa9ff", "stroke-width": 1.5, "stroke-dasharray": "4 6", opacity: 0.8 }, gMark);
        mk("path", { d: "M" + cx(p.col) + "," + (cy(p.row) - 14) + " l12,22 h-24 z", fill: "#5aa9ff", stroke: "#0a0e14", "stroke-width": 2 }, gMark);
        txt(gMark, cx(p.col), cy(p.row) + 28, p.id + " ≈" + p.dist.toFixed(1), { fill: "#9cc8ff", "font-size": 12, "font-weight": 700 });
      });
    }
    // hidden truth
    if (L.truth) {
      R.truth.mines.forEach((m) => {
        mk("circle", { cx: cx(m[1]), cy: cy(m[0]), r: 30, fill: "none", stroke: "#ff4d5e", "stroke-width": 2.5, "stroke-dasharray": "3 4" }, gMark);
        txt(gMark, cx(m[1]), cy(m[0]) + 8, "M", { fill: "#ff4d5e", "font-size": 24, "font-weight": 800 });
      });
      const f = R.truth.file;
      mk("rect", { x: (f[1] - 1) * C + 4, y: (N - f[0]) * C + 4, width: C - 8, height: C - 8, rx: 8, fill: "none", stroke: "#ffb020", "stroke-width": 3, "stroke-dasharray": "3 4" }, gMark);
      txt(gMark, cx(f[1]) + 30, cy(f[0]) - 26, "FILE", { fill: "#ffb020", "font-size": 13, "font-weight": 800 });
    }

    // path trail
    const S = R.steps, pts = [];
    for (let j = 0; j <= Math.min(i, S.length - 1); j++) pts.push({ p: S[j].pos, f: S[j].has_file });
    if (i >= S.length) pts.push({ p: R.final.pos, f: R.final.has_file });
    for (let j = 1; j < pts.length; j++) {
      mk("line", {
        x1: cx(pts[j - 1].p[1]), y1: cy(pts[j - 1].p[0]), x2: cx(pts[j].p[1]), y2: cy(pts[j].p[0]),
        stroke: pts[j - 1].f ? "#ffb020" : "#3ddbc0", "stroke-width": 4, "stroke-linecap": "round", opacity: 0.55,
      }, gPath);
    }

    // planning overlay: target star + dashed line to the aim
    if (ph >= 3 && ph <= 5 && i < S.length && F.decision && F.decision.aim && !F.has_file) {
      const aim = parseCell(F.decision.aim), tg = F.decision.target ? parseCell(F.decision.target) : null;
      if (tg) {
        txt(gMark, cx(tg[1]), cy(tg[0]) + 12, "★", { fill: "#ffb020", "font-size": 36 }).classList.add("pop");
      }
      mk("line", { x1: cx(F.pos[1]), y1: cy(F.pos[0]), x2: cx(aim[1]), y2: cy(aim[0]), stroke: "#fff", "stroke-width": 2.5, "stroke-dasharray": "8 6", class: "aim-line", opacity: 0.85 }, gMark);
      mk("rect", { x: (aim[1] - 1) * C + 6, y: (N - aim[0]) * C + 6, width: C - 12, height: C - 12, rx: 9, fill: "none", stroke: "#fff", "stroke-width": 2.5 }, gMark);
    }
    if (F.has_file && i < S.length) {
      mk("rect", { x: 2, y: (N - 1) * C + 2, width: C - 4, height: C - 4, rx: 8, fill: "none", stroke: "#ffb020", "stroke-width": 3, "stroke-dasharray": "6 4", class: "aim-line" }, gMark);
    }
    // perceive pulse around the agent
    if (ph === 0) mk("circle", { cx: cx(F.pos[1]), cy: cy(F.pos[0]), r: 14, fill: "none", stroke: "#3ddbc0", "stroke-width": 3, class: "ping-ring" }, gMark);
    if (ph === 0 && F.signal !== "NONE") mk("circle", { cx: cx(F.pos[1]), cy: cy(F.pos[0]), r: 14, fill: "none", stroke: "#ffb020", "stroke-width": 3, class: "ping-ring", style: "animation-delay:.35s" }, gMark);

    drawToken(F);
  }

  function drawToken(F) {
    const S = R.steps, i = state.i;
    let pos = F.pos;
    if (state.phase === 4 && state.moving && i < S.length && S[i].next_pos) pos = S[i].next_pos;
    token.setAttribute("style", "transform: translate(" + cx(pos[1]) + "px," + cy(pos[0]) + "px)");
    token.textContent = "";
    const dead = F.last_result === "MINE" || !F.alive;
    const done = F.last_result === "EXTRACTED";
    const col = dead ? "#ff4d5e" : F.has_file ? "#ffb020" : "#3ddbc0";
    mk("circle", { r: 26, fill: col, opacity: 0.18 }, token);
    mk("circle", { r: 17, fill: col, stroke: "#05080c", "stroke-width": 3 }, token);
    txt(token, 0, 6, dead ? "✕" : done ? "✓" : F.has_file ? "▣" : "A", { fill: "#05080c", "font-size": 18, "font-weight": 800 });
    if (dead) token.classList.add("shake"); else token.classList.remove("shake");
  }

  // ---------------------------------------------------------------- panels
  function setText(id, v) { $(id).textContent = v; }

  function renderPanels() {
    const i = state.i, S = R.steps, F = frame(i), last = i >= S.length;
    setText("left", F.left);
    $("leftBar").style.width = Math.max(0, F.left) + "%";
    setText("turn", Math.min(i, S.length) + "/" + S.length);
    setText("posTxt", "pos (" + F.pos[0] + ", " + F.pos[1] + ")");
    const T = $("tremor"); T.textContent = last ? "–" : F.tremor ? "YES ≈" : "no";
    T.style.color = F.tremor && !last ? "var(--amber)" : "";
    const G = $("signal"); G.textContent = last ? "–" : F.has_file ? "NONE" : F.signal;
    G.style.color = F.signal === "STRONG" ? "var(--red)" : F.signal === "WEAK" ? "var(--amber)" : "";
    setText("kbSafe", F.safe.length); setText("kbMine", F.mines.length); setText("kbCand", F.has_file ? 0 : F.file_cands.length);

    const pill = $("statusPill");
    let cls = "pill", label = "SEARCHING";
    if (F.last_result === "EXTRACTED") { cls += " ok"; label = "FILE EXTRACTED ✓"; }
    else if (F.last_result === "MINE" || !F.alive) { cls += " dead"; label = "AGENT DESTROYED"; }
    else if (F.has_file) { cls += " ret"; label = "RETURNING TO MP"; }
    pill.className = cls; pill.textContent = label;

    // decision card
    const D = F.decision || {}, box = $("decision"); box.textContent = "";
    const kv = (k, v, c) => {
      const row = document.createElement("div"); row.className = "kv";
      const a = document.createElement("span"), b = document.createElement("span");
      a.textContent = k; b.textContent = v; if (c) b.className = c;
      row.append(a, b); box.appendChild(row);
    };
    if (last) {
      const n = document.createElement("div"); n.className = "note info";
      n.textContent = F.last_result === "EXTRACTED" ? "Mission complete – EXTRACT succeeded at the Mission Point with " + F.left + " actions to spare."
        : "Mission ended (" + F.last_result + ").";
      box.appendChild(n);
    } else {
      const a = S[i].action;
      kv("Action", a ? a.join(" ") : "–");
      kv("Result", S[i].result || "–", S[i].result === "FOUND_FILE" ? "warn" : S[i].result === "MINE" ? "bad" : "ok");
      if (D.target) {
        kv("Target (likeliest file cell)", D.target + "  prior " + D.file_prior);
        kv("Aim (frontier cell chosen)", D.aim);
        kv("Aim mine risk", D.mine_risk, +D.mine_risk > 0.12 ? "warn" : "ok");
        kv("Aim proven safe?", D.aim_proven_safe, D.aim_proven_safe === "True" ? "ok" : "warn");
        kv("Proof method", D.proof);
        kv("Mode", D.mode, D.mode === "proven-safe-frontier" ? "ok" : "warn");
        kv("Cost score", D.score);
      }
      (S[i].notes || []).forEach((t) => {
        const n = document.createElement("div");
        n.className = "note" + (t.startsWith("returning") || t.startsWith("at MP") ? " info" : "");
        n.textContent = t; box.appendChild(n);
      });
    }
    // proof chain
    const pr = $("proof"); pr.textContent = "";
    const chain = last ? [] : (F.step_proof && F.step_proof.length ? F.step_proof : F.target_proof) || [];
    if (!chain.length) {
      const li = document.createElement("li"); li.className = "empty";
      li.textContent = last ? "—" : F.has_file ? "Returning over cells already survived (BFS) – no new safety proof needed." : "Next step is an already-visited cell (known safe).";
      pr.appendChild(li);
    }
    chain.forEach((s) => {
      const li = document.createElement("li"); li.className = s.kind === "RULE" ? "rule" : "";
      const t = document.createElement("i"); t.textContent = s.kind;
      li.append(t, document.createTextNode(s.text));
      if (s.derived) { const d = document.createElement("span"); d.className = "d"; d.textContent = "∴ " + s.derived; li.appendChild(d); }
      pr.appendChild(li);
    });

    // pipeline chips + description
    const phases = document.querySelectorAll(".phase");
    phases.forEach((p) => {
      const n = +p.dataset.p;
      p.classList.toggle("on", state.playing && n === state.phase);
      p.classList.toggle("done", state.playing && n < state.phase);
    });
    $("phaseDesc").textContent = phaseText(F, last);

    // log highlight + scrubber
    $("scrub").value = i;
    document.querySelectorAll(".loglist .row").forEach((r, n) => {
      r.classList.toggle("cur", n === i); r.classList.toggle("future", n > i);
    });
  }

  function phaseText(F, last) {
    if (last) return F.last_result === "EXTRACTED" ? "Mission complete." : "Mission ended.";
    const ph = state.phase, D = F.decision || {}, S = R.steps[state.i];
    const sig = F.has_file ? "NONE (file carried)" : F.signal;
    switch (ph) {
      case 0: return "PERCEIVE  tremor=" + (F.tremor ? "YES" : "no") + "  signal=" + sig + "  → TELL the knowledge base";
      case 1: return "INFER  " + F.safe.length + " cells proven safe · " + F.mines.length + " mines proven · " + F.file_cands.length + " file candidates remain";
      case 2: return F.has_file ? "BELIEVE  file already in hand – no search prior needed"
        : "BELIEVE  ML prior ranks the undecided cells · target prior " + (D.file_prior || "–");
      case 3: return F.has_file ? "PLAN  BFS home over visited cells" : "PLAN  aim " + (D.aim || "–") + " · risk " + (D.mine_risk || "–") + " · " + (D.mode || "");
      case 4: return "ACT  " + (S.action ? S.action.join(" ") : "–") + "  →  " + (S.result || "");
      default: return "Turn " + state.i + ": " + (S.action ? S.action.join(" ") : "") + " → " + (S.result || "");
    }
  }

  function buildTables() {
    const st = R.static;
    const rt = $("reports");
    rt.innerHTML = "<tr><th>ID</th><th>Cell</th><th>Claim</th><th>Source</th><th>Age</th><th>P(accurate)</th></tr>";
    st.reports.forEach((q) => {
      const tr = document.createElement("tr");
      tr.innerHTML = "<td>" + q.id + "</td><td>(" + q.row + "," + q.col + ")</td><td><span class='claim " + q.claim + "'>" + q.claim +
        "</span></td><td>" + q.source + "</td><td>" + q.age + "h</td><td><span class='pbar' style='width:" + Math.round(q.p * 60) + "px'></span>" + q.p.toFixed(2) + "</td>";
      tr.addEventListener("mouseenter", () => { state.hl = key(q.row, q.col); drawBoard(); });
      tr.addEventListener("mouseleave", () => { state.hl = null; drawBoard(); });
      rt.appendChild(tr);
    });
    const pt = $("posts");
    pt.innerHTML = "<tr><th>Post</th><th>Cell</th><th>Foliage</th><th>dBm</th><th>Est. distance</th></tr>";
    st.posts.forEach((p) => {
      const tr = document.createElement("tr");
      tr.innerHTML = "<td>" + p.id + "</td><td>(" + p.row + "," + p.col + ")</td><td>" + p.foliage + "</td><td>" + p.dbm + "</td><td>" + p.dist.toFixed(2) + " cells</td>";
      pt.appendChild(tr);
    });
    const noise = st.pings.filter((p) => p.cluster < 0).length;
    setText("clusterTxt", st.pings.length + " pings → " + Object.keys(st.centres).length + " clusters, " + noise + " noise points (down-weighted to 0.2).");

    const ll = $("logList"); ll.textContent = "";
    R.steps.forEach((s, n) => {
      const r = document.createElement("div"); r.className = "row";
      const mode = s.decision && s.decision.mode ? (s.decision.mode === "proven-safe-frontier" ? "safe-frontier" : "risk mode") : (s.has_file ? "return" : "");
      r.innerHTML = "<span>" + (n + 1) + "</span><span>(" + s.pos[0] + "," + s.pos[1] + ")</span><span>" + (s.action || []).join(" ") +
        "</span><span class='res-" + s.result + "'>" + s.result + (mode ? " · " + mode : "") + "</span>";
      r.addEventListener("click", () => { stop(); go(n); });
      ll.appendChild(r);
    });
    const end = document.createElement("div"); end.className = "row";
    end.innerHTML = "<span>•</span><span>(1,1)</span><span>–</span><span class='res-" + R.final.result + "'>" + R.final.result + "</span>";
    end.addEventListener("click", () => { stop(); go(R.steps.length); });
    ll.appendChild(end);
  }

  // ---------------------------------------------------------------- playback
  function render() { drawBoard(); renderPanels(); }
  function go(i) { state.i = Math.max(0, Math.min(frames - 1, i)); state.phase = 5; state.moving = false; render(); }
  function stop() { state.playing = false; state.token++; state.moving = false; $("btnPlay").textContent = "▶ Play"; }
  const sleep = (ms) => new Promise((r) => setTimeout(r, ms));

  async function play() {
    if (state.i >= frames - 1) state.i = 0;
    state.playing = true; const my = ++state.token;
    $("btnPlay").textContent = "❚❚ Pause";
    while (state.playing && my === state.token && state.i < frames - 1) {
      const unit = 330 / state.speed;
      for (let ph = 0; ph <= 4; ph++) {
        if (my !== state.token) return;
        state.phase = ph; state.moving = ph === 4;
        render();
        await sleep(ph === 4 ? unit * 2.2 : unit);
      }
      if (my !== state.token) return;
      state.i++; state.moving = false; state.phase = 0;
      if (state.i >= frames - 1) { state.phase = 5; render(); break; }
      render();
    }
    if (my === state.token) { stop(); state.phase = 5; render(); }
  }

  // ---------------------------------------------------------------- wiring
  function init() {
    for (let r = N; r >= 1; r--) { const s = document.createElement("span"); s.textContent = r; $("axisY").appendChild(s); }
    for (let c = 1; c <= N; c++) { const s = document.createElement("span"); s.textContent = c; $("axisX").appendChild(s); }
    document.querySelectorAll("#layers input").forEach((cb) => {
      state.layers[cb.dataset.l] = cb.checked;
      cb.addEventListener("change", () => { state.layers[cb.dataset.l] = cb.checked; drawBoard(); });
    });
    document.querySelectorAll("#tabs button").forEach((b) => b.addEventListener("click", () => {
      document.querySelectorAll("#tabs button").forEach((x) => x.classList.toggle("on", x === b));
      document.querySelectorAll(".tab").forEach((t) => t.classList.toggle("on", t.id === "tab-" + b.dataset.t));
      if (b.dataset.t === "intel") { // helpful default: show the data layers while reading about them
        ["pings", "posts"].forEach((l) => { state.layers[l] = true; document.querySelector('[data-l="' + l + '"]').checked = true; });
        drawBoard();
      }
    }));
    $("mapSel").addEventListener("change", (e) => load(e.target.value));
    $("btnPlay").addEventListener("click", () => (state.playing ? (stop(), state.phase = 5, render()) : play()));
    $("btnNext").addEventListener("click", () => { stop(); go(state.i + 1); });
    $("btnPrev").addEventListener("click", () => { stop(); go(state.i - 1); });
    $("btnStart").addEventListener("click", () => { stop(); go(0); });
    $("btnEnd").addEventListener("click", () => { stop(); go(frames - 1); });
    $("scrub").addEventListener("input", (e) => { stop(); go(+e.target.value); });
    $("speed").addEventListener("change", (e) => (state.speed = +e.target.value));
    document.addEventListener("keydown", (e) => {
      if (/INPUT|SELECT/.test(e.target.tagName) && e.key !== " " && !e.key.startsWith("Arrow")) return;
      if (e.key === " ") { e.preventDefault(); $("btnPlay").click(); }
      else if (e.key === "ArrowRight") { e.preventDefault(); $("btnNext").click(); }
      else if (e.key === "ArrowLeft") { e.preventDefault(); $("btnPrev").click(); }
      else if (e.key === "Home") $("btnStart").click();
    });
    load("map_A");
  }
  init();
})();
