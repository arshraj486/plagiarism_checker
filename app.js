(function () {
  "use strict";
  const $ = (id) => document.getElementById(id);
  const MIN_DOCS = 30;
  const state = { runId: null, docs: [], S: [], order: [], threshold: parseFloat($("threshold").value),
                  sel: null, cell: 20, labelW: 130, topH: 130 };

  // ---------- helpers -------------------------------------------------------------------
  function el(tag, props, ...kids) {
    const n = document.createElement(tag);
    for (const [k, v] of Object.entries(props || {})) {
      if (k === "class") n.className = v; else if (k === "text") n.textContent = v;
      else if (k.startsWith("on")) n.addEventListener(k.slice(2), v); else n.setAttribute(k, v);
    }
    for (const kid of kids.flat(Infinity)) if (kid != null) n.append(kid.nodeType ? kid : document.createTextNode(kid));
    return n;
  }
  async function api(url, opts) {
    const res = await fetch(url, opts);
    const data = await res.json().catch(() => ({}));
    if (!res.ok) throw new Error(data.error || "Request failed (" + res.status + ")");
    return data;
  }
  function say(text, isErr) { const m = $("msg"); m.textContent = text; m.className = "msg" + (isErr ? " err" : ""); }
  const f2 = (x) => x.toFixed(2);
  const f3 = (x) => x.toFixed(3);

  // colour ramp: pale -> blue -> indigo
  const STOPS = [[0, [243, 246, 251]], [0.35, [143, 184, 220]], [0.7, [47, 95, 166]], [1, [26, 20, 102]]];
  function ramp(t) {
    t = Math.max(0, Math.min(1, t));
    for (let i = 1; i < STOPS.length; i++) {
      if (t <= STOPS[i][0]) {
        const [t0, c0] = STOPS[i - 1], [t1, c1] = STOPS[i], u = (t - t0) / (t1 - t0);
        return "rgb(" + c0.map((c, k) => Math.round(c + (c1[k] - c) * u)).join(",") + ")";
      }
    }
    return "rgb(26,20,102)";
  }
  $("ramp").style.background = "linear-gradient(90deg," + STOPS.map(([t, c]) => "rgb(" + c.join(",") + ") " + t * 100 + "%").join(",") + ")";

  // ---------- upload --------------------------------------------------------------------
  let chosen = [];
  function setFiles(list) {
    chosen = Array.from(list).filter((f) => f.name.toLowerCase().endsWith(".txt"));
    const skipped = list.length - chosen.length;
    $("dropText").textContent = chosen.length
      ? chosen.length + " .txt files selected" + (chosen.length < MIN_DOCS ? " (need at least " + MIN_DOCS + ")" : "")
      : "Choose at least " + MIN_DOCS + " .txt files, or drop them here";
    $("runBtn").disabled = chosen.length < MIN_DOCS;
    say(skipped ? skipped + " file(s) skipped because they are not .txt." : "", false);
  }
  $("files").addEventListener("change", (e) => setFiles(e.target.files));
  const drop = $("drop");
  ["dragenter", "dragover"].forEach((t) => drop.addEventListener(t, (e) => { e.preventDefault(); drop.classList.add("over"); }));
  ["dragleave", "drop"].forEach((t) => drop.addEventListener(t, (e) => { e.preventDefault(); drop.classList.remove("over"); }));
  drop.addEventListener("drop", (e) => setFiles(e.dataTransfer.files));

  async function startRun(promise) {
    $("runBtn").disabled = true; $("sampleBtn").disabled = true; say("Analysing documents…", false);
    try {
      const { run_id } = await promise;
      await loadRun(run_id); await loadRuns(); say("Saved as run " + run_id + ".", false);
    } catch (e) { say(e.message, true); }
    $("sampleBtn").disabled = false; $("runBtn").disabled = chosen.length < MIN_DOCS;
  }
  $("runBtn").addEventListener("click", () => {
    const fd = new FormData(); chosen.forEach((f) => fd.append("files", f, f.name));
    startRun(api("/api/analyze", { method: "POST", body: fd }));
  });
  $("sampleBtn").addEventListener("click", () => startRun(api("/api/sample", { method: "POST" })));

  // ---------- saved runs ----------------------------------------------------------------
  async function loadRuns() {
    const runs = await api("/api/runs"), ul = $("runs"); ul.replaceChildren();
    if (!runs.length) ul.append(el("li", { class: "empty", text: "Nothing saved yet." }));
    runs.forEach((r) => ul.append(el("li", { class: r.id === state.runId ? "active" : "" },
      el("button", { class: "run", onclick: () => loadRun(r.id) }, "Run " + r.id,
        el("small", { text: r.created_at + " UTC · " + r.n_documents + " documents" })),
      el("button", { class: "del", "aria-label": "Delete run " + r.id, onclick: async () => {
        if (!confirm("Delete run " + r.id + " and its stored scores?")) return;
        await api("/api/runs/" + r.id, { method: "DELETE" });
        if (state.runId === r.id) { state.runId = null; $("main").hidden = true; $("welcome").hidden = false; }
        loadRuns();
      } }, "Delete"))));
  }

  // ---------- load a run ----------------------------------------------------------------
  async function loadRun(id) {
    const d = await api("/api/runs/" + id);
    state.runId = id; state.docs = d.documents; state.S = d.matrix; state.sel = null;
    state.order = $("group").checked ? groupOrder(d.matrix) : d.documents.map((_, i) => i);
    $("welcome").hidden = true; $("main").hidden = false;
    $("runMeta").textContent = d.run.n_documents + " documents · " + d.run.vocab_size.toLocaleString() +
      " distinct words (dimensions) · self-check error between A\u1D40A and pair-by-pair cosines: " +
      (d.run.matrix_error == null ? "n/a" : d.run.matrix_error.toExponential(1));
    $("matrixLink").href = "/api/runs/" + id + "/matrix.csv";
    $("shared").replaceChildren(el("p", { class: "empty", text: "Select a pair in the matrix or the list to compare the two documents sentence by sentence." }));
    drawHeat(); await refreshPairs(); await loadOrtho(); loadRuns();
  }

  // greedy nearest-neighbour ordering so similar documents sit next to each other
  function groupOrder(S) {
    const n = S.length; if (!n) return [];
    const total = S.map((row) => row.reduce((a, b) => a + b, 0));
    let cur = total.indexOf(Math.max(...total)); const seen = new Set([cur]), out = [cur];
    while (out.length < n) {
      let best = -1, bs = -1;
      for (let j = 0; j < n; j++) if (!seen.has(j) && S[cur][j] > bs) { bs = S[cur][j]; best = j; }
      seen.add(best); out.push(best); cur = best;
    }
    return out;
  }
  $("group").addEventListener("change", () => {
    if (!state.docs.length) return;
    state.order = $("group").checked ? groupOrder(state.S) : state.docs.map((_, i) => i); drawHeat();
  });

  // ---------- heat map ------------------------------------------------------------------
  const canvas = $("heat"), ctx = canvas.getContext("2d");
  function drawHeat() {
    const n = state.order.length; if (!n) return;
    const avail = $("heatwrap").clientWidth;
    state.cell = Math.max(10, Math.min(26, Math.floor((avail - state.labelW - 8) / n)));
    const cw = state.labelW + n * state.cell + 8, ch = state.topH + n * state.cell + 8, dpr = window.devicePixelRatio || 1;
    canvas.width = cw * dpr; canvas.height = ch * dpr; canvas.style.width = cw + "px"; canvas.style.height = ch + "px";
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0); ctx.clearRect(0, 0, cw, ch);
    const css = getComputedStyle(document.body), ink = css.color, c = state.cell;
    ctx.font = Math.min(11, c - 1) + "px system-ui, sans-serif"; ctx.fillStyle = ink;
    const short = (s) => (s.length > 18 ? s.slice(0, 17) + "…" : s);
    for (let r = 0; r < n; r++) {
      const di = state.order[r];
      for (let k = 0; k < n; k++) {
        ctx.fillStyle = ramp(state.S[di][state.order[k]]);
        ctx.fillRect(state.labelW + k * c, state.topH + r * c, c, c);
      }
    }
    ctx.fillStyle = ink;
    for (let r = 0; r < n; r++) {
      const di = state.order[r];
      ctx.textAlign = "right"; ctx.textBaseline = "middle";
      ctx.fillText(short(state.docs[di].name), state.labelW - 6, state.topH + r * c + c / 2);
      ctx.save(); ctx.translate(state.labelW + r * c + c / 2, state.topH - 6); ctx.rotate(-Math.PI / 2);
      ctx.textAlign = "left"; ctx.fillText(short(state.docs[di].name), 0, 0); ctx.restore();
    }
    ctx.lineWidth = 2; ctx.strokeStyle = "#e0482b";
    for (let r = 0; r < n; r++) for (let k = 0; k < n; k++) {
      if (r !== k && state.S[state.order[r]][state.order[k]] >= state.threshold)
        ctx.strokeRect(state.labelW + k * c + 1, state.topH + r * c + 1, c - 2, c - 2);
    }
    if (state.sel) {
      ctx.strokeStyle = css.color; ctx.lineWidth = 2.5;
      const ra = state.order.indexOf(state.sel.a), rb = state.order.indexOf(state.sel.b);
      [[ra, rb], [rb, ra]].forEach(([r, k]) => ctx.strokeRect(state.labelW + k * c + 1, state.topH + r * c + 1, c - 2, c - 2));
    }
  }
  function cellAt(ev) {
    const rect = canvas.getBoundingClientRect(), x = ev.clientX - rect.left - state.labelW, y = ev.clientY - rect.top - state.topH;
    const k = Math.floor(x / state.cell), r = Math.floor(y / state.cell), n = state.order.length;
    return x >= 0 && y >= 0 && k < n && r < n ? { r, k } : null;
  }
  canvas.addEventListener("mousemove", (ev) => {
    const h = cellAt(ev), tip = $("tip");
    if (!h) { tip.hidden = true; return; }
    const a = state.order[h.r], b = state.order[h.k];
    tip.textContent = state.docs[a].name + " × " + state.docs[b].name + " : " + f3(state.S[a][b]);
    tip.hidden = false; const rect = $("heatwrap").getBoundingClientRect();
    tip.style.left = Math.min(ev.clientX - rect.left + 14, rect.width - 260) + "px";
    tip.style.top = ev.clientY - rect.top + 14 + "px";
  });
  canvas.addEventListener("mouseleave", () => { $("tip").hidden = true; });
  canvas.addEventListener("click", (ev) => {
    const h = cellAt(ev); if (!h || h.r === h.k) return; select(state.order[h.r], state.order[h.k]);
  });
  window.addEventListener("resize", () => { if (state.docs.length) drawHeat(); });

  // ---------- threshold + ranked list ---------------------------------------------------
  let timer = null;
  $("threshold").addEventListener("input", (e) => {
    state.threshold = parseFloat(e.target.value); $("thValue").textContent = f2(state.threshold);
    if (!state.docs.length) return;
    drawHeat(); clearTimeout(timer); timer = setTimeout(refreshPairs, 120);
  });
  async function refreshPairs() {
    if (state.runId == null) return;
    const t = state.threshold, d = await api("/api/runs/" + state.runId + "/pairs?threshold=" + t);
    $("flagCount").textContent = d.flagged; $("flagLabel").textContent = d.flagged === 1 ? "pair flagged" : "pairs flagged";
    $("reportLink").href = "/api/runs/" + state.runId + "/report.csv?threshold=" + t;
    $("pairsHint").textContent = d.flagged
      ? d.flagged + " of " + d.total_pairs + " pairs are at or above " + f2(t) + (d.flagged > d.pairs.length ? " (showing the top " + d.pairs.length + ")" : "") + ". Select a row to see shared sentences."
      : "No pair reaches " + f2(t) + ". Lower the threshold to see more pairs.";
    const body = $("pairs").tBodies[0]; body.replaceChildren();
    d.pairs.forEach((p) => {
      const tr = el("tr", { tabindex: "0", "data-a": p.a, "data-b": p.b, onclick: () => select(p.a, p.b),
        onkeydown: (e) => { if (e.key === "Enter" || e.key === " ") { e.preventDefault(); select(p.a, p.b); } } },
        el("td", { text: p.rank }), el("td", { text: p.name_a }), el("td", { text: p.name_b }),
        el("td", { class: "num", text: f3(p.cosine) }),
        el("td", { class: "bar-col" }, el("div", { class: "bar" + (p.cosine >= 0.8 ? " hot" : ""), style: "width:" + Math.round(p.cosine * 100) + "%" })),
        el("td", { class: "num", text: p.angle_deg.toFixed(1) + "°" }));
      body.append(tr);
    });
    markSelected();
  }
  function markSelected() {
    document.querySelectorAll("#pairs tbody tr").forEach((tr) => {
      const a = +tr.dataset.a, b = +tr.dataset.b;
      tr.classList.toggle("sel", !!state.sel && ((a === state.sel.a && b === state.sel.b) || (a === state.sel.b && b === state.sel.a)));
    });
  }

  // ---------- shared sentences ----------------------------------------------------------
  async function select(a, b) {
    if (a > b) [a, b] = [b, a];
    state.sel = { a, b }; drawHeat(); markSelected();
    const box = $("shared"); box.replaceChildren(el("p", { class: "empty", text: "Comparing…" }));
    $("sharedBlock").scrollIntoView({ behavior: "smooth", block: "nearest" });
    try {
      const d = await api("/api/runs/" + state.runId + "/shared?a=" + a + "&b=" + b), cos = state.S[a][b];
      box.replaceChildren(
        el("div", { class: "cmp-head" },
          el("span", {}, el("strong", { text: d.name_a }), " and ", el("strong", { text: d.name_b })),
          el("span", { text: "cosine " + f3(cos) }),
          el("span", { text: d.matches.length + " matching sentence" + (d.matches.length === 1 ? "" : "s") }),
          el("span", { text: Math.round(d.coverage_a * 100) + "% of " + d.name_a }),
          el("span", { text: Math.round(d.coverage_b * 100) + "% of " + d.name_b })),
        d.matches.length
          ? el("div", { class: "cmp" }, el("div", { class: "colhead", text: d.name_a }), el("div", { class: "colhead", text: d.name_b }),
              d.matches.map((m) => [
                el("div", {}, el("span", { class: "tag " + m.kind, text: m.kind }), el("span", { class: "sent-sim", text: f2(m.similarity) }), el("br"), m.a),
                el("div", {}, m.b)]))
          : el("p", { class: "empty", text: "No sentence is shared. The score comes from overlapping vocabulary, not copied text." }));
    } catch (e) { box.replaceChildren(el("p", { class: "msg err", text: e.message })); }
  }

  // ---------- orthogonality -------------------------------------------------------------
  async function loadOrtho() {
    const eps = parseFloat($("eps").value) || 0.1;
    const d = await api("/api/runs/" + state.runId + "/orthogonality?eps=" + eps), box = $("ortho");
    const max = Math.max(...d.angle_histogram, 1), ex = d.example;
    box.replaceChildren(
      el("div", { class: "stats" },
        stat(Math.round(d.share_nearly_orthogonal * 1000) / 10 + "%", "of pairs have cosine below " + eps),
        stat(d.pairs_exactly_orthogonal, "pairs share no vocabulary (dot product exactly 0)"),
        stat(f3(d.median_cosine), "median cosine over " + d.pairs_total + " pairs"),
        stat(f3(d.min_cosine), "smallest cosine")),
      el("p", { class: "hint", text: "Number of document pairs by angle between their vectors" }),
      el("div", { class: "hist" }, d.angle_histogram.map((c) => el("div", { style: "height:" + (c / max) * 100 + "%", title: c + " pairs" }, el("span", { text: c })))),
      el("div", { class: "histlabels" }, d.angle_histogram.map((_, i) => el("span", { text: i * 10 + "–" + (i + 1) * 10 + "°" }))),
      el("div", { class: "proof" },
        el("strong", { text: "Worked example: " + ex.a + " and " + ex.b }),
        el("div", { class: "eqn", text: "cos θ = ⟨u, v⟩ / (‖u‖ ‖v‖) = " + ex.dot + " / (‖u‖ ‖v‖) = " + f3(ex.cosine) + "  →  θ = " + ex.angle_deg.toFixed(1) + "°" }),
        el("div", { text: ex.shared_terms.length
          ? "The two vectors have " + ex.terms_a + " and " + ex.terms_b + " non-zero entries and share only: " + ex.shared_terms.join(", ") + "."
          : "The two vectors have " + ex.terms_a + " and " + ex.terms_b + " non-zero entries and not one word in common, so ⟨u, v⟩ = 0 and the vectors are exactly orthogonal." })));
  }
  function stat(value, label) { return el("div", { class: "stat" }, el("strong", { text: value }), el("span", { text: label })); }
  $("eps").addEventListener("change", () => { if (state.runId != null) loadOrtho(); });

  // ---------- start ---------------------------------------------------------------------
  loadRuns().then(async () => {
    const runs = await api("/api/runs"); if (runs.length) loadRun(runs[0].id);
  }).catch(() => {});
})();
