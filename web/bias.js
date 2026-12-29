/* Bias tab (step 3a): drift-diffusion current-voltage sweep with band diagrams and quasi-Fermi levels.
   Each voltage is ramped from the previous one in steps of at most 50 mV (Newton, halved on failure). */
"use strict";

const BI = { running: false, stop: false, info: null, pts: [], sel: -1, gen: 0 };
const BI_COL = { Ec: "#1c7ed6", Ev: "#e03131", Fn: "#1864ab", Fp: "#c92a2a", n: "#1c7ed6", p: "#e03131", R: "#5f3dc4" };

function biNum(id) { return Number(String($(id).value).replace(/\s/g, "")); }

function biDefaults() {
  const eg = ((S.res && S.res.layers) || []).map((l) => l.Eg).filter((v) => isFinite(v));
  const top = eg.length ? Math.min(...eg) : 1.4;
  $("#bi-from").value = "0";
  $("#bi-to").value = String(Math.ceil((top + 0.6) * 10) / 10);
  $("#bi-step").value = "0.05";
}

async function biRun() {
  if (BI.running) { BI.stop = true; return; }
  const lo = biNum("#bi-from"), hi = biNum("#bi-to"), st = Math.abs(biNum("#bi-step")), jmax = biNum("#bi-jmax");
  if (![lo, hi, st].every(isFinite) || st <= 0) return toast("Enter numbers for the voltage range and step.", true);
  const tc = S.design.top_contact.type, bc = (S.design.bottom_contact || {}).type || "ohmic";
  if (tc === "gate" || bc === "gate") return toast("Bias with a gate (MOS) contact is not available yet: use the Sweep tab's gate voltage for MOS structures.", true);
  if (tc === "free" || bc === "free") return toast("Bias needs a contact at both ends: set the top contact to ohmic or Schottky.", true);
  if (flatLayers().some((l) => S.mat[l.material]?.crystal === "amorph")) return toast("Bias with insulator layers is not available yet.", true);
  const n = Math.floor(Math.abs(hi - lo) / st + 1e-9) + 1;
  if (n > 401) return toast("Use at most 400 voltage steps.", true);
  const sgn = hi >= lo ? 1 : -1;
  const Vs = Array.from({ length: n }, (_, i) => +(lo + sgn * i * st).toFixed(6));
  if (Vs[Vs.length - 1] !== hi && Math.abs(Vs[Vs.length - 1] - hi) > 1e-9) Vs.push(hi);
  BI.running = true; BI.stop = false; const gen = ++BI.gen;
  $("#bi-run").textContent = "■ Stop"; $("#bi-run").classList.add("stop");
  const t0 = performance.now();
  try {
    $("#bi-status").textContent = "Solving zero bias…";
    await new Promise((r) => setTimeout(r, 0));
    BI.info = call("bias_begin", JSON.stringify(S.design));
    (BI.info.notes || []).forEach((m) => toast(m, true));
    BI.pts = []; BI.sel = -1;
    biTable();
    // a range that crosses 0 V runs as two branches out from 0 V (each from a fresh zero-bias solve), so the current
    // limit stops only the side that reaches it; each branch ramps from 0 V to its first voltage without recording
    const branches = Vs[0] * Vs[Vs.length - 1] < 0
      ? [Vs.filter((v) => v * Vs[Vs.length - 1] >= 0), Vs.filter((v) => v * Vs[Vs.length - 1] < 0).reverse()]
      : [Vs];
    const hit = [];
    for (let b = 0; b < branches.length && !BI.stop; b++) {
      if (b > 0) { $("#bi-status").textContent = "Solving zero bias…"; await new Promise((r) => setTimeout(r, 0));
                   call("bias_begin", JSON.stringify(S.design)); if (gen !== BI.gen) return; }
      const Vb = branches[b];
      for (let i = 0; i < Vb.length && !BI.stop; i++) {
        $("#bi-status").textContent = `V = ${Vb[i]} V (${BI.pts.length + 1} of ${Vs.length})…`;
        await new Promise((r) => setTimeout(r, 0));
        let pt;
        try { pt = call("bias_step", Vb[i]); }
        catch (e) { hit.push(e.message); break; }
        if (gen !== BI.gen) return;
        BI.pts.push(pt); BI.pts.sort((p, q) => p.V - q.V); BI.sel = BI.pts.indexOf(pt);
        if (i % 3 === 2 || i === Vb.length - 1) biPlot();
        if (isFinite(jmax) && jmax > 0 && Math.abs(pt.J) > jmax) { hit.push(`|J| > ${jmax} A/cm² at ${pt.V} V`); break; }
      }
    }
    if (hit.length) $("#bi-status").textContent = `Stopped: ${hit.join("; ")}`;
    biPlot();
    if (!/^Stopped/.test($("#bi-status").textContent))
      $("#bi-status").textContent = `${BI.pts.length} points in ${((performance.now() - t0) / 1000).toFixed(1)} s` + (BI.stop ? " (stopped)" : "");
  } catch (e) {
    $("#bi-status").textContent = ""; toast(e.message, true);
  } finally {
    BI.running = false; $("#bi-run").textContent = "▶ Run"; $("#bi-run").classList.remove("stop");
  }
}

function biLayout(ytitle, xtitle) {
  return {
    margin: { l: 80, r: 18, t: 12, b: 50 }, hovermode: "x unified", showlegend: true,
    legend: { x: 1, xanchor: "right", y: 1, yanchor: "top", bgcolor: "rgba(255,255,255,0.85)", bordercolor: "#dee2e6", borderwidth: 1, font: { size: 11 } },
    font: { family: "Inter, sans-serif", size: 12 }, plot_bgcolor: "#fff", paper_bgcolor: "#fff",
    xaxis: { ...AX, automargin: "bottom", title: { text: xtitle, standoff: 6 } },
    yaxis: { ...AX, automargin: "left+right", title: { text: ytitle, standoff: 6 }, exponentformat: "power" },
    shapes: [], annotations: [],
  };
}

function biShade(lay, sc) {
  if (!$("#o-shade").checked || !BI.info) return;
  BI.info.layers.forEach((L, i) => {
    if (i % 2) lay.shapes.push({ type: "rect", xref: "x", yref: "paper", x0: L.start * sc, x1: L.end * sc, y0: 0, y1: 1, fillcolor: "rgba(134,142,150,0.07)", line: { width: 0 }, layer: "below" });
  });
}

function biPlot() {
  if (!BI.pts.length) return;
  const logJ = $("#bi-log").checked;
  const V = BI.pts.map((p) => p.V);
  const J = BI.pts.map((p) => (logJ ? Math.abs(p.J) : p.J));
  const tr = [{ x: V, y: J, name: "J total", mode: "lines+markers", line: { color: "#212529", width: 2 }, marker: { size: 5 } }];
  if ($("#bi-parts").checked) {
    [["J_srh", "q∫R SRH", "#5f3dc4"], ["J_rad", "q∫R radiative", "#2b8a3e"], ["J_aug", "q∫R Auger", "#e8590c"]].forEach(([k, nm, c]) => {
      const y = BI.pts.map((p) => (logJ ? Math.abs(p[k]) : p[k]));
      if (y.some((v) => v > 0)) tr.push({ x: V, y, name: nm, line: { color: c, width: 1.5, dash: "dash" } });
    });
  }
  const sel = BI.pts[BI.sel];
  if (sel) tr.push({ x: [sel.V], y: [logJ ? Math.abs(sel.J) : sel.J], name: "shown below", mode: "markers", marker: { size: 12, color: "rgba(0,0,0,0)", line: { color: "#f08c00", width: 2 } }, hoverinfo: "skip" });
  const lay = biLayout(logJ ? "|J| (A/cm²)" : "J (A/cm²)", "Voltage on top contact (V)");
  lay.hovermode = "closest";
  if (logJ) {
    // show at most 15 decades below the largest current: far-below values (e.g. 1e-50 A/cm² in GaN) are numerically real but meaningless to read
    lay.yaxis.type = "log";
    const all = tr.flatMap((t) => t.y).filter((v) => v > 0);
    if (all.length) {
      const hi = Math.log10(Math.max(...all)), lo = Math.max(Math.log10(Math.min(...all)), hi - 15);
      lay.yaxis.range = [Math.floor(lo) - 0.3, Math.ceil(hi) + 0.5];
      lay.yaxis.dtick = hi - lo > 9 ? 2 : 1;
    }
    lay.legend = { ...lay.legend, x: 0.01, xanchor: "left" };
  } else {
    // linear J: put the legend in the top corner away from the largest current, so it never covers the steep part of the curve
    const pts = tr.flatMap((t) => (t.x || []).map((x, i) => [x, Math.abs(t.y[i] || 0)]));
    if (pts.length) {
      const xs = pts.map((q) => q[0]), mid = 0.5 * (Math.min(...xs) + Math.max(...xs));
      const peak = pts.reduce((m, q) => (q[1] > m[1] ? q : m), pts[0]);
      if (peak[0] > mid) lay.legend = { ...lay.legend, x: 0.01, xanchor: "left" };
    }
  }
  const el = $("#plot-iv");
  Plotly.react(el, tr, lay, PCFG).then(() => {
    setHome(el, lay);
    if (el._biBound) return; el._biBound = true;
    el.on("plotly_click", (ev) => {
      const p = ev.points && ev.points[0]; if (!p) return;
      const i = BI.pts.findIndex((q) => Math.abs(q.V - p.x) < 1e-9); if (i < 0) return;
      BI.sel = i; biPlot();
    });
  });
  biProfiles();
}

function biProfiles() {
  const p = BI.pts[BI.sel]; if (!p || !BI.info) return;
  const um = $("#o-units").value === "um", sc = um ? 1e-3 : 1;
  const x = BI.info.x.map((v) => v * sc), xt = um ? "Depth (µm)" : "Depth (nm)";
  const tb = [
    { x, y: p.Ec, name: "E<sub>c</sub>", line: { color: BI_COL.Ec, width: 2 } },
    { x, y: p.Ev, name: "E<sub>v</sub>", line: { color: BI_COL.Ev, width: 2 } },
    { x, y: p.Fn, name: "E<sub>Fn</sub>", line: { color: BI_COL.Fn, width: 1.5, dash: "dash" } },
    { x, y: p.Fp, name: "E<sub>Fp</sub>", line: { color: BI_COL.Fp, width: 1.5, dash: "dot" } },
  ];
  const lb = biLayout("Energy (eV)", xt); biShade(lb, sc);
  lb.annotations.push({ xref: "paper", yref: "paper", x: 0.01, y: 0.99, xanchor: "left", yanchor: "top", showarrow: false,
    text: `V = ${fmt(p.V, 3)} V${p.Vd !== undefined && Math.abs(p.Vd - p.V) > 5e-4 ? ` (device ${fmt(p.Vd, 3)} V)` : ""}, J = ${fmt(p.J, 3)} A/cm²`, font: { size: 12, color: "#495057" }, bgcolor: "rgba(255,255,255,0.8)" });
  Plotly.react($("#plot-bias-bands"), tb, lb, PCFG).then(() => setHome($("#plot-bias-bands"), lb));
  const pos = (a) => a.map((v) => (v > 0 ? v : null));
  const tc = [
    { x, y: pos(p.n), name: "n", line: { color: BI_COL.n, width: 2 } },
    { x, y: pos(p.p), name: "p", line: { color: BI_COL.p, width: 2 } },
    { x, y: pos(p.R), name: "R (cm⁻³s⁻¹)", line: { color: BI_COL.R, width: 1.5, dash: "dash" }, yaxis: "y2" },
  ];
  const lc = biLayout("Density (cm⁻³)", xt); biShade(lc, sc);
  lc.yaxis.type = "log";
  lc.yaxis2 = { ...AX, overlaying: "y", side: "right", type: "log", showgrid: false, automargin: true, exponentformat: "power", title: { text: "Net recombination (cm⁻³s⁻¹)", standoff: 6 } };
  lc.margin.r = 80;
  // log axes: at most 16 decades below the peak, ticks at whole decades
  const decades = (arrs) => {
    const v = arrs.flat().filter((q) => q > 0); if (!v.length) return null;
    const hi = Math.ceil(Math.log10(Math.max(...v))) + 0.3, lo = Math.max(Math.floor(Math.log10(Math.min(...v))), hi - 16);
    return { range: [lo, hi], dtick: hi - lo > 9 ? 2 : 1 };
  };
  const dy = decades([p.n, p.p]), dr = decades([p.R]);
  if (dy) Object.assign(lc.yaxis, dy);
  if (dr) Object.assign(lc.yaxis2, dr);
  Plotly.react($("#plot-bias-carriers"), tc, lc, PCFG).then(() => setHome($("#plot-bias-carriers"), lc));
}

function biTable() {
  const box = $("#bi-params"); if (!BI.info) { box.innerHTML = ""; return; }
  const g = (v, d = 3) => fmt(v, d);
  box.innerHTML = `<table class="t" style="width:auto"><tr><th>Layer</th><th>µ<sub>n</sub> (cm²/Vs)</th><th>µ<sub>p</sub> (cm²/Vs)</th><th>τ<sub>n</sub> (s)</th><th>τ<sub>p</sub> (s)</th><th>B (cm³/s)</th><th>C (cm⁶/s)</th></tr>` +
    BI.info.params.map((r) => `<tr><td>${esc(r.label)}</td><td>${g(r.mu_n, 0)}</td><td>${g(r.mu_p, 0)}</td><td>${g(r.tau_n)}</td><td>${g(r.tau_p)}</td><td>${g(r.B)}</td><td>${g(r.C)}</td></tr>`).join("") +
    `</table><p class="hint">Defaults from the layer material (composition-weighted for alloys). Change them per layer in the layer editor, under Transport.</p>`;
}

function csvIV() {
  if (!BI.pts.length) return toast("Run a bias sweep first.", true);
  const lines = [csvRow(["V", "J_A_cm2", "J_srh_A_cm2", "J_rad_A_cm2", "J_aug_A_cm2"])];
  BI.pts.forEach((p) => lines.push(csvRow([p.V, p.J, p.J_srh, p.J_rad, p.J_aug])));
  download(lines.join("\n"), slug() + "_iv.csv");
}
function csvBiasProfile() {
  const p = BI.pts[BI.sel]; if (!p) return toast("Run a bias sweep first.", true);
  const lines = [csvRow([`V = ${p.V} V`, `V_device = ${p.Vd ?? p.V} V`, `J = ${p.J} A/cm2`]), csvRow(["x_nm", "Ec_eV", "Ev_eV", "EFn_eV", "EFp_eV", "n_cm-3", "p_cm-3", "R_cm-3s-1"])];
  BI.info.x.forEach((x, i) => lines.push(csvRow([x, p.Ec[i], p.Ev[i], p.Fn[i], p.Fp[i], p.n[i], p.p[i], p.R[i]])));
  download(lines.join("\n"), slug() + `_bias_${p.V}V.csv`);
}

/** A new structure: forget the previous run. */
function biReset() {
  if (BI.running) BI.stop = true;
  BI.gen++; BI.info = null; BI.pts = []; BI.sel = -1;
  ["#plot-iv", "#plot-bias-bands", "#plot-bias-carriers"].forEach((id) => { const el = $(id); if (el && el.data) Plotly.purge(el); if (el) el._biBound = false; });
  if ($("#bi-status")) $("#bi-status").textContent = "";
  if ($("#bi-params")) $("#bi-params").innerHTML = "";
  biDefaults();
}

function initBiasTab() {
  $("#bi-run").addEventListener("click", biRun);
  ["#bi-log", "#bi-parts"].forEach((id) => $(id).addEventListener("change", biPlot));
  addPlotBar($("#plot-iv"), csvIV); addPlotBar($("#plot-bias-bands"), csvBiasProfile); addPlotBar($("#plot-bias-carriers"), csvBiasProfile);
  biDefaults();
}
