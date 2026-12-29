/* Equilibrium parameter sweeps: vary one design parameter, solve at each value, plot a result against it.
   Each point is a full equilibrium solve (warm-started from the previous point when the mesh is unchanged). */
"use strict";

const SW = { running: false, stop: false, data: null, gen: 0 };

function swLayers(items = S.design.stack, path = [], pre = "") {
  const out = [];
  items.forEach((it, i) => {
    const p = path.concat(i);
    if (it.kind === "group") out.push(...swLayers(it.children || [], p, pre + (it.name || "Group") + " ▸ "));
    else out.push({ it, path: p, label: pre + (it.name || it.material) });
  });
  return out;
}
function swGetIn(D, path) { let items = D.stack, it = null; for (const i of path) { it = items[i]; items = (it && it.children) || []; } return it; }

/** The parameters the current design can sweep: id, label, unit, current value, setter on a design copy, default range. */
function swParams() {
  const d = S.design, P = [];
  const tc = d.top_contact, ss = tc.surface_states || {};
  const wz = S.mat[d.substrate.material]?.crystal === "wz" || flatLayers().some((l) => S.mat[l.material]?.crystal === "wz");
  P.push({ id: "T", label: "Temperature", unit: "K", cur: d.temperature, set: (D, v) => (D.temperature = v), lo: Math.max(50, d.temperature - 200), hi: d.temperature + 200 });
  if (tc.type === "gate") P.push({ id: "VG", label: "Gate voltage V_G", unit: "V", cur: tc.voltage || 0, set: (D, v) => (D.top_contact.voltage = v), lo: -3, hi: 3 });
  if (tc.type === "schottky") P.push({ id: "PhiB", label: "Schottky barrier Φ_B", unit: "eV", cur: tc.barrier ?? 1, set: (D, v) => (D.top_contact.barrier = v), lo: 0.2, hi: 1.6 });
  if (tc.type === "free" && ss.enabled) {
    if (ss.model === "dit") {
      P.push({ id: "Dit", label: "Surface D_it", unit: "cm⁻²eV⁻¹", cur: ss.dit ?? 1e13, set: (D, v) => (D.top_contact.surface_states.dit = v), lo: 1e11, hi: 1e15, log: true });
      P.push({ id: "CNL", label: "Neutral level below E_c", unit: "eV", cur: ss.cnl ?? 1, set: (D, v) => (D.top_contact.surface_states.cnl = v), lo: 0.2, hi: 2 });
    } else {
      P.push({ id: "Nss", label: "Surface-state density", unit: "cm⁻²", cur: ss.density ?? 2e13, set: (D, v) => (D.top_contact.surface_states.density = v), lo: 1e12, hi: 1e14, log: true });
      P.push({ id: "Ess", label: "Surface-state level below E_c", unit: "eV", cur: ss.level ?? 1.65, set: (D, v) => (D.top_contact.surface_states.level = v), lo: 0.5, hi: 2.5 });
    }
  }
  if (wz) {
    P.push({ id: "pol", label: "Polarization scale", unit: "%", cur: 100 * (d.polarization.scale ?? 1), set: (D, v) => (D.polarization.scale = v / 100), lo: 0, hi: 100 });
    P.push({ id: "theta", label: "Orientation θ from c", unit: "°", cur: d.orientation.theta || 0, set: (D, v) => { D.orientation.theta = v; D.orientation.preset = "custom"; }, lo: 0, hi: 90 });
  }
  swLayers().forEach(({ it, path, label }) => {
    const k = path.join("."), m = S.mat[it.material], set = (f) => (D, v) => (swGetIn(D, path)[f] = v);
    const t = +it.thickness || 1;
    P.push({ id: `L${k}.thickness`, label: `${label}: thickness`, unit: "nm", cur: t, set: set("thickness"), lo: Math.max(0.5, +(t / 10).toPrecision(2)), hi: +(2 * t).toPrecision(3) });
    if (m && m.ncomp >= 1) P.push({ id: `L${k}.x`, label: `${label}: composition x`, unit: "", cur: +it.x || 0, set: set("x"), lo: 0, hi: Math.min(1, Math.max(0.1, 2 * (+it.x || 0))) });
    if (m && m.ncomp >= 2) P.push({ id: `L${k}.y`, label: `${label}: composition y`, unit: "", cur: +it.y || 0, set: set("y"), lo: 0, hi: Math.min(1, Math.max(0.1, 2 * (+it.y || 0))) });
    if (it.doping_type && it.doping_type !== "none" && +it.doping > 0)
      P.push({ id: `L${k}.doping`, label: `${label}: ${it.doping_type}-doping`, unit: "cm⁻³", cur: +it.doping, set: set("doping"), lo: it.doping / 100, hi: it.doping * 100, log: true });
    P.push({ id: `L${k}.sheet_charge`, label: `${label}: sheet charge at top`, unit: "q cm⁻²", cur: +it.sheet_charge || 0, set: set("sheet_charge"), lo: -1e13, hi: 1e13 });
  });
  return P;
}

/** Quantities that can be plotted against the swept parameter: [key, label, unit, getter(row)]. */
function swOutputs(rows) {
  const r0 = rows.find((r) => r) || { summary: {}, layers: [] };
  const O = [
    ["ns", "Electrons, total", "cm⁻²", (r) => r.summary.ns_total, true],
    ["ps", "Holes, total", "cm⁻²", (r) => r.summary.ps_total, true],
    ["EcS", "E_c − E_F at surface", "eV", (r) => r.summary.Ec_surface],
    ["Fmax", "Peak |field|", "MV/cm", (r) => r.summary.max_field / 1000],
    ["dV", "Potential drop, top → bottom", "V", (r) => -r.summary.potential_drop],
  ];
  if (r0.summary.gate) {
    O.push(["psi", "Surface potential ψ_s", "V", (r) => r.summary.surface_potential]);
    O.push(["Qs", "Semiconductor charge Q_s", "µC/cm²", (r) => r.summary.Q_semiconductor * 1e6]);
    O.push(["C", "Capacitance −dQ_s/dV_G (low frequency)", "nF/cm²", null]);
  }
  if (r0.summary.surface_states_sigma !== undefined) {
    O.push(["sss", "Surface-state charge σ_ss/q", "cm⁻²", (r) => r.summary.surface_states_sigma]);
    O.push(["snet", "Net surface charge σ/q", "cm⁻²", (r) => r.summary.surface_net_sigma]);
  }
  if (r0.summary.quantum) {
    O.push(["qT", "Lowest QW transition e1–h1", "eV", (r) => r.summary.quantum?.transition]);
    O.push(["qL", "Its wavelength", "nm", (r) => r.summary.quantum?.wavelength]);
    O.push(["qO", "Its electron-hole overlap", "", (r) => r.summary.quantum?.overlap]);
    O.push(["qE1", "Lowest electron state E_1 − E_F", "eV", (r) => r.summary.quantum?.E1]);
  }
  r0.layers.forEach((L, i) => {
    O.push([`n${i}`, `Electrons in ${L.label}`, "cm⁻²", (r) => r.layers[i]?.ns, true]);
    O.push([`p${i}`, `Holes in ${L.label}`, "cm⁻²", (r) => r.layers[i]?.ps, true]);
  });
  return O;
}

/** 2.4552e14 -> "2.455×10<sup>14</sup>" */
function swPow(v) { const e = Math.floor(Math.log10(Math.abs(v))); return `${+(v / Math.pow(10, e)).toPrecision(4)}×10<sup>${e}</sup>`; }
const swSub = (t) => esc(t).replace(/_([A-Za-z]+)/g, "<sub>$1</sub>");   // axis titles
const swTxt = (t) => t.replace(/_/g, "");                                  // menus and CSV

function swRange(lo, hi, n, log) {
  if (n < 2) return [lo];
  if (log) {
    if (!(lo > 0 && hi > 0)) throw new Error("Log steps need positive start and end values.");
    const a = Math.log10(lo), b = Math.log10(hi);
    return Array.from({ length: n }, (_, i) => Math.pow(10, a + (b - a) * i / (n - 1)));
  }
  return Array.from({ length: n }, (_, i) => lo + (hi - lo) * i / (n - 1));
}

function swFillParams() {
  const P = swParams(), sel = $("#sw-param"), keep = sel.value;
  sel.innerHTML = P.map((p) => `<option value="${esc(p.id)}">${esc(swTxt(p.label))}${p.unit ? " (" + esc(p.unit) + ")" : ""}</option>`).join("");
  if (P.some((p) => p.id === keep)) sel.value = keep; else swDefaults();
}
function swDefaults() {
  const p = swParams().find((q) => q.id === $("#sw-param").value); if (!p) return;
  const g = (v) => (p.log || Math.abs(v) >= 1e4 ? sci(v) : String(+v.toPrecision(4)));
  $("#sw-from").value = g(p.lo); $("#sw-to").value = g(p.hi); $("#sw-log").checked = !!p.log;
  $("#sw-cur").textContent = `now ${g(p.cur)}${p.unit ? " " + p.unit : ""}`;
}

async function swRun() {
  if (SW.running) { SW.stop = true; return; }
  const p = swParams().find((q) => q.id === $("#sw-param").value);
  if (!p) return toast("Choose a parameter to sweep.", true);
  const num = (id) => Number(String($(id).value).replace(/\s/g, ""));
  const lo = num("#sw-from"), hi = num("#sw-to"), n = Math.round(num("#sw-steps"));
  if (!isFinite(lo) || !isFinite(hi)) return toast("Enter numbers for the range.", true);
  if (!(n >= 2 && n <= 201)) return toast("Use between 2 and 201 points.", true);
  let vals;
  try { vals = swRange(lo, hi, n, $("#sw-log").checked); } catch (e) { return toast(e.message, true); }
  if (p.id.endsWith(".thickness") && vals.some((v) => v <= 0)) return toast("Thickness must be positive.", true);
  if (/\.(x|y)$/.test(p.id) && vals.some((v) => v < 0 || v > 1)) return toast("Compositions run from 0 to 1.", true);
  if (p.id === "T" && vals.some((v) => v <= 0)) return toast("Temperature must be positive.", true);
  SW.running = true; SW.stop = false;
  const gen = ++SW.gen;
  $("#sw-run").textContent = "■ Stop"; $("#sw-run").classList.add("stop");
  const rows = [], base = JSON.stringify(S.design), t0 = performance.now();
  for (let i = 0; i < vals.length && !SW.stop; i++) {
    $("#sw-status").textContent = `Point ${i + 1} of ${vals.length}…`;
    await new Promise((r) => setTimeout(r, 0));
    const D = JSON.parse(base); p.set(D, vals[i]);
    try { rows.push(call("sweep_point", JSON.stringify(D), i > 0)); }
    catch (e) { rows.push(null); console.warn(`sweep point ${vals[i]}:`, e.message); }
    if (gen !== SW.gen) break;                      // a new structure was loaded meanwhile
    if (i % 5 === 4 || i === vals.length - 1) { SW.data = { p: { id: p.id, label: p.label, unit: p.unit, cur: p.cur, log: $("#sw-log").checked }, vals: vals.slice(0, rows.length), rows: rows.slice() }; swPlot(); }
  }
  if (gen !== SW.gen) { SW.running = false; $("#sw-run").textContent = "▶ Run sweep"; $("#sw-run").classList.remove("stop"); return; }
  const done = rows.length, bad = rows.filter((r) => !r || !r.summary.converged).length;
  $("#sw-status").textContent = `${done} points in ${((performance.now() - t0) / 1000).toFixed(1)} s` + (SW.stop ? " (stopped)" : "") + (bad ? ` · ${bad} not converged (×)` : "");
  SW.running = false; $("#sw-run").textContent = "▶ Run sweep"; $("#sw-run").classList.remove("stop");
}

function swSeries(o) {
  const { vals, rows } = SW.data;
  if (o[0] !== "C") return rows.map((r) => (r ? o[3](r) : null));
  // low-frequency C = dQ_gate/dV_G = -dQ_s/dV_G, centred differences on the sweep grid (nF/cm^2)
  const q = rows.map((r) => (r ? r.summary.Q_semiconductor : null));
  return vals.map((_, i) => {
    const a = Math.max(0, i - 1), b = Math.min(vals.length - 1, i + 1);
    if (q[a] === null || q[b] === null || a === b) return null;
    return -(q[b] - q[a]) / (vals[b] - vals[a]) * 1e9;
  });
}

function swPlot() {
  if (!SW.data) return;
  const O = swOutputs(SW.data.rows), sel = $("#sw-out"), keep = sel.value;
  sel.innerHTML = O.map((o) => `<option value="${esc(o[0])}">${esc(swTxt(o[1]))}${o[2] ? " (" + esc(o[2]) + ")" : ""}</option>`).join("");
  sel.value = O.some((o) => o[0] === keep) ? keep : (O.find((o) => o[0] === "C") ? "C" : O[0][0]);
  const o = O.find((q) => q[0] === sel.value);
  const { p, vals, rows } = SW.data;
  const yRaw = swSeries(o);
  const ok = rows.map((r) => r && r.summary.converged);
  // y display: absolute values with the power of ten moved into the title, or the relative change from the design
  // point when the quantity barely changes (otherwise every tick needs five or more significant digits)
  const fin = yRaw.filter((v) => v !== null && isFinite(v));
  const ymax = Math.max(...fin.map(Math.abs)), span = Math.max(...fin) - Math.min(...fin);
  const mode = $("#sw-ymode").value;
  const flat = fin.length > 1 && ymax > 0 && span / ymax < 0.02;      // changes by less than 2 % over the sweep
  const wantRel = mode === "rel";
  let y = yRaw, ytitle = `${swSub(o[1])}${o[2] ? " (" + esc(o[2]) + ")" : ""}`, hoverY = `%{customdata:.4g} ${o[2]}`;
  const ylogWanted = $("#sw-ylog").checked && yRaw.some((v) => v > 0);
  if (wantRel && !ylogWanted) {
    let iRef = 0, best = Infinity;
    vals.forEach((v, i) => { const d = Math.abs((p.log ? Math.log10(v) - Math.log10(p.cur || v) : v - p.cur)); if (yRaw[i] !== null && d < best) { best = d; iRef = i; } });
    const ref = yRaw[iRef];
    if (ref) {
      y = yRaw.map((v) => (v === null ? null : 100 * (v - ref) / Math.abs(ref)));
      const refTxt = Math.abs(ref) >= 1e4 || Math.abs(ref) < 1e-2 ? swPow(ref) : String(+ref.toPrecision(4));
      ytitle = `${swSub(o[1])}: change from ${refTxt} ${esc(o[2])} (%)`;
    }
  } else if (!ylogWanted && ymax > 0 && (ymax >= 1e4 || ymax < 1e-2)) {
    const e = Math.floor(Math.log10(ymax));
    y = yRaw.map((v) => (v === null ? null : v / Math.pow(10, e)));
    ytitle = `${swSub(o[1])} (10<sup>${e}</sup>${o[2] ? " " + esc(o[2]) : ""})`;
  }
  const tr = [{ x: vals, y, customdata: yRaw, mode: "lines+markers", name: o[1], line: { color: "#1f5fae", width: 2 }, marker: { size: 6, color: "#1f5fae" },
    hovertemplate: `${swSub(p.label)} = %{x:.4g}<br>${hoverY}<extra></extra>` }];
  const bx = [], by = [];
  vals.forEach((v, i) => { if (!ok[i]) { bx.push(v); by.push(y[i] ?? 0); } });
  if (bx.length) tr.push({ x: bx, y: by, mode: "markers", name: "not converged", marker: { symbol: "x", size: 10, color: "#c92a2a" }, hoverinfo: "skip" });
  const ylog = ylogWanted;
  const lay = {
    margin: { l: 80, r: 18, t: 12, b: 50 }, hovermode: "closest", showlegend: bx.length > 0,
    legend: { x: 0.01, xanchor: "left", y: 0.99, bgcolor: "rgba(255,255,255,0.8)" },
    font: { family: "Inter, system-ui, sans-serif", size: 12 },
    xaxis: { ...AX, title: { text: `${swSub(p.label)}${p.unit ? " (" + esc(p.unit) + ")" : ""}`, standoff: 6 }, type: p.log ? "log" : "linear", exponentformat: "power" },
    yaxis: { ...AX, title: { text: ytitle, standoff: 6 }, type: ylog ? "log" : "linear", rangemode: (!ylog && !wantRel && flat) ? "tozero" : "normal", exponentformat: "power", zeroline: !ylog, zerolinecolor: "#ced4da" },
    shapes: [{ type: "line", xref: "x", yref: "paper", x0: p.cur, x1: p.cur, y0: 0, y1: 1, line: { color: "#868e96", width: 1, dash: "dot" } }],
    annotations: [{ x: p.cur, y: 1, xref: "x", yref: "paper", yanchor: "bottom", showarrow: false, text: "design", font: { size: 10, color: "#868e96" } }],
  };
  const el = $("#plot-sweep");
  Plotly.react(el, tr, lay, PCFG).then(() => {
    setHome(el, lay);
    if (el._swBound) return; el._swBound = true;
    el.on("plotly_click", (ev) => {
      const pt = ev.points && ev.points[0]; if (!pt || !SW.data || SW.running) return;
      const q = swParams().find((z) => z.id === SW.data.p.id); if (!q) return toast("That parameter is no longer in the design.", true);
      pushHistory(true); q.set(S.design, pt.x); syncToolbar(); renderStack(); changed(false);
      solveNow();
      toast(`Design set to ${swTxt(SW.data.p.label)} = ${+pt.x.toPrecision(4)}${SW.data.p.unit ? " " + SW.data.p.unit : ""}. See the Band Diagram tab.`);
    });
  });
}

function csvSweep() {
  if (!SW.data) return toast("Run a sweep first.", true);
  const O = swOutputs(SW.data.rows), cols = O.map((o) => swSeries(o));
  const lines = [csvRow([`${swTxt(SW.data.p.label)} (${SW.data.p.unit})`, ...O.map((o) => `${swTxt(o[1])}${o[2] ? " (" + o[2] + ")" : ""}`), "converged"])];
  SW.data.vals.forEach((v, i) => lines.push(csvRow([v, ...cols.map((c) => c[i]), SW.data.rows[i] ? (SW.data.rows[i].summary.converged ? 1 : 0) : 0])));
  download(lines.join("\n"), slug() + "_sweep.csv");
}

/** Forget the previous structure's sweep: stop a running one, clear the result, re-list the parameters with fresh ranges. */
function swReset() {
  if (SW.running) SW.stop = true;
  SW.data = null; SW.gen++;
  const el = $("#plot-sweep");
  if (el && el.data) Plotly.purge(el);
  if (el) el._swBound = false;
  $("#sw-out").innerHTML = ""; $("#sw-status").textContent = "";
  $("#sw-param").innerHTML = "";
  swFillParams();
  swDefaults();
}

function initSweepTab() {
  $("#sw-param").addEventListener("change", swDefaults);
  $("#sw-run").addEventListener("click", swRun);
  $("#sw-out").addEventListener("change", swPlot);
  $("#sw-ylog").addEventListener("change", swPlot);
  $("#sw-ymode").addEventListener("change", swPlot);
  addPlotBar($("#plot-sweep"), csvSweep);
}
