/* GAMMA-Band: browser front end. The physics runs in Python (band_sim/) inside Pyodide. */
"use strict";

const VERSION = "0.2.0";
const PY_FILES = ["__init__.py", "constants.py", "fermi.py", "materials.py", "strain.py", "structure.py", "poisson.py", "quantum.py", "transport.py", "api.py"];
const EXAMPLES = [
  { sec: "Teaching basics", file: "si_pn_junction.band.json", label: "Si pn junction (1e17 / 1e17)" },
  { sec: "Teaching basics", file: "gaas_pn_junction.band.json", label: "GaAs pn junction, asymmetric doping" },
  { sec: "Teaching basics", file: "gaas_algaas_heterojunction.band.json", label: "n-AlGaAs / GaAs heterojunction (modulation doping)" },
  { sec: "Teaching basics", file: "gaas_schottky.band.json", label: "Schottky barrier on n-GaAs" },
  { sec: "MOS capacitors", file: "si_mos_inversion.band.json", label: "Si MOS capacitor, Al / 5 nm SiO₂ / p-Si, inversion (V_G = 1.5 V)" },
  { sec: "MOS capacitors", file: "si_mos_accumulation.band.json", label: "Si MOS capacitor, accumulation (V_G = −2 V)" },
  { sec: "MOS capacitors", file: "si_mos_flatband.band.json", label: "Si MOS capacitor at flat band" },
  { sec: "MOS capacitors", file: "si_hfo2_nmos.band.json", label: "TiN / HfO₂ / SiO₂ / p-Si high-k gate stack" },
  { sec: "MOS capacitors", file: "si_sige_pmos_channel.band.json", label: "SiGe buried p-channel MOS (compressive SiGe on Si)" },
  { sec: "MOS capacitors", file: "si_sige_strained_si_modfet.band.json", label: "Strained-Si n-MODFET on relaxed Si₀.₇Ge₀.₃" },
  { sec: "MOS capacitors", file: "gan_mos_hemt.band.json", label: "GaN MOS-HEMT: Ni / Al₂O₃ / AlGaN / GaN" },
  { sec: "GaAs and InP", file: "gaas_esaki_diode.band.json", label: "GaAs Esaki tunnel diode (p++/n++, band-to-band)" },
  { sec: "GaAs and InP", file: "gaas_ingaas_qw.band.json", label: "InGaAs/GaAs quantum wells in a pin diode (compressive strain)" },
  { sec: "GaAs and InP", file: "inp_ingaasp_mqw.band.json", label: "InGaAsP/InP MQW pin (1.55 µm style)" },
  { sec: "GaAs and InP", file: "inp_ingaas_inalas_hemt.band.json", label: "InAlAs/InGaAs/InP HEMT" },
  { sec: "III-nitrides", file: "algan_gan_hemt.band.json", label: "AlGaN/GaN HEMT (Ga-polar)" },
  { sec: "III-nitrides", file: "algan_gan_hemt_surface_donors.band.json", label: "AlGaN/GaN HEMT, surface donors (Ibbetson)" },
  { sec: "III-nitrides", file: "nplar_gan_algan_hemt.band.json", label: "N-polar GaN/AlGaN HEMT" },
  { sec: "III-nitrides", file: "ingan_mqw_led_cplane.band.json", label: "InGaN/GaN MQW LED, c-plane" },
  { sec: "III-nitrides", file: "ingan_mqw_led_semipolar.band.json", label: "InGaN/GaN MQW LED, semipolar (20-21)" },
  { sec: "III-nitrides", file: "ingan_mqw_led_nonpolar.band.json", label: "InGaN/GaN MQW LED, nonpolar m-plane" },
  { sec: "III-nitrides", file: "graded_algan_pol_doping.band.json", label: "Graded AlGaN: polarization doping" },
  { sec: "III-nitrides", file: "gan_tunnel_junction.band.json", label: "GaN/InGaN tunnel junction (p++/n++)" },
  { sec: "Antimonides", file: "sb_nbn_inassb_detector.band.json", label: "InAsSb/AlAsSb nBn mid-wave IR detector" },
  { sec: "Antimonides", file: "sb_ingaassb_qw_emitter.band.json", label: "InGaAsSb/AlGaAsSb QW emitter (~2 µm)" },
  { sec: "Antimonides", file: "sb_inas_alsb_hemt.band.json", label: "InAs/AlSb HEMT (Te delta doping)" },
  { sec: "Antimonides", file: "sb_inas_gasb_t2sl.band.json", label: "InAs/GaSb type-II superlattice pin (broken gap)" },
];
const CA_GAN = 5.185 / 3.189;
const ORIENTS = [
  ["c", "(0001) c-plane, Ga-polar", 0, 0, 1],
  ["cN", "(000-1) c-plane, N-polar", 0, 0, -1],
  ["m", "(10-10) m-plane, nonpolar", 1, 0, 0],
  ["a", "(11-20) a-plane, nonpolar", 1, 1, 0],
  ["s1012", "(10-12) semipolar", 1, 0, 2],
  ["s1122", "(11-22) semipolar", 1, 1, 2],
  ["s1011", "(10-11) semipolar", 1, 0, 1],
  ["s1011m", "(10-1-1) semipolar", 1, 0, -1],
  ["s2021", "(20-21) semipolar", 2, 0, 1],
  ["s2021m", "(20-2-1) semipolar", 2, 0, -1],
  ["s3031", "(30-31) semipolar", 3, 0, 1],
  ["s3031m", "(30-3-1) semipolar", 3, 0, -1],
  ["custom", "Custom angle", null, null, null],
];
function millerTheta(h, k, l) {
  if (l === 0) return 90;
  const t = Math.atan2(2 * CA_GAN * Math.sqrt(h * h + h * k + k * k), Math.sqrt(3) * Math.abs(l)) * 180 / Math.PI;
  return l > 0 ? t : 180 - t;
}

const S = { py: null, api: null, cat: [], mat: {}, design: null, sel: null, hist: [], fut: [], res: null, lastPush: 0, timer: null, collapsed: new Set(), wfHidden: new Set() };
const $ = (s, r = document) => r.querySelector(s);
const $$ = (s, r = document) => Array.from(r.querySelectorAll(s));
const esc = (s) => String(s ?? "").replace(/[&<>"]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[c]));
const clone = (o) => JSON.parse(JSON.stringify(o));

function toast(msg, err = false) {
  const t = $("#toast"); t.textContent = msg; t.className = "toast show" + (err ? " err" : "");
  clearTimeout(t._h); t._h = setTimeout(() => (t.className = "toast"), err ? 6000 : 2500);
}
function fmt(v, d = 3) {
  if (v === null || v === undefined || !isFinite(v)) return "–";
  const a = Math.abs(v);
  if (a !== 0 && (a < 1e-3 || a >= 1e5)) return v.toExponential(2).replace("e+", "e");
  return (+v.toFixed(d)).toString();
}
function sci2(v) { const a = Math.abs(+v); return a !== 0 && (a < 1e-2 || a >= 1e4) ? Number(v).toExponential(2).replace("e+", "e").replace(/\.?0+e/, "e") : String(+(+v).toPrecision(4)); }
function sci(v) { if (!v) return "0"; return Number(v).toExponential(1).replace("e+", "e").replace(".0e", "e"); }

/* ------------------------------------------------------------------ python bridge */
function call(fn, ...args) {
  const r = JSON.parse(S.api[fn](...args));
  if (!r.ok) { console.error(r.trace); throw new Error(r.error); }
  return r;
}
async function boot() {
  const msg = $("#loading-msg");
  try {
    S.py = await loadPyodide();
    msg.textContent = "Loading numpy…";
    await S.py.loadPackage("numpy");
    msg.textContent = "Loading the band-diagram engine…";
    S.py.FS.mkdirTree("/home/pyodide/band_sim");
    const ver = Date.now();
    for (const f of PY_FILES) {
      const txt = await (await fetch(`band_sim/${f}?v=${ver}`)).text();
      S.py.FS.writeFile(`/home/pyodide/band_sim/${f}`, txt);
    }
    S.py.runPython("import sys; sys.path.insert(0, '/home/pyodide')");
    S.api = S.py.pyimport("band_sim.api");
    S.cat = call("material_catalog").materials;
    S.cat.forEach((m) => (S.mat[m.key] = m));
    S.metals = call("metals").metals;
    initToolbar(); initStackViews(); initLayerEditor(); initMaterialsTab(); initSweepTab(); initBiasTab();
    addPlotBar($("#plot-bands"), csvBands); addPlotBar($("#plot-carriers"), csvBands); addPlotBar($("#plot-field"), csvField); addPlotBar($("#plot-pot"), csvField); addPlotBar($("#plot-rho"), csvField); addPlotBar($("#plot-mat"), csvMat);
    $("#about").innerHTML = window.ABOUT_HTML || "";
    let restored = false;
    try { const saved = localStorage.getItem("band-design"); if (saved) { setDesign(JSON.parse(saved), false); restored = true; } } catch (e) { /* ignore */ }
    if (!restored) await loadExample("algan_gan_hemt.band.json");
    $("#loading").classList.add("hidden");
    solveNow();
  } catch (e) {
    console.error(e);
    msg.innerHTML = `Could not start the Python engine.<br><small>${esc(e.message)}</small>`;
  }
}

/* ------------------------------------------------------------------ design model */
function blankDesign() {
  return { name: "Untitled", temperature: 300, substrate: { material: "GaN", x: 0, y: 0 }, orientation: { theta: 0, preset: "c" },
    polarization: { scale: 1, spontaneous: true, piezo: true }, top_contact: { type: "ohmic", barrier: 1.0 }, bottom_contact: { type: "ohmic" },
    stack: [newLayer({ name: "p-GaN", doping_type: "p", doping: 1e19, thickness: 100 }), newLayer({ name: "n-GaN", doping_type: "n", doping: 1e18, thickness: 300 })] };
}
function newLayer(o = {}) {
  return Object.assign({ kind: "layer", name: "Layer", material: "GaN", x: 0, y: 0, x_end: null, y_end: null, thickness: 10, doping_type: "none", doping: 0, Ea: null, relaxed: false, sheet_charge: 0 }, o);
}
function newGroup(o = {}) {
  return Object.assign({ kind: "group", name: "Wells", repeats: 3, children: [newLayer({ name: "Barrier", thickness: 10 }), newLayer({ name: "Well", material: "InGaN", x: 0.15, thickness: 3 })] }, o);
}
function getAt(path) { let items = S.design.stack, it = null; for (const i of path) { it = items[i]; if (!it) return null; items = it.children || []; } return it; }
function listOf(path) { let items = S.design.stack; for (let k = 0; k < path.length - 1; k++) items = items[path[k]].children; return items; }

function pushHistory(force = false) {
  const now = Date.now();
  if (!force && S.lastSoft && now - S.lastPush < 700) return;   // merge rapid edits (typing, slider drags) into one step
  S.lastPush = now; S.lastSoft = !force;
  S.hist.push(JSON.stringify(S.design)); if (S.hist.length > 200) S.hist.shift();
  S.fut = []; updUndo();
}
function updUndo() { $("#btn-undo").disabled = !S.hist.length; $("#btn-redo").disabled = !S.fut.length; }
function undo() { if (!S.hist.length) return; S.fut.push(JSON.stringify(S.design)); S.design = JSON.parse(S.hist.pop()); afterLoad(); }
function redo() { if (!S.fut.length) return; S.hist.push(JSON.stringify(S.design)); S.design = JSON.parse(S.fut.pop()); afterLoad(); }

function setDesign(d, hist = true) {
  if (hist && S.design) pushHistory(true);
  const b = blankDesign();
  S.design = Object.assign(b, d);
  for (const k of ["substrate", "orientation", "polarization", "top_contact", "bottom_contact"]) S.design[k] = Object.assign({}, b[k], d[k] || {});
  if (!d.stack) S.design.stack = b.stack;
  S.sel = S.design.stack.length ? [0] : null;
  S.wfHidden.clear();                    // a new structure: every wavefunction shown again
  afterLoad();
  resetTabs();
}
/** A new structure was loaded (template, file, New): reset the Sweep and Materials tabs to match it. */
function resetTabs() {
  if (typeof swReset === "function") swReset();
  if (typeof biReset === "function") biReset();
  const semi = flatLayers().filter((l) => S.mat[l.material] && S.mat[l.material].crystal !== "amorph");
  const L = semi.find((l) => S.mat[l.material].ncomp >= 1) || semi[0]          // an alloy layer if there is one
    || { material: S.design.substrate.material, x: S.design.substrate.x, y: S.design.substrate.y };
  if (S.mat[L.material]) {
    $("#m-mat").value = L.material;
    $("#m-x").value = +L.x || (S.mat[L.material].ncomp >= 1 ? 0.3 : 0);
    $("#m-y").value = +L.y || 0;
  }
  if ($("#tab-materials").classList.contains("active")) plotMaterial();
}
function afterLoad() {
  updUndo(); syncToolbar(); renderStack(); renderProps(); changed(false);
}
function changed(hist = true) {
  if (hist) pushHistory();
  if ($("#tab-sweep") && $("#tab-sweep").classList.contains("active") && typeof swFillParams === "function") swFillParams();
  try { localStorage.setItem("band-design", JSON.stringify(S.design)); } catch (e) { /* ignore */ }
  renderFoot(); syncWz();
  if ($("#g-auto").checked) { clearTimeout(S.timer); S.timer = setTimeout(solveNow, 120); }
  else $("#status").textContent = "Changed: press Solve";
}

/* ------------------------------------------------------------------ toolbar */
function matOptions(sel, filter = null) {
  const groups = {};
  S.cat.forEach((m) => { if (!filter || filter(m)) (groups[m.system] = groups[m.system] || []).push(m); });
  sel.innerHTML = Object.entries(groups).map(([g, ms]) => `<optgroup label="${esc(g)}">${ms.map((m) => `<option value="${m.key}">${esc(m.label)}</option>`).join("")}</optgroup>`).join("");
}
function initToolbar() {
  matOptions($("#g-sub"), (m) => m.crystal !== "amorph");
  $("#g-orient").innerHTML = ORIENTS.map((o) => `<option value="${o[0]}">${esc(o[1])}</option>`).join("");
  $("#example-list").innerHTML = (() => {
    let html = "", sec = null;
    EXAMPLES.forEach((e) => { if (e.sec !== sec) { html += `<div class="menu-sep" style="text-transform:none;letter-spacing:0">${esc(e.sec)}</div>`; sec = e.sec; }
      html += `<button data-example="${e.file}">${esc(e.label)}</button>`; });
    return html;
  })();
  $$("[data-menu]").forEach((b) => b.addEventListener("click", (ev) => { ev.stopPropagation(); $("#menu-" + b.dataset.menu).classList.toggle("open"); }));
  document.addEventListener("click", () => $$(".menu-list").forEach((m) => m.classList.remove("open")));
  $("#example-list").addEventListener("click", (ev) => { const f = ev.target.dataset.example; if (f) loadExample(f); });
  $$("[data-act]").forEach((b) => b.addEventListener("click", () => act(b.dataset.act)));
  $("#btn-run").addEventListener("click", solveNow);
  $("#btn-undo").addEventListener("click", undo);
  $("#btn-redo").addEventListener("click", redo);
  $("#file-input").addEventListener("change", openFile);
  document.addEventListener("keydown", (e) => {
    const inField = /INPUT|SELECT|TEXTAREA/.test(document.activeElement?.tagName) || document.activeElement?.isContentEditable;
    if ((e.ctrlKey || e.metaKey) && e.key === "Enter") { e.preventDefault(); solveNow(); }
    else if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === "z" && !inField) { e.preventDefault(); e.shiftKey ? redo() : undo(); }
    else if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === "y" && !inField) { e.preventDefault(); redo(); }
  });
  const g = (id, fn) => $(id).addEventListener("change", () => { pushHistory(true); fn($(id)); syncToolbar(); renderStack(); changed(false); });
  g("#g-temp", (el) => (S.design.temperature = Math.max(1, +el.value || 300)));
  g("#g-sub", (el) => { S.design.substrate = { material: el.value, x: 0, y: 0 }; });
  g("#g-subx", (el) => (S.design.substrate.x = Math.min(1, Math.max(0, +el.value || 0))));
  g("#g-orient", (el) => {
    const o = ORIENTS.find((r) => r[0] === el.value);
    S.design.orientation.preset = el.value;
    if (o && o[2] !== null) S.design.orientation.theta = +millerTheta(o[2], o[3], o[4]).toFixed(2);
    if (el.value === "cN") S.design.orientation.theta = 180;
  });
  g("#g-theta", (el) => { S.design.orientation.theta = Math.min(180, Math.max(0, +el.value || 0)); S.design.orientation.preset = "custom"; });
  g("#g-pscale", (el) => (S.design.polarization.scale = Math.max(0, +el.value || 0) / 100));
  g("#g-bstrain", (el) => (S.design.polarization.band_strain = el.checked));
  g("#g-ivstrain", (el) => (S.design.polarization.iv_strain = el.checked));
  g("#g-offsets", (el) => (S.design.polarization.offsets = el.value));
  g("#g-zboffsets", (el) => (S.design.polarization.zb_offsets = el.value));
  g("#g-polset", (el) => (S.design.polarization.set = el.value));
  $("#warnings").addEventListener("click", () => {
    const box = $("#warnings");
    if (box.classList.contains("none")) return;
    box.classList.toggle("open");
    if (S.res) renderWarnings();
  });
  g("#g-shear", (el) => (S.design.polarization.shear = el.value));
  g("#g-cbstrain", (el) => (S.design.polarization.strain_set = el.value));
  g("#g-top", (el) => (S.design.top_contact.type = el.value));
  g("#g-barrier", (el) => (S.design.top_contact.barrier = +el.value || 0));
  g("#g-bot", (el) => (S.design.bottom_contact.type = el.value));
  const ssOf = () => (S.design.top_contact.surface_states = Object.assign({ enabled: false, model: "donor", density: 2e13, level: 1.65, dit: 1e13, cnl: 1.0 }, S.design.top_contact.surface_states || {}));
  g("#g-ss-on", (el) => (ssOf().enabled = el.checked));
  g("#g-ss-model", (el) => (ssOf().model = el.value));
  g("#g-ss-level", (el) => (ssOf().level = +el.value || 0));
  g("#g-ss-cnl", (el) => (ssOf().cnl = +el.value || 0));
  const numIn = (key) => (el) => { const v = Number(String(el.value).replace(/\s/g, "")); if (isFinite(v) && v >= 0) ssOf()[key] = v; else { toast("Enter a density such as 2e13", true); el.value = sci(ssOf()[key]); } };
  g("#g-ss-n", numIn("density"));
  g("#g-ss-dit", numIn("dit"));
  const qOf = () => (S.design.quantum = Object.assign({ enabled: false, region: "auto", x0: null, x1: null }, S.design.quantum || {}));
  g("#g-q-on", (el) => {
    const q = qOf(); q.enabled = el.checked;
    if (q.enabled && S.res && q.x0 === null) { q.x0 = 0; q.x1 = +Math.min(S.res.summary.total_thickness, 100).toFixed(1); }
  });
  g("#g-q-region", (el) => (qOf().region = el.value));
  g("#g-q-kp", (el) => (qOf().hole_kp = el.checked));
  const bOf = () => (S.design.bias = Object.assign({ thermionic: false, tunnel: false }, S.design.bias || {}));
  g("#bi-te", (el) => (bOf().thermionic = el.checked));
  g("#bi-tun", (el) => (bOf().tunnel = el.checked));
  g("#bi-tunm", (el) => (bOf().tunnel_model = el.value));
  g("#bi-btbt", (el) => (bOf().btbt = el.checked));
  [["#bi-rct", "rc_top"], ["#bi-rcb", "rc_bottom"], ["#bi-rs", "r_ohm"], ["#bi-area", "area"]].forEach(([id, k]) =>
    g(id, (el) => { const v = Math.max(0, parseFloat(el.value) || 0); el.value = v ? String(v) : ""; bOf()[k] = v; }));
  g("#g-q-x0", (el) => (qOf().x0 = Math.max(0, +el.value || 0)));
  g("#g-q-x1", (el) => (qOf().x1 = Math.max(0, +el.value || 0)));
  $("#design-name").addEventListener("blur", () => { const n = $("#design-name").textContent.trim() || "Untitled"; if (n !== S.design.name) { pushHistory(true); S.design.name = n; changed(false); } });
  $("#design-name").addEventListener("keydown", (e) => { if (e.key === "Enter") { e.preventDefault(); e.target.blur(); } });
  $$("#tabs button").forEach((b) => b.addEventListener("click", () => {
    $$("#tabs button").forEach((x) => x.classList.toggle("active", x === b));
    $$(".tab").forEach((t) => t.classList.toggle("active", t.id === "tab-" + b.dataset.tab));
    if (b.dataset.tab === "bands") resizePlots();
    if (b.dataset.tab === "materials") plotMaterial();
    if (b.dataset.tab === "sweep") { swFillParams(); const e = $("#plot-sweep"); if (e.data) Plotly.Plots.resize(e); }
  }));
  $("#wf-all").addEventListener("click", () => {
    S.wfHidden.clear(); renderQStates();
    if (!$("#o-wf").checked) { $("#o-wf").checked = true; plotBands(); } else applyWfVisibility();
  });
  $("#plot-bands")._exportFig = () => {
    const el = $("#plot-bands");
    if ($("#wf-export").checked || !el.data.some((t) => t.legend === "legend2")) return null;
    const lay = Object.assign({}, el.layout); delete lay.legend2;
    return { fig: { data: el.data.map((t) => (t.legend === "legend2" ? Object.assign({}, t, { showlegend: false }) : t)), layout: lay }, height: 470 };
  };
  ["#o-carriers", "#o-field", "#o-pot", "#o-rho", "#o-dep", "#o-wf", "#o-valleys", "#o-vac", "#o-shade", "#o-units"].forEach((id) => $(id).addEventListener("change", plotBands));
  ["#o-xmin", "#o-xmax"].forEach((id) => $(id).addEventListener("change", () => {
    const sc = $("#o-units").value === "um" ? 1000 : 1, a = $("#o-xmin").value, b = $("#o-xmax").value;
    S.design.view = { xmin: a === "" ? null : +a * sc, xmax: b === "" ? null : +b * sc };
    try { localStorage.setItem("band-design", JSON.stringify(S.design)); } catch (e) { /* ignore */ }
    plotBands();
  }));
  window.addEventListener("resize", resizePlots);
  $("#g-metal").innerHTML = S.metals.map((m) => `<option value="${esc(m.name)}">${esc(m.name)} (${m.workfunction} eV)</option>`).join("") + `<option value="custom">Custom</option>`;
  g("#g-metal", (el) => { S.design.top_contact.metal = el.value === "custom" ? "metal" : el.value; const m = S.metals.find((x) => x.name === el.value); if (m) S.design.top_contact.workfunction = m.workfunction; });
  g("#g-wf", (el) => { S.design.top_contact.workfunction = +el.value || 4.1; S.design.top_contact.metal = "metal"; });
  g("#g-vg", (el) => (S.design.top_contact.voltage = +el.value || 0));
  $("#g-vg-r").addEventListener("input", () => { pushHistory(); S.design.top_contact.voltage = +$("#g-vg-r").value; $("#g-vg").value = S.design.top_contact.voltage; renderStack(); changed(false); });
}
function syncToolbar() {
  const d = S.design;
  $("#design-name").textContent = d.name || "Untitled";
  $("#g-temp").value = d.temperature;
  $("#g-sub").value = d.substrate.material;
  const sm = S.mat[d.substrate.material];
  $("#g-subx").style.display = sm && sm.ncomp >= 1 ? "" : "none";
  $("#g-subx").value = d.substrate.x || 0;
  $("#g-orient").value = d.orientation.preset || "custom";
  $("#g-theta").value = d.orientation.theta;
  $("#g-pscale").value = Math.round((d.polarization.scale ?? 1) * 100);
  $("#g-bstrain").checked = d.polarization.band_strain !== false;
  $("#g-ivstrain").checked = d.polarization.iv_strain !== false;
  $("#g-offsets").value = d.polarization.offsets === "vm2003" ? "vm2003" : "70:30";
  $("#g-zboffsets").value = ["vm2001", "linear"].includes(d.polarization.zb_offsets) ? d.polarization.zb_offsets : "auto";
  $("#g-polset").value = ["romanov", "ambacher2002", "prodhomme2013", "ambacher2021", "karpov2007", "dreyer2016", "auto"].includes(d.polarization.set) ? d.polarization.set : "romanov";
  $("#g-shear").value = d.polarization.shear === "romanov2006" ? "romanov2006" : "textbook";
  $("#g-cbstrain").value = ["hydrostatic", "yan2014", "cc1996"].includes(d.polarization.strain_set) ? d.polarization.strain_set : "vm2003";
  $("#g-top").value = d.top_contact.type;
  $("#g-barrier").value = d.top_contact.barrier ?? 1.0;
  $("#g-barrier-w").style.display = d.top_contact.type === "schottky" ? "" : "none";
  $("#g-bot").value = d.bottom_contact.type || "ohmic";
  const ss = Object.assign({ enabled: false, model: "donor", density: 2e13, level: 1.65, dit: 1e13, cnl: 1.0 }, d.top_contact.surface_states || {});
  $("#g-ss-w").style.display = d.top_contact.type === "free" ? "" : "none";
  $("#g-ss-on").checked = !!ss.enabled;
  $("#g-ss-opts").style.display = ss.enabled ? "" : "none";
  $("#g-ss-model").value = ss.model;
  $("#g-ss-level-w").style.display = ss.model === "dit" ? "none" : "";
  $("#g-ss-dit-w").style.display = ss.model === "dit" ? "" : "none";
  $("#g-ss-n").value = sci(ss.density); $("#g-ss-level").value = ss.level;
  $("#g-ss-dit").value = sci(ss.dit); $("#g-ss-cnl").value = ss.cnl;
  const tc = d.top_contact, isGate = tc.type === "gate";
  $("#g-gate-w").style.display = isGate ? "" : "none";
  if (isGate) {
    const known = S.metals.find((m) => m.name === tc.metal && Math.abs(m.workfunction - tc.workfunction) < 1e-9);
    $("#g-metal").value = known ? known.name : "custom";
    $("#g-wf").value = tc.workfunction ?? 4.08;
    $("#g-vg").value = tc.voltage ?? 0; $("#g-vg-r").value = tc.voltage ?? 0;
  }
  const q = Object.assign({ enabled: false, region: "auto", x0: null, x1: null }, d.quantum || {});
  $("#g-q-on").checked = !!q.enabled;
  $("#g-q-opts").style.display = q.enabled ? "" : "none";
  $("#g-q-region").value = q.region === "manual" ? "manual" : "auto";
  $("#g-q-man").style.display = q.region === "manual" ? "" : "none";
  $("#g-q-x0").value = q.x0 ?? ""; $("#g-q-x1").value = q.x1 ?? "";
  $("#g-q-kp").checked = !!q.hole_kp;
  $("#bi-te").checked = !!(d.bias && d.bias.thermionic);
  $("#bi-tun").checked = !!(d.bias && d.bias.tunnel);
  $("#bi-btbt").checked = !!(d.bias && d.bias.btbt);
  $("#bi-tunm").value = (d.bias && d.bias.tunnel_model) || "full";
  if (d.bias && +d.bias.r_series && !+d.bias.r_ohm) {   // v0.3.26 designs: series resistance in ohm cm^2 -> ohm at the device area
    d.bias.r_ohm = +d.bias.r_series / (+d.bias.area || 1e-3); delete d.bias.r_series;
  }
  [["#bi-rct", "rc_top"], ["#bi-rcb", "rc_bottom"], ["#bi-rs", "r_ohm"], ["#bi-area", "area"]].forEach(([id, k]) => { const v = d.bias && +d.bias[k]; $(id).value = v ? String(v) : ""; });
  $("#g-q-kp-l").style.display = flatLayers().some((l) => S.mat[l.material] && S.mat[l.material].crystal === "wz") ? "" : "none";
  syncZoom(); syncWz();
}
function syncWz() {
  const wz = S.mat[S.design.substrate.material]?.crystal === "wz" || flatLayers().some((l) => S.mat[l.material]?.crystal === "wz");
  $$(".wz-only").forEach((e) => (e.style.display = wz ? "" : "none"));
  const inas = flatLayers().some((l) => ["InGaAs", "InAlAs", "AlGaInAs"].includes(l.material));
  $$(".inas-only").forEach((e) => (e.style.display = inas ? "" : "none"));
  const sub = S.design.substrate, sm = S.mat[sub.material];
  const ivMis = sm?.crystal === "dia" && flatLayers().some((l) => S.mat[l.material]?.crystal === "dia" && !l.relaxed
    && (l.material !== sub.material || (sm.ncomp >= 1 && Math.abs((+l.x || 0) - (+sub.x || 0)) > 1e-6) || l.x_end != null));
  $$(".iv-only").forEach((e) => (e.style.display = ivMis ? "" : "none"));
}
function syncZoom() {
  const v = S.design.view || {}, sc = $("#o-units").value === "um" ? 1e-3 : 1;
  $("#o-xmin").value = v.xmin === null || v.xmin === undefined ? "" : +(v.xmin * sc).toPrecision(6);
  $("#o-xmax").value = v.xmax === null || v.xmax === undefined ? "" : +(v.xmax * sc).toPrecision(6);
}

/* ------------------------------------------------------------------ stack list */
const MAT_COLORS = { GaAs: "#5c7cfa", AlAs: "#91a7ff", AlGaAs: "#74c0fc", InGaAs: "#f783ac", InAs: "#e64980", InP: "#38d9a9", InAlAs: "#63e6be",
  InGaP: "#a9e34b", AlInP: "#c0eb75", GaAsP: "#ffd43b", InAsP: "#20c997", GaP: "#fcc419", AlP: "#ffe066", InGaAsP: "#da77f2", AlGaInAs: "#b197fc",
  GaN: "#4dabf7", AlN: "#ced4da", InN: "#f06595", AlGaN: "#a5d8ff", InGaN: "#ff8787", AlInN: "#d0bfff", AlInGaN: "#e599f7", Si: "#868e96",
  SiO2: "#ffd8a8", Si3N4: "#b2f2bb", Al2O3: "#ffec99", HfO2: "#d0bfff", ZrO2: "#99e9f2" };
function colorOf(L) { return MAT_COLORS[L.material] || "#adb5bd"; }
function compText(L) {
  const m = S.mat[L.material]; if (!m || !m.ncomp) return "";
  const f = (v) => (+(+v || 0).toFixed(3)).toString();
  let s = "x=" + f(L.x) + (L.x_end !== null && L.x_end !== undefined && L.x_end !== "" ? "→" + f(L.x_end) : "");
  if (m.ncomp > 1) s += " y=" + f(L.y) + (L.y_end !== null && L.y_end !== undefined && L.y_end !== "" ? "→" + f(L.y_end) : "");
  return s;
}
function dopText(L) {
  if (L.doping_type === "n" && L.doping > 0) return `<span class="dop-n">n ${sci(L.doping)}</span>`;
  if (L.doping_type === "p" && L.doping > 0) return `<span class="dop-p">p ${sci(L.doping)}</span>`;
  return `<span style="color:var(--muted)">undoped</span>`;
}
function renderStack() {
  const box = $("#stack");
  const rows = [];
  const tc = S.design.top_contact;
  rows.push(`<div class="row boundary">${topText()}</div>`);
  const walk = (items, path, depth) => items.forEach((it, i) => {
    const p = path.concat(i), key = p.join(".");
    const sel = S.sel && S.sel.join(".") === key ? " sel" : "";
    const pad = `style="padding-left:${10 + depth * 16}px"`;
    if (it.kind === "group") {
      const open = !S.collapsed.has(key);
      rows.push(`<div class="row group${sel}" data-path="${key}" ${pad}><span class="nm"><span class="caret" data-tog="${key}">${open ? "▾" : "▸"}</span><span class="t">${esc(it.name)}</span>
        <span class="rep">× <input type="number" min="1" max="500" value="${it.repeats}" data-rep="${key}"></span></span><span></span><span></span></div>`);
      if (open) walk(it.children, p, depth + 1);
    } else {
      const graded = (it.x_end !== null && it.x_end !== undefined && it.x_end !== "") || (it.y_end !== null && it.y_end !== undefined && it.y_end !== "");
      rows.push(`<div class="row${sel}" data-path="${key}" ${pad}><span class="nm"><span class="sw" style="background:${colorOf(it)}"></span><span class="t">${esc(it.name)}</span>${graded ? '<span class="badge grade">graded</span>' : ""}${it.relaxed ? '<span class="badge">relaxed</span>' : +it.relaxation ? `<span class="badge">${+it.relaxation}% relaxed</span>` : ""}</span>
        <span class="mat" title="${esc(S.mat[it.material]?.label || it.material)} ${esc(compText(it))}">${esc(S.mat[it.material]?.label || it.material)} <small>${esc(compText(it))}</small></span>
        <span class="num">${fmt(+it.thickness, 2)}</span><span class="num">${dopText(it)}</span></div>`);
    }
  });
  walk(S.design.stack, [], 0);
  const sub = S.design.substrate, sm = S.mat[sub.material];
  rows.push(`<div class="row boundary">${subText()}</div>`);
  box.innerHTML = rows.join("");
  $$(".row[data-path]", box).forEach((r) => r.addEventListener("click", (e) => {
    if (e.target.dataset.tog) { const k = e.target.dataset.tog; S.collapsed.has(k) ? S.collapsed.delete(k) : S.collapsed.add(k); renderStack(); return; }
    if (e.target.dataset.rep) return;
    S.sel = r.dataset.path.split(".").map(Number); renderStack(); renderProps();
  }));
  $$("input[data-rep]", box).forEach((inp) => inp.addEventListener("change", () => {
    const g = getAt(inp.dataset.rep.split(".").map(Number)); pushHistory(true);
    g.repeats = Math.max(1, Math.min(500, Math.round(+inp.value || 1))); renderStack(); if (S.sel && S.sel.join(".") === inp.dataset.rep) renderProps(); changed(false);
  }));
  renderFoot();
  renderDiagramView();
}
function flatLayers(items = S.design.stack) {
  const out = [];
  items.forEach((it) => { if (it.kind === "group") { for (let r = 0; r < Math.max(1, it.repeats); r++) out.push(...flatLayers(it.children)); } else out.push(it); });
  return out;
}
function renderFoot() {
  const L = flatLayers();
  const tot = L.reduce((s, l) => s + (+l.thickness || 0), 0);
  $("#stack-foot").innerHTML = `<span>${L.length} layers</span><span>total ${fmt(tot, 1)} nm</span>`;
}

function act(a) {
  $$(".menu-list").forEach((m) => m.classList.remove("open"));
  const sel = S.sel, d = S.design;
  const insertAfter = (item) => {
    pushHistory(true);
    if (!sel) { d.stack.push(item); S.sel = [d.stack.length - 1]; }
    else { const list = listOf(sel); list.splice(sel[sel.length - 1] + 1, 0, item); S.sel = sel.slice(0, -1).concat(sel[sel.length - 1] + 1); }
    renderStack(); renderProps(); changed(false);
  };
  switch (a) {
    case "new": setDesign(blankDesign()); break;
    case "open": $("#file-input").value = ""; $("#file-input").click(); break;
    case "save": download(JSON.stringify(stripDesign(), null, 2), slug() + ".band.json", "application/json"); break;
    case "csv-bands": csvBands(); break;
    case "csv-field": csvField(); break;
    case "csv-layers": csvLayers(); break;
    case "add-layer": { const cur = sel ? getAt(sel) : null; insertAfter(newLayer(cur && cur.kind === "layer" ? { ...clone(cur), name: cur.name } : {})); break; }
    case "add-group": insertAfter(newGroup()); break;
    case "dup": if (sel) insertAfter(clone(getAt(sel))); break;
    case "del": if (sel) { pushHistory(true); const list = listOf(sel); list.splice(sel[sel.length - 1], 1);
      if (list.length) S.sel = sel.slice(0, -1).concat(Math.min(sel[sel.length - 1], list.length - 1)); else S.sel = sel.length > 1 ? sel.slice(0, -1) : null;
      renderStack(); renderProps(); changed(false); } break;
    case "up": case "down": if (sel) { const list = listOf(sel), i = sel[sel.length - 1], j = a === "up" ? i - 1 : i + 1;
      if (j < 0 || j >= list.length) return; pushHistory(true); [list[i], list[j]] = [list[j], list[i]]; S.sel = sel.slice(0, -1).concat(j); renderStack(); changed(false); } break;
    case "indent": if (sel) { const list = listOf(sel), i = sel[sel.length - 1], above = list[i - 1];
      if (!above || above.kind !== "group") { toast("Indent moves a layer into the group just above it."); return; }
      pushHistory(true); const [it] = list.splice(i, 1); above.children.push(it); S.sel = sel.slice(0, -1).concat(i - 1, above.children.length - 1); renderStack(); renderProps(); changed(false); } break;
    case "outdent": if (sel && sel.length > 1) { pushHistory(true); const list = listOf(sel), [it] = list.splice(sel[sel.length - 1], 1);
      const gpath = sel.slice(0, -1), outer = listOf(gpath); outer.splice(gpath[gpath.length - 1] + 1, 0, it); S.sel = gpath.slice(0, -1).concat(gpath[gpath.length - 1] + 1);
      renderStack(); renderProps(); changed(false); } break;
  }
}

/* ------------------------------------------------------------------ properties */
function renderProps() {
  const box = $("#props");
  const it = S.sel ? getAt(S.sel) : null;
  if (!it) { box.innerHTML = `<div class="empty">Select a layer or group to edit it.</div>`; $("#props-title").textContent = "Properties"; return; }
  if (it.kind === "group") {
    $("#props-title").textContent = "Group";
    box.innerHTML = `<div class="form"><label>Name</label><input type="text" data-f="name" value="${esc(it.name)}">
      <label>Repeats</label><div class="pair"><input type="number" data-f="repeats" min="1" max="500" step="1" value="${it.repeats}"><span class="hint">the layers inside are repeated this many times, top to bottom</span></div></div>`;
  } else {
    $("#props-title").textContent = "Layer";
    const m = S.mat[it.material] || {};
    const graded = (it.x_end !== null && it.x_end !== undefined && it.x_end !== "") || (it.y_end !== null && it.y_end !== undefined && it.y_end !== "");
    let def = null;
    try { def = call("material_info", it.material, +it.x || 0, +it.y || 0, +S.design.temperature).material; } catch (e) { /* ignore */ }
    const slider = (f, v, lab) => `<label>${lab}</label><div class="pair"><input type="range" min="0" max="1" step="0.005" data-f="${f}" value="${v}"><input type="number" min="0" max="1" step="0.01" data-f="${f}" value="${v}"></div>`;
    let h = `<div class="form"><label>Name</label><input type="text" data-f="name" value="${esc(it.name)}">
      <label>Material</label><select data-f="material" id="p-mat"></select>`;
    if (m.ncomp >= 1) {
      h += `<div class="full hint" style="margin-left:138px">${esc(m.comp)}</div>`;
      h += slider("x", +it.x || 0, graded ? "x at top" : "x");
      if (graded && it.x_end !== null && it.x_end !== "" && it.x_end !== undefined) h += slider("x_end", +it.x_end, "x at bottom");
      if (m.ncomp >= 2) { h += slider("y", +it.y || 0, graded ? "y at top" : "y"); if (graded && it.y_end !== null && it.y_end !== "" && it.y_end !== undefined) h += slider("y_end", +it.y_end, "y at bottom"); }
      h += `<label></label><label><input type="checkbox" data-f="graded" ${graded ? "checked" : ""}> Linearly graded composition</label>`;
    }
    h += `<label>Thickness</label><div class="pair"><input type="number" data-f="thickness" min="0" step="1" title="The arrows change the thickness by 1 nm; any value can be typed" value="${it.thickness}"> nm</div>
      <div class="sec-h">Doping</div>
      <label>Type</label><select data-f="doping_type"><option value="none">Undoped</option><option value="n">n-type (donors)</option><option value="p">p-type (acceptors)</option></select>`;
    if (it.doping_type === "n" || it.doping_type === "p") {
      const dflt = def ? (it.doping_type === "n" ? def.Ed : def.Ea) : null;
      h += `<label>Concentration</label><div class="pair"><input type="text" data-f="doping" value="${sci(it.doping)}" style="width:110px"> cm⁻³</div>
        <label>Ionization energy</label><div class="pair"><input type="number" data-f="Ea" step="1" min="0" value="${it.Ea ?? ""}" placeholder="${dflt !== null ? fmt(dflt, 1) : ""}" style="width:96px"> meV <span class="hint">blank = default ${dflt !== null ? fmt(dflt, 1) + " meV" : ""}</span></div>`;
    }
    h += `<div class="sec-h">Interface charge</div><label title="Fixed sheet charge on the top face of this layer, e.g. oxide fixed charge Qf or surface donors (positive = positive charge)">Sheet charge</label>
      <div class="pair"><input type="text" data-f="sheet_charge" value="${+it.sheet_charge ? sci(it.sheet_charge) : "0"}" style="width:110px"> q·cm⁻² <span class="hint">at the top of this layer</span></div>`;
    if (S.mat[it.material]?.crystal !== "amorph") {
      let td = {};
      try { td = call("transport_defaults", JSON.stringify(it)); } catch (_) { /* */ }
      const tf = (f, lab, unit, tip) => `<label title="${tip}">${lab}</label><div class="pair"><input type="text" data-f="${f}" value="${it[f] !== undefined && it[f] !== null && it[f] !== "" ? sci2(it[f]) : ""}" placeholder="${td[f] !== undefined ? sci2(td[f]) : ""}" style="width:96px"> ${unit}</div>`;
      h += `<details class="full tr-sec"${["mu_n", "mu_p", "tau_n", "tau_p", "B", "C"].some((f) => it[f] !== undefined && it[f] !== null && it[f] !== "") ? " open" : ""}><summary class="sec-h">Transport (Bias tab)</summary><div class="form">`
        + tf("mu_n", "Electron mobility", "cm²/Vs", "Low-field electron mobility; blank = material default")
        + tf("mu_p", "Hole mobility", "cm²/Vs", "Low-field hole mobility; blank = material default")
        + tf("tau_n", "SRH lifetime τ<sub>n</sub>", "s", "Shockley-Read-Hall electron lifetime; blank = default")
        + tf("tau_p", "SRH lifetime τ<sub>p</sub>", "s", "Shockley-Read-Hall hole lifetime; blank = default")
        + tf("B", "Radiative B", "cm³/s", "Radiative recombination coefficient; blank = default")
        + tf("C", "Auger C", "cm⁶/s", "Auger coefficient (electrons and holes); blank = default")
        + `</div></details>`;
    }
    if (S.mat[it.material]?.crystal !== "amorph") h += `<div class="sec-h">Strain</div><label></label><label title="Unchecked: coherently strained to the substrate's in-plane lattice"><input type="checkbox" data-f="relaxed" ${it.relaxed ? "checked" : ""}> Fully relaxed (no strain, no piezoelectric charge)</label>`
      + (it.relaxed ? "" : `<label title="Partial relaxation toward the layer's own lattice constant: 0% = pseudomorphic on the substrate, 100% = fully relaxed">Relaxation</label><span><input type="number" data-f="relaxation" min="0" max="100" step="5" value="${+it.relaxation || 0}" style="width:70px"> %</span>`);
    if (def) h += `<div class="full hint">Unstrained at ${fmt(+S.design.temperature, 0)} K: E<sub>g</sub> = ${fmt(def.Eg)} eV, a = ${fmt(def.a, 4)} Å${def.c ? ", c = " + fmt(def.c, 4) + " Å" : ""}, ε<sub>r</sub> = ${fmt(def.eps, 2)}</div>`;
    h += `</div>`;
    box.innerHTML = h;
    matOptions($("#p-mat")); $("#p-mat").value = it.material;
    const dt = $("[data-f=doping_type]", box); if (dt) dt.value = it.doping_type || "none";
  }
  $$("[data-f]", box).forEach((el) => {
    const live = el.type === "range";
    el.addEventListener(live ? "input" : "change", () => editField(it, el));
  });
}
function editField(it, el) {
  const f = el.dataset.f;
  pushHistory();
  let rerender = false;
  if (f === "name") it.name = el.value;
  else if (f === "repeats") it.repeats = Math.max(1, Math.min(500, Math.round(+el.value || 1)));
  else if (f === "material") { it.material = el.value; const m = S.mat[el.value]; if (!m.ncomp) { it.x = 0; it.y = 0; it.x_end = null; it.y_end = null; } rerender = true; }
  else if (["x", "y", "x_end", "y_end"].includes(f)) {
    it[f] = Math.min(1, Math.max(0, +el.value || 0));
    $$(`[data-f=${f}]`, $("#props")).forEach((o) => { if (o !== el) o.value = it[f]; });
  }
  else if (f === "graded") { if (el.checked) { it.x_end = it.x; if (S.mat[it.material].ncomp > 1) it.y_end = it.y; } else { it.x_end = null; it.y_end = null; } rerender = true; }
  else if (f === "thickness") it.thickness = Math.max(0.01, +el.value || 1);
  else if (f === "doping_type") { it.name = retypeName(it.name, it.doping_type, el.value); it.doping_type = el.value; if (el.value !== "none" && !it.doping) it.doping = 1e18; rerender = true; }
  else if (f === "doping") { const v = Number(String(el.value).replace(/\s/g, "")); if (isFinite(v) && v >= 0) it.doping = v; else { toast("Doping must be a number such as 1e18", true); el.value = sci(it.doping); return; } }
  else if (f === "sheet_charge") { const v = Number(String(el.value).replace(/\s/g, "")); if (isFinite(v)) it.sheet_charge = v; else { toast("Sheet charge must be a number such as 1e12 or -5e11", true); el.value = sci(it.sheet_charge || 0); return; } }
  else if (f === "Ea") it.Ea = el.value === "" ? null : Math.max(0, +el.value);
  else if (["mu_n", "mu_p", "tau_n", "tau_p", "B", "C"].includes(f)) {
    const t = String(el.value).replace(/\s/g, "");
    if (t === "") delete it[f];
    else { const v = Number(t); if (isFinite(v) && v >= 0) it[f] = v; else { toast("Enter a number such as 1e-9, or leave blank for the default", true); el.value = it[f] ?? ""; return; } }
  }
  else if (f === "relaxed") { it.relaxed = el.checked; rerender = true; }
  else if (f === "relaxation") it.relaxation = Math.min(100, Math.max(0, +el.value || 0));
  renderStack();
  if (rerender) renderProps();
  changed(false);
}

/* ------------------------------------------------------------------ files */
function stripDesign() { const d = clone(S.design); d.app = "GAMMA-Band"; d.version = VERSION; return d; }
const slug = () => (S.design?.name || "band").replace(/[^\w.-]+/g, "_");
function download(text, name, type = "text/csv") {
  const a = document.createElement("a"); a.href = URL.createObjectURL(new Blob([text], { type })); a.download = name; a.click();
  setTimeout(() => URL.revokeObjectURL(a.href), 2000);
}
function openFile(ev) {
  const f = ev.target.files[0]; if (!f) return;
  f.text().then((t) => { setDesign(JSON.parse(t)); toast(`Opened ${f.name}`); }).catch((e) => toast("Could not open the file: " + e.message, true));
}
async function loadExample(file) {
  try { const d = await (await fetch("examples/" + file, { cache: "no-cache" })).json(); setDesign(d); }
  catch (e) { toast("Could not load the example: " + e.message, true); }
}

/* ------------------------------------------------------------------ solve and plot */
function solveNow() {
  clearTimeout(S.timer);
  const st = $("#status");
  try {
    const t0 = performance.now();
    S.res = call("solve_equilibrium", JSON.stringify(S.design));
    const ms = performance.now() - t0;
    st.className = "status";
    st.textContent = `${S.res.summary.cells} cells · ${S.res.summary.iterations} iterations · ${ms.toFixed(0)} ms`;
    if (S.res.summary.quantum) st.textContent += ` · Schrödinger–Poisson ${S.res.summary.quantum.outer_iterations} steps`;
    S.alignM = null;                     // new result: let the depth plots find their margins afresh
    renderKpis(); renderQStates(); plotBands(); renderLayerTable();
  } catch (e) {
    st.className = "status err"; st.textContent = e.message;
    toast(e.message, true);
  }
}
/** Table of quantized states and of the lowest interband transition in each quantum well. */
/** Stable id of a quantum state across re-solves: its name, layer and how many same-named states come before it. */
function qKeys(states) {
  const seen = {};
  return states.map((t) => { const k = t.kind + "|" + t.name + "|" + t.layer; seen[k] = (seen[k] || 0) + 1; return k + "|" + seen[k]; });
}
function renderQStates() {
  const box = $("#qstates"), Q = S.res.bands.quantum;
  $("#card-q").classList.toggle("hidden", !Q);
  if (!Q) { box.innerHTML = ""; return; }
  const reg = Q.regions.map((r) => `${r[0].toFixed(1)}–${r[1].toFixed(1)} nm`).join(", ");
  let h = `<div class="qhead">Quantum regions: ${reg || "none"}. States bound in each well or channel (the lowest two per well and band), energies relative to E<sub>F</sub>.</div>`;
  if (Q.transitions.length) {
    h += `<table><thead><tr><th>Quantum well</th><th>Transition</th><th class="r">Energy (eV)</th><th class="r">Wavelength (nm)</th><th class="r" title="Electron-hole envelope overlap |⟨ψe|ψh⟩|², which sets the radiative rate">Overlap |⟨ψ<sub>e</sub>|ψ<sub>h</sub>⟩|²</th></tr></thead><tbody>`
      + Q.transitions.map((t) => `<tr><td>${esc(t.layer)}</td><td>${esc(t.electron)}–${esc(t.hole)}${t.quasi ? ' <span class="quasi" title="One of the two states is quasi-bound: it can tunnel out of the well through a thin barrier">(quasi-bound)</span>' : ""}</td><td class="r">${fmt(t.E, 4)}</td><td class="r">${t.wavelength ? t.wavelength.toFixed(1) : "–"}</td><td class="r">${fmt(t.overlap, 3)}</td></tr>`).join("")
      + `</tbody></table>`;
  }
  if (Q.states.length) {
    const keys = qKeys(Q.states);
    const kinds = new Set(Q.states.map((t) => t.kind));
    h += `<div class="qhead qwf">Plot wavefunctions: <button data-wf="all">All</button><button data-wf="none">None</button>`
      + (kinds.has("e") ? `<button data-wf="e">Electrons only</button>` : "") + (kinds.has("h") ? `<button data-wf="h">Holes only</button>` : "")
      + `<span class="hint">or tick states below</span></div>`;
    h += `<table><thead><tr><th title="Show this state's |ψ|² on the band diagram">Plot</th><th>State</th><th>Layer</th><th class="r">E − E<sub>F</sub> (eV)</th><th class="r">Sheet density (cm⁻²)</th><th class="r">Centroid (nm)</th></tr></thead><tbody>`
      + Q.states.map((t, i) => `<tr><td><input type="checkbox" class="wf-cb" data-k="${esc(keys[i])}"${S.wfHidden.has(keys[i]) ? "" : " checked"}></td><td>${esc(t.name)}${t.quasi ? ' <span class="quasi" title="Quasi-bound: the level lies above the far side of a thin barrier, so the carrier can tunnel out. Shown for the plot and the transition; its charge is in the subbands of the region">(quasi-bound)</span>' : ""}</td><td>${esc(t.layer)}</td><td class="r">${fmt(t.E, 4)}</td><td class="r">${t.quasi ? "–" : t.density > 1 ? sci(t.density) : "< 1"}</td><td class="r">${t.centroid.toFixed(1)}</td></tr>`).join("")
      + `</tbody></table>`;
  } else h += `<div class="qhead">No bound states in the quantum regions.</div>`;
  box.innerHTML = h;
  box.querySelectorAll(".wf-cb").forEach((cb) => cb.addEventListener("change", () => {
    if (cb.checked) S.wfHidden.delete(cb.dataset.k); else S.wfHidden.add(cb.dataset.k);
    if (cb.checked && !$("#o-wf").checked) { $("#o-wf").checked = true; plotBands(); } else applyWfVisibility();
  }));
  box.querySelectorAll("[data-wf]").forEach((bt) => bt.addEventListener("click", () => {
    const m = bt.dataset.wf, keys = qKeys(Q.states);
    Q.states.forEach((t, i) => { if (m === "all" || m === t.kind) S.wfHidden.delete(keys[i]); else S.wfHidden.add(keys[i]); });
    renderQStates();
    if (m !== "none" && !$("#o-wf").checked) { $("#o-wf").checked = true; plotBands(); } else applyWfVisibility();
  }));
}
/** The wavefunction legend sits under the band diagram: make the plot taller by its height so the diagram keeps its size. */
function fitWfLegend() {
  const el = $("#plot-bands"), lg = el.querySelector("g.legend2");
  const want = Math.round(470 + (lg ? lg.getBBox().height + 6 : 0));
  if (Math.abs(el.offsetHeight - want) > 3) { el.style.height = want + "px"; Plotly.Plots.resize(el); }
}
/** Clicks on a state in the wavefunction legend: update the hidden set ourselves, so the choice survives a re-solve. */
function bindWfLegend() {
  const el = $("#plot-bands");
  if (el._wfBound) return;
  el._wfBound = true;
  // Plotly's own double-click detection is lost when the legend is redrawn after the first click, so clicks are
  // timed here: a second click on the same state within 500 ms (the usual system double-click time) shows that state alone (or all again).
  let last = { k: null, t: 0 };
  el.on("plotly_legendclick", (ev) => {
    const t = ev.data[ev.curveNumber];
    if (!t || t.legend !== "legend2" || !t.meta) return true;
    const Q = S.res && S.res.bands.quantum;
    if (!Q) return true;
    const now = performance.now(), dbl = last.k === t.meta && now - last.t < 500;
    last = dbl ? { k: null, t: 0 } : { k: t.meta, t: now };
    const keys = qKeys(Q.states);
    if (dbl) {
      const before = new Set(S.wfHidden);
      before.has(t.meta) ? before.delete(t.meta) : before.add(t.meta);           // undo the first click's toggle
      const alone = keys.every((k) => (k === t.meta) !== before.has(k));        // already shown alone: show all again
      keys.forEach((k) => { if (alone || k === t.meta) S.wfHidden.delete(k); else S.wfHidden.add(k); });
    } else if (S.wfHidden.has(t.meta)) S.wfHidden.delete(t.meta); else S.wfHidden.add(t.meta);
    renderQStates(); applyWfVisibility();
    return false;
  });
  el.on("plotly_legenddoubleclick", () => false);
}
/** Show or hide the wavefunction traces in place (no full redraw, so the axes and margins stay put). */
function applyWfVisibility() {
  const el = $("#plot-bands");
  if (!el.data) return;
  const idx = [], vis = [];
  el.data.forEach((t, i) => { if (t.legend === "legend2" && t.meta) { idx.push(i); vis.push(S.wfHidden.has(t.meta) ? "legendonly" : true); } });
  if (idx.length) Plotly.restyle(el, { visible: vis }, idx);
}
function renderKpis() {
  const s = S.res.summary;
  const k = (lab, v, u = "") => `<div class="kpi"><div class="k">${lab}</div><div class="v">${v}<span class="u">${u}</span></div></div>`;
  const items = [
    k("Solver", s.converged ? "converged" : "NOT converged"),
    k("Electrons, total", fmt(s.ns_total), "cm⁻²"),
    k("Holes, total", fmt(s.ps_total), "cm⁻²"),
    k("Peak |field|", fmt(s.max_field / 1000, 3), "MV/cm"),
  ];
  if (s.gate) {
    items.push(k("Surface potential ψ<sub>s</sub>", fmt(s.surface_potential, 3), "V"));
    items.push(k("Semiconductor charge Q<sub>s</sub>", fmt(s.Q_semiconductor * 1e6, 3), "µC/cm²"));
    items.push(k("E<sub>c</sub> − E<sub>F</sub> at semiconductor surface", fmt(s.Ec_semiconductor_surface, 3), "eV"));
  } else {
    items.push(k("Potential drop, top → bottom", fmt(-s.potential_drop, 3), "V"));
    items.push(k("E<sub>c</sub> − E<sub>F</sub> at surface", fmt(s.Ec_surface, 3), "eV"));
  }
  if (s.surface_states_sigma !== undefined) {
    const fr = S.res.surface_sigma.states_ionized_fraction;
    items.push(k("Surface-state charge σ<sub>ss</sub>/q", fmt(s.surface_states_sigma), "cm⁻²" + (fr !== undefined ? ` (${(100 * fr).toFixed(fr < 0.01 || fr > 0.99 ? 2 : 1)} % ionized)` : "")));
    items.push(k("Net surface charge σ/q", fmt(s.surface_net_sigma), "cm⁻²"));
  }
  const q = s.quantum;
  if (q) {
    if (q.transition !== undefined)
      items.push(k("Lowest QW transition e1–h1", fmt(q.transition, 4), ` eV (${q.wavelength ? q.wavelength.toFixed(0) : "–"} nm), overlap ${fmt(q.overlap, 2)}`));
    if (q.E1 !== undefined) items.push(k("Lowest electron state E<sub>1</sub> − E<sub>F</sub>", fmt(q.E1, 4), "eV"));
    items.push(k("Electrons, classical model", fmt(q.ns_classical), "cm⁻²"));
  }
  $("#kpis").innerHTML = items.join("");
  renderWarnings();
}
/** One fixed-height line (click to expand) so the plots below don't move when a warning comes or goes. */
function renderWarnings() {
  const ws = S.res.warnings || [];
  const box = $("#warnings");
  box.classList.toggle("none", !ws.length);
  box.title = ws.length ? (box.classList.contains("open") ? "Click to collapse" : "Click to show " + (ws.length > 1 ? `all ${ws.length} warnings` : "the whole warning")) : "";
  if (!ws.length) box.classList.remove("open");
  const more = ws.length > 1 && !box.classList.contains("open") ? `<b>${ws.length} warnings</b> · ` : "";
  box.innerHTML = ws.length ? ws.map((w, i) => `<div>${i ? "" : more}${esc(w)}</div>`).join("") : "<div>No warnings</div>";
}

const AX = { zeroline: false, showline: true, mirror: true, linecolor: "#868e96", linewidth: 1, ticks: "outside", showgrid: true, gridcolor: "#f1f3f5", automargin: true, title: { standoff: 6 } };
function baseLayout(ytitle, um) {
  return {
    margin: { l: 74, r: 18, t: 12, b: 46 }, hovermode: "x unified", showlegend: true,
    legend: { orientation: "v", x: 1, xanchor: "right", y: 1, yanchor: "top", bgcolor: "rgba(255,255,255,0.85)", bordercolor: "#dee2e6", borderwidth: 1, font: { size: 11 } },
    font: { family: "Inter, sans-serif", size: 12 }, plot_bgcolor: "#fff", paper_bgcolor: "#fff",
    // automargin only sideways for y (and only downward for x): a tick label at the top edge must not push the plot
    // area down when the data range changes, or the plots jump when a setting is changed
    xaxis: { ...AX, automargin: "bottom", title: { text: um ? "Depth (µm)" : "Depth (nm)", standoff: 6 } }, yaxis: { ...AX, automargin: "left+right", title: { text: ytitle, standoff: 6 } },
    shapes: [], annotations: [],
  };
}
function viewRange(B, sc) {
  const v = S.design.view || {}, g = S.res.summary.gate;
  let lo = v.xmin ?? null, hi = v.xmax ?? null;
  const x0 = B.x[0], x1 = B.x[B.x.length - 1];
  if (g && (lo === null || lo <= 0)) {                 // room for the gate metal on the left
    const span = (hi ?? x1) - (lo ?? x0);
    lo = -0.1 * span;
  }
  if (lo === null && hi === null) return null;
  return [(lo ?? x0) * sc, (hi ?? x1) * sc];
}
function shadeShapes(lay, sc) {
  if (!$("#o-shade").checked) return;
  let prev = null;
  S.res.layers.forEach((L) => {
    lay.shapes.push({ type: "rect", xref: "x", yref: "paper", x0: L.start * sc, x1: L.end * sc, y0: 0, y1: 1, fillcolor: colorOf(L), opacity: 0.14, line: { width: 0 }, layer: "below" });
    const key = L.material + compText(L);
    if (key !== prev) lay.shapes.push({ type: "line", xref: "x", yref: "paper", x0: L.start * sc, x1: L.start * sc, y0: 0, y1: 1, line: { color: "#dee2e6", width: 1 }, layer: "below" });
    prev = key;
  });
}
const PCFG = { responsive: true, displaylogo: false, displayModeBar: false, doubleClick: false };
function react(id, traces, lay) {
  const el = document.getElementById(id);
  traces.forEach((t) => { if (!t.mode) t.mode = "lines"; });
  // redrawing a depth plot (an option toggled): start from the aligned margins, so the plot does not jump sideways
  if (SYNC_IDS.includes(id) && S.alignM && lay.margin) { lay.margin.l = S.alignM.L; lay.margin.r = S.alignM.R; }
  S.syncing = true;
  return Plotly.react(el, traces, lay, PCFG).then(() => {
    const L = el._fullLayout; el._home = {};
    for (const ax of Object.keys(L).filter((a) => /^[xy]axis\d*$/.test(a))) el._home[ax] = L[ax].range ? L[ax].range.slice() : null;
    S.syncing = false;
    bindSync(el);
    if (SYNC_IDS.includes(id)) { clearTimeout(S.alignT); S.alignT = setTimeout(() => { alignDepthPlots(); setTimeout(alignDepthPlots, 250); }, 120); }
  });
}
function plotBands() {
  if (!S.res) return;
  const B = S.res.bands, F = S.res.field, um = $("#o-units").value === "um", sc = um ? 1e-3 : 1;
  const xs = B.x.map((v) => v * sc), allV = $("#o-valleys").checked, g = S.res.summary.gate;
  syncZoom();
  const rng = viewRange(B, sc);
  // ---- bands
  const depOK = !!(B.depletion && B.depletion.kind);     // only pn junctions and doped Schottky contacts
  $("#o-dep-l").style.display = depOK ? "" : "none";
  const DEP = $("#o-dep").checked && depOK ? B.depletion : null;
  const DS = { dash: "dash", width: 1.6 };
  const dnote = $("#dep-note");
  if (DEP) {
    const D = DEP;
    let t;
    if (D.kind === "pn") t = `Depletion approximation (dashed): V<sub>bi</sub> = ${fmt(D.Vbi, 3)} V, x<sub>n</sub> = ${fmt(D.xn, 3)} nm, x<sub>p</sub> = ${fmt(D.xp, 3)} nm, W = ${fmt(D.W, 3)} nm, |E|<sub>max</sub> = ${fmt(D.Emax / 1000, 3)} MV/cm (N<sub>D</sub> = ${sci(D.Nd)}, N<sub>A</sub> = ${sci(D.Na)} cm⁻³).`;
    else t = `Depletion approximation (dashed): band bending V<sub>bi</sub> = ${fmt(D.Vbi, 3)} V, W = ${fmt(D.W, 3)} nm, |E|<sub>max</sub> = ${fmt(D.Emax / 1000, 3)} MV/cm (N = ${sci(D.N)} cm⁻³).`;
    if (D.warnings && D.warnings.length) t += " " + D.warnings.map(esc).join(" ");
    dnote.innerHTML = t; dnote.classList.remove("hidden");
  } else dnote.classList.add("hidden");
  const tr = [];
  tr.push({ x: xs, y: B.Ec, name: "E<sub>c</sub>", line: { color: "#1f5fae", width: 2.2 }, hovertemplate: "%{y:.3f} eV" });
  tr.push({ x: xs, y: B.Ev, name: "E<sub>v</sub>", line: { color: "#d9480f", width: 2.2 }, hovertemplate: "%{y:.3f} eV" });
  tr.push({ x: [xs[0], xs[xs.length - 1]], y: [0, 0], name: "E<sub>F</sub>", line: { color: "#495057", width: 1.3, dash: "dash" }, hoverinfo: "skip" });
  if (DEP) {
    tr.push({ x: xs, y: DEP.Ec, name: "E<sub>c</sub>, depletion approx.", line: { color: "#1f5fae", ...DS }, hovertemplate: "%{y:.3f} eV" });
    tr.push({ x: xs, y: DEP.Ev, name: "E<sub>v</sub>, depletion approx.", line: { color: "#d9480f", ...DS }, hovertemplate: "%{y:.3f} eV" });
  }
  const Qd = B.quantum;
  $("#o-wf-l").style.display = Qd ? "" : "none";
  if (Qd && $("#o-wf").checked && Qd.states.length) {
    // amplitude: 4.5 % of the energy range on the plot
    const fin = (a) => a.filter((v) => v !== null && isFinite(v));
    const lo = Math.min(...fin(B.Ev)), hi = Math.max(...fin(B.Ec)), A = 0.045 * Math.max(hi - lo, 0.5);
    const keys = qKeys(Qd.states), ext = [];
    const labs = Qd.states.map((st) => `${esc(st.name)} · ${esc(st.layer)}${st.quasi ? " (quasi-bound)" : ""}`);
    labs.forEach((l, i) => { if (labs.filter((m) => m === l).length > 1) labs[i] = l + ` (${Qd.states[i].centroid.toFixed(0)} nm)`; });
    Qd.states.forEach((st, si) => {
      const vis = S.wfHidden.has(keys[si]) ? "legendonly" : true;
      const up = st.kind === "e" ? 1 : -1;
      // trim the tails below 0.1 % of the peak
      let a = st.psi2.findIndex((v) => v > 1e-3), b = st.psi2.length - 1 - [...st.psi2].reverse().findIndex((v) => v > 1e-3);
      if (a < 0) { a = 0; b = st.psi2.length - 1; }
      const X = [], Y = [];
      for (let i = a; i <= b; i++) { X.push(st.x[i] * sc); Y.push(st.E + up * A * st.psi2[i]); }
      const col = st.kind === "e" ? (st.band === "lh" ? "#4dabf7" : "#1971c2") : (st.band === "lh" ? "#f59f00" : "#c92a2a");
      // each state is its own entry in a second legend under the plot: click hides or shows it, double-click shows it alone
      const grp = "wf:" + keys[si];
      tr.push({ x: [X[0], X[X.length - 1]], y: [st.E, st.E], mode: "lines", line: { color: col, width: 1, dash: "dot" }, showlegend: false, legendgroup: grp, legend: "legend2", visible: vis, hoverinfo: "skip", meta: keys[si] });
      tr.push({ x: X, y: Y, mode: "lines", line: { color: col, width: 1.4 }, legendgroup: grp, legend: "legend2", visible: vis, meta: keys[si],
        name: labs[si],
        hovertemplate: `${esc(st.name)} in ${esc(st.layer)}: E − E<sub>F</sub> = ${fmt(st.E, 4)} eV<extra></extra>` });
      ext.push(...Y);
    });
    // hiding states must not change the y autorange (that would shift the axes): an invisible span over all of them
    tr.push({ x: [xs[0], xs[0]], y: [Math.min(...ext), Math.max(...ext)], mode: "markers", marker: { opacity: 0 }, showlegend: false, hoverinfo: "skip" });
  }
  if ($("#o-vac").checked) tr.push({ x: xs, y: B.vacuum, name: "E<sub>vac</sub>", line: { color: "#868e96", width: 1.4, dash: "dashdot" }, hovertemplate: "%{y:.3f} eV" });
  if (allV) {
    const vc = ["#1f5fae", "#4dabf7", "#15aabf", "#7048e8"], hc = ["#d9480f", "#f59f00"];
    B.valleys.forEach((v, i) => tr.push({ x: xs, y: v.E, name: v.name + " valley", line: { color: vc[i % 4], width: 1.2, dash: "dot" }, hovertemplate: "%{y:.3f} eV" }));
    B.holes.forEach((v, i) => tr.push({ x: xs, y: v.E, name: v.name, line: { color: hc[i % 2], width: 1.2, dash: "dot" }, hovertemplate: "%{y:.3f} eV" }));
  }
  const lay = baseLayout("Energy (eV)", um);
  if (rng) lay.xaxis.range = rng;
  if (tr.some((t) => t.legend === "legend2"))
    lay.legend2 = { orientation: "h", x: 0, xanchor: "left", y: -0.16, yanchor: "top", font: { size: 11 }, itemclick: "toggle", itemdoubleclick: "toggleothers",
      title: { text: "Wavefunctions |ψ|² (click to hide/show, double-click to show one):", side: "top", font: { size: 11, color: "#495057" } } };
  shadeShapes(lay, sc);
  if (g) {
    const left = rng ? rng[0] : -0.1 * xs[xs.length - 1];
    lay.shapes.push({ type: "rect", xref: "x", yref: "paper", x0: left, x1: 0, y0: 0, y1: 1, fillcolor: "#adb5bd", opacity: 0.45, line: { width: 0 }, layer: "below" });
    tr.push({ x: [left, 0], y: [g.EF_metal, g.EF_metal], name: "E<sub>F,metal</sub>", line: { color: "#212529", width: 2.4 }, hovertemplate: "%{y:.3f} eV" });
    lay.annotations.push({ x: left / 2, y: 1, xref: "x", yref: "paper", yanchor: "top", showarrow: false, text: esc(g.metal || "metal"), font: { size: 11, color: "#343a40" } });
    if (!rng) lay.xaxis.range = [left, xs[xs.length - 1]];
  }
  $("#wf-tools").classList.toggle("hidden", !lay.legend2);
  react("plot-bands", tr, lay).then(() => { bindWfLegend(); fitWfLegend(); });
  // ---- carriers
  const showC = $("#o-carriers").checked, showF = $("#o-field").checked;
  $("#card-carriers").classList.toggle("hidden", !showC);
  $("#card-field").classList.toggle("hidden", !showF);
  if (showC) {
    // Lower y limit: two decades below the n = p crossover (the smallest max(n, p) in the semiconductor), at most 1e10
    let cross = Infinity;
    const ins = S.res.layers.filter((L) => L.crystal === "amorph").map((L) => [L.start, L.end]);
    for (let i = 0; i < B.n.length; i++) {
      if (ins.some(([a, b]) => B.x[i] >= a && B.x[i] <= b)) continue;   // skip oxides
      const m = Math.max(B.n[i], B.p[i]); if (m > 0 && m < cross) cross = m;
    }
    const ylo = Math.max(-25, Math.min(10, isFinite(cross) ? Math.floor(Math.log10(cross)) - 2 : 10));
    const pos = (a) => a.map((v) => (v > Math.pow(10, ylo - 1) ? v : null));
    const ct = [
      { x: xs, y: pos(B.n), name: "n", line: { color: "#1f5fae", width: 1.8 }, hovertemplate: "%{y:.3e} cm⁻³" },
      { x: xs, y: pos(B.p), name: "p", line: { color: "#d9480f", width: 1.8 }, hovertemplate: "%{y:.3e} cm⁻³" },
      { x: xs, y: pos(B.Ndp), name: "N<sub>D</sub><sup>+</sup>", line: { color: "#74c0fc", width: 1.2, dash: "dot" }, hovertemplate: "%{y:.3e} cm⁻³" },
      { x: xs, y: pos(B.Nam), name: "N<sub>A</sub><sup>−</sup>", line: { color: "#ffa8a8", width: 1.2, dash: "dot" }, hovertemplate: "%{y:.3e} cm⁻³" },
    ];
    if (DEP) {
      // abrupt depletion edges: drop to the bottom of the axis next to each nonzero value
      const step = (a) => a.map((v, i) => (v > 0 ? v : (a[i - 1] > 0 || a[i + 1] > 0) ? Math.pow(10, ylo) : null));
      ct.push({ x: xs, y: step(DEP.n), name: "n, depletion approx.", line: { color: "#1f5fae", ...DS }, hovertemplate: "%{y:.3e} cm⁻³" });
      ct.push({ x: xs, y: step(DEP.p), name: "p, depletion approx.", line: { color: "#d9480f", ...DS }, hovertemplate: "%{y:.3e} cm⁻³" });
    }
    const cl = baseLayout("Density (cm⁻³)", um);
    let mx = 1; [B.n, B.p, B.Nd, B.Na].forEach((a) => a.forEach((v) => { if (v > mx) mx = v; }));
    cl.yaxis = { ...cl.yaxis, type: "log", exponentformat: "power", range: [ylo, Math.max(20, Math.ceil(Math.log10(mx)) + 0.3)] };
    if (lay.xaxis.range) cl.xaxis.range = lay.xaxis.range;
    shadeShapes(cl, sc);
    react("plot-carriers", ct, cl);
  }
  if (showF) {
    const ft = [{ x: F.x.map((v) => v * sc), y: F.E.map((v) => v / 1000), name: "Field", line: { color: "#2b8a3e", width: 1.8 }, hovertemplate: "%{y:.3f} MV/cm" }];
    if (DEP) ft.push({ x: DEP.x.map((v) => v * sc), y: DEP.E.map((v) => v / 1000), name: "depletion approx.", line: { color: "#2b8a3e", ...DS }, hovertemplate: "%{y:.3f} MV/cm" });
    const fl = baseLayout("Field (MV/cm)", um);
    fl.yaxis.zeroline = true; fl.yaxis.zerolinecolor = "#ced4da";
    fl.showlegend = !!DEP;
    if (lay.xaxis.range) fl.xaxis.range = lay.xaxis.range;
    shadeShapes(fl, sc);
    react("plot-field", ft, fl);
  }
  const showP = $("#o-pot").checked, showR = $("#o-rho").checked;
  $("#card-pot").classList.toggle("hidden", !showP);
  $("#card-rho").classList.toggle("hidden", !showR);
  if (showP) {
    const pt = [{ x: xs, y: B.phi, name: "φ", line: { color: "#6741d9", width: 1.8 }, hovertemplate: "%{y:.3f} V" }];
    if (DEP) pt.push({ x: DEP.x.map((v) => v * sc), y: DEP.phi, name: "depletion approx.", line: { color: "#6741d9", ...DS }, hovertemplate: "%{y:.3f} V" });
    const pl = baseLayout("Potential φ (V)", um);
    pl.showlegend = !!DEP;
    if (lay.xaxis.range) pl.xaxis.range = lay.xaxis.range;
    shadeShapes(pl, sc);
    react("plot-pot", pt, pl);
  }
  if (showR) {
    const rho = B.x.map((_, i) => (B.p[i] || 0) - (B.n[i] || 0) + (B.Ndp[i] || 0) - (B.Nam[i] || 0));
    const rt = [{ x: xs, y: rho, name: "free + dopants", line: { color: "#0b7285", width: 1.8 }, hovertemplate: "%{y:.3e} q/cm³" }];
    if (B.Nd.some((v) => v > 0)) rt.push({ x: xs, y: B.Nd, name: "N<sub>D</sub> (dopant profile)", line: { color: "#4dabf7", width: 1.3, dash: "dot" }, hovertemplate: "%{y:.3e} cm⁻³" });
    if (B.Na.some((v) => v > 0)) rt.push({ x: xs, y: B.Na.map((v) => -v), name: "−N<sub>A</sub> (dopant profile)", line: { color: "#ff8787", width: 1.3, dash: "dot" }, hovertemplate: "%{y:.3e} cm⁻³" });
    if (DEP) rt.push({ x: DEP.x.map((v) => v * sc), y: DEP.rho, name: "depletion approx.", line: { color: "#0b7285", ...DS }, hovertemplate: "%{y:.3e} q/cm³" });
    if (B.rho_pol && B.rho_pol.some((v) => v)) rt.push({ x: xs, y: B.rho_pol, name: "polarization (graded)", line: { color: "#e8590c", width: 1.4, dash: "dot" }, hovertemplate: "%{y:.3e} q/cm³" });
    const sx = [], sy = [], st = [];
    S.res.interfaces.forEach((f) => { if (Math.abs(f.sigma_cm2) > 1e9) { sx.push(f.x * sc, f.x * sc, null); sy.push(0, f.sigma_cm2, null); st.push("", `${f.above} / ${f.below}: ${f.sigma_cm2.toExponential(2)} q/cm²`, ""); } });
    const ss = S.res.surface_sigma || {};
    if (Math.abs(ss.top || 0) > 1e9) { sx.push(0, 0, null); sy.push(0, ss.top, null); st.push("", `surface: ${ss.top.toExponential(2)} q/cm²`, ""); }
    if (sx.length) rt.push({ x: sx, y: sy, yaxis: "y2", name: "polarization sheets, σ/q (cm⁻², right)", mode: "lines+markers", text: st, hovertemplate: "%{text}<extra></extra>",
      line: { color: "#c92a2a", width: 2.5 }, marker: { size: 7, symbol: "diamond", color: "#c92a2a" } });
    const rl = baseLayout("ρ/q (cm⁻³)", um);
    rl.yaxis.zeroline = true; rl.yaxis.zerolinecolor = "#ced4da"; rl.yaxis.exponentformat = "power";
    // symmetric ranges so that zero lines up on both axes
    let rmax = 0; rt.forEach((t) => { if (t.yaxis !== "y2") t.y.forEach((v) => { if (v !== null && Math.abs(v) > rmax) rmax = Math.abs(v); }); });
    rmax = rmax * 1.1 || 1;
    rl.yaxis.range = [-rmax, rmax];
    if (sx.length) rl.yaxis2 = { overlaying: "y", side: "right", automargin: true, ticks: "outside", tickfont: { size: 10, color: "#c92a2a" }, zeroline: false, showgrid: false, exponentformat: "power",
      range: (() => { const m = 1.1 * Math.max(...sy.filter((v) => v !== null).map(Math.abs)); return [-m, m]; })() };
    { const fb = document.getElementById("plot-bands")._fullLayout; rl.xaxis.range = lay.xaxis.range ? lay.xaxis.range.slice() : (fb ? fb.xaxis.range.slice() : [xs[0], xs[xs.length - 1]]); }   // markers on y2 would otherwise pad the autorange
    rl.xaxis.ticklabeloverflow = "allow";
    rl.legend = { ...(rl.legend || {}), orientation: "h", x: 0, xanchor: "left", y: 1.02, yanchor: "bottom", bgcolor: "rgba(255,255,255,0)", borderwidth: 0 };
    shadeShapes(rl, sc);
    react("plot-rho", rt, rl);
  }
}
/* zoom or pan on one depth plot moves the others with it */
/** Stacked depth plots: give them all the widest left margin so their x axes line up (automargin may widen one). */
function alignDepthPlots() {
  const els = SYNC_IDS.map((id) => document.getElementById(id)).filter((e) => e && e.data && e.offsetParent && e._fullLayout);
  const sz = (e, k, d) => (e._fullLayout._size ? e._fullLayout._size[k] : d);
  // rounded up to 16 px steps, so a tick label a few pixels wider or narrower after a re-solve doesn't nudge the plots
  const up = (v) => Math.ceil(v / 16) * 16;
  const L = up(Math.max(74, ...els.map((e) => sz(e, "l", 74))));
  const R = Math.max(18, up(Math.max(...els.map((e) => sz(e, "r", 18)))));
  S.alignM = { L, R };
  els.forEach((e) => {
    if (Math.abs(sz(e, "l", 0) - L) > 1 || Math.abs(sz(e, "r", 0) - R) > 1) Plotly.relayout(e, { "margin.l": L, "margin.r": R });
  });
}
const SYNC_IDS = ["plot-bands", "plot-carriers", "plot-field", "plot-pot", "plot-rho"];
function bindSync(el) {
  if (el._syncBound || !SYNC_IDS.includes(el.id)) return;
  el._syncBound = true;
  el.on("plotly_relayout", (ev) => {
    if (S.syncing) return;
    let r = null;
    if (ev["xaxis.range[0]"] !== undefined) r = [ev["xaxis.range[0]"], ev["xaxis.range[1]"]];
    else if (ev["xaxis.range"]) r = ev["xaxis.range"];
    else if (ev["xaxis.autorange"]) r = el._fullLayout.xaxis.range;
    if (!r) return;
    S.syncing = true;
    Promise.all(SYNC_IDS.filter((o) => o !== el.id).map((o) => { const e = document.getElementById(o); return e.data && e.offsetParent ? Plotly.relayout(e, { "xaxis.range": r.slice() }) : null; }))
      .finally(() => { S.syncing = false; });
  });
}
/* ------------------------------------------------------------------ layer table */
function renderLayerTable() {
  const R = S.res; if (!R) return;
  const pct = (v) => (v === null || v === undefined ? "–" : (100 * v).toFixed(3));
  const anyWz = R.layers.some((L) => L.crystal === "wz");
  let h = `<h4 class="tt">Layers (strained band edges, absolute energy scale)</h4><table class="t"><thead><tr><th>#</th><th>Layer</th><th>Material</th><th>Composition</th><th class="r">d (nm)</th><th>Doping (cm⁻³)</th>
    <th class="r">E<sub>g</sub> (eV)</th><th class="r">E<sub>c</sub> (eV)</th><th class="r">E<sub>v</sub> (eV)</th><th class="r">ε<sub>∥</sub> (%)</th><th class="r">ε<sub>⊥</sub> (%)</th>`;
  if (anyWz) h += `<th class="r">P<sub>sp</sub> (C/m²)</th><th class="r">P<sub>pz</sub> (C/m²)</th><th class="r">P total (C/m²)</th>`;
  h += `<th class="r">n sheet (cm⁻²)</th><th class="r">p sheet (cm⁻²)</th></tr></thead><tbody>`;
  R.layers.forEach((L, i) => {
    const s = L.strain || {};
    h += `<tr><td>${i + 1}</td><td>${esc(L.label)}</td><td>${esc(S.mat[L.material]?.label || L.material)}</td><td>${esc(compText(L))}</td><td class="n">${fmt(L.thickness, 2)}</td>
      <td>${L.doping_type === "none" || !L.doping ? "–" : L.doping_type + " " + sci(L.doping)}</td>
      <td class="n">${fmt(L.Eg, 4)}</td><td class="n">${fmt(L.Ec, 4)}</td><td class="n">${fmt(L.Ev, 4)}</td>
      <td class="n">${pct(s.exx)}</td><td class="n">${pct(s.ezz)}</td>`;
    if (anyWz) h += L.crystal === "wz" ? `<td class="n">${fmt(L.Psp, 4)}</td><td class="n">${fmt(L.Ppz, 4)}</td><td class="n">${fmt(L.Pn, 4)}</td>` : `<td></td><td></td><td></td>`;
    h += `<td class="n">${fmt(L.ns)}</td><td class="n">${fmt(L.ps)}</td></tr>`;
  });
  h += `</tbody></table>
    <p class="note" style="padding:6px 0">ε<sub>∥</sub>, ε<sub>⊥</sub>: in-plane and growth-direction strain (for semipolar wurtzite, the crystal-frame ε<sub>xx</sub> and ε<sub>zz</sub>). Polarization is the component along the growth direction, including the global scale factor for the total.</p>
    <h4 class="tt" style="margin-left:0">Interfaces</h4><table class="t"><thead><tr><th>Depth (nm)</th><th>Above</th><th>Below</th><th class="r">ΔE<sub>c</sub> (eV)</th><th class="r">ΔE<sub>v</sub> (eV)</th><th class="r">Polarization charge σ/q (cm⁻²)</th></tr></thead><tbody>`;
  R.interfaces.forEach((I) => {
    h += `<tr><td class="n">${fmt(I.x, 2)}</td><td>${esc(I.above)}</td><td>${esc(I.below)}</td><td class="n">${fmt(I.dEc, 4)}</td><td class="n">${fmt(I.dEv, 4)}</td><td class="n">${Math.abs(I.sigma_cm2) < 1e6 ? "0" : fmt(I.sigma_cm2)}</td></tr>`;
  });
  h += `</tbody></table><p class="note" style="padding:6px 0">ΔE = (layer below) − (layer above). Positive σ is a positive bound sheet charge. Inside a graded layer the polarization charge is spread through the layer and is not listed here.</p>`;
  $("#layer-table").innerHTML = h;
}

/* ------------------------------------------------------------------ materials tab */
function initMaterialsTab() {
  matOptions($("#m-mat")); $("#m-mat").value = "AlGaAs";
  ["#m-mat", "#m-x", "#m-y", "#m-show"].forEach((id) => $(id).addEventListener("change", plotMaterial));
}
function plotMaterial() {
  const key = $("#m-mat").value, m = S.mat[key], T = +(S.design?.temperature || 300);
  $("#m-x-l").style.display = m.ncomp >= 1 ? "" : "none";
  $("#m-y-l").style.display = m.ncomp >= 2 ? "" : "none";
  $("#m-show-l").style.display = m.ncomp >= 1 ? "" : "none";
  $("#m-plot-card").style.display = m.ncomp >= 1 ? "" : "none";
  if (m.ncomp >= 1) {
    let rows;
    try { rows = call("material_curve", key, T, +$("#m-y").value || 0, 101).rows; } catch (e) { toast(e.message, true); return; }
    const x = rows.map((r) => r.x), show = $("#m-show").value, tr = [];
    if (show === "edges") {
      const names = Object.keys(rows[0].valleys), col = ["#1f5fae", "#4dabf7", "#15aabf"];
      names.forEach((n, i) => tr.push({ x, y: rows.map((r) => r.valleys[n]), name: n + " valley", line: { color: col[i % 3], width: i ? 1.4 : 2.2, dash: i ? "dot" : "solid" } }));
      tr.push({ x, y: rows.map((r) => r.Ev), name: "E<sub>v</sub>", line: { color: "#d9480f", width: 2.2 } });
    } else if (show === "Eg") tr.push({ x, y: rows.map((r) => r.Eg), name: "E<sub>g</sub>", line: { color: "#1f5fae", width: 2.2 } });
    else tr.push({ x, y: rows.map((r) => r.a), name: "a", line: { color: "#2b8a3e", width: 2.2 } });
    const lay = baseLayout(show === "a" ? "a (Å)" : "Energy (eV, absolute scale)", false);
    lay.xaxis.title = { text: m.comp || "x", standoff: 6 };
    lay.legend = { ...lay.legend, orientation: "h", x: 0, xanchor: "left", y: 1.02, yanchor: "bottom", bgcolor: "rgba(255,255,255,0)", borderwidth: 0 };
    react("plot-mat", tr, lay);
  }
  let p;
  const pol = (S.design && S.design.polarization) || {};
  const th = (S.design && S.design.orientation && +S.design.orientation.theta) || 0;
  try { p = call("material_info", key, +$("#m-x").value || 0, +$("#m-y").value || 0, T, pol.set || "romanov", pol.offsets || "70:30", th).material; } catch (e) { toast(e.message, true); return; }
  const row = (k, v, u = "") => `<tr><td>${k}</td><td class="n">${v}</td><td>${u}</td></tr>`;
  let h = `<h4 class="tt" style="margin-left:0">${esc(m.label)}${m.ncomp ? ` at x = ${fmt(+$("#m-x").value || 0)}${m.ncomp > 1 ? `, y = ${fmt(+$("#m-y").value || 0)}` : ""}` : ""}, unstrained, ${fmt(T, 0)} K</h4>
    <table class="t" style="width:auto"><tbody>`;
  h += row("Band gap E<sub>g</sub>", fmt(p.Eg, 4), "eV");
  p.valleys.forEach((v) => (h += row(`${v.name} valley: E − E<sub>v</sub>, DOS mass`, `${fmt(v.E - p.Ev, 4)}, ${fmt(v.m, 3)}`, "eV, m₀")));
  p.holes.forEach((v) => (h += row(`${v.name} band DOS mass`, fmt(v.m, 3), "m₀")));
  h += row("Electron affinity χ", fmt(p.chi, 3), "eV");
  h += row("E<sub>c</sub>, E<sub>v</sub> (absolute scale)", `${fmt(p.Ec, 4)}, ${fmt(p.Ev, 4)}`, "eV");
  if (p.a) h += row("Lattice constant a" + (p.c ? ", c" : ""), fmt(p.a, 5) + (p.c ? ", " + fmt(p.c, 5) : ""), "Å");
  h += row("Static dielectric constant ε<sub>r</sub>", fmt(p.eps, 3));
  if (p.crystal === "wz") {
    const setName = { romanov: "Romanov 2006", prodhomme2013: "Prodhomme 2013", ambacher2021: "Ambacher 2021", ambacher2002: "Ambacher 2002", karpov2007: "Karpov 2007", dreyer2016: "Dreyer 2016" }[p.pol_set] || p.pol_set;
    h += row("Polarization set (from the design)", setName);
    h += row("P<sub>sp</sub>" + (p.pol_set === "dreyer2016" ? " (hexagonal reference, shifted so GaN = −0.035; only differences matter)" : ""), fmt(p.Psp, 4), "C/m²");
    h += row("e<sub>31</sub>" + (p.pol_set === "dreyer2016" ? " (improper)" : "") + ", e<sub>33</sub>, e<sub>15</sub>", `${fmt(p.e31, 3)}, ${fmt(p.e33, 3)}, ${fmt(p.e15, 3)}`, "C/m²");
    h += row("C<sub>11</sub>, C<sub>12</sub>, C<sub>13</sub>, C<sub>33</sub>, C<sub>44</sub>", [p.C11, p.C12, p.C13, p.C33, p.C44].map((v) => fmt(v, 1)).join(", "), "GPa");
  } else if (p.crystal === "zb") {
    h += row("C<sub>11</sub>, C<sub>12</sub>", `${fmt(p.C11, 1)}, ${fmt(p.C12, 1)}`, "GPa");
    h += row("a<sub>c</sub>, a<sub>v</sub>, b (deformation potentials)", `${fmt(p.ac, 3)}, ${fmt(p.av, 3)}, ${fmt(p.b, 3)}`, "eV");
  }
  if (p.crystal !== "amorph") h += row("Default donor / acceptor ionization energy", `${fmt(p.Ed, 1)} / ${fmt(p.Ea, 1)}`, "meV");
  h += `</tbody></table><p class="note" style="padding:6px 0">Sources are listed under Help &amp; Theory.</p>`;
  $("#mat-info").innerHTML = h;
}

/* ------------------------------------------------------------------ CSV */
function resizePlots() { ["plot-bands", "plot-carriers", "plot-field", "plot-pot", "plot-rho", "plot-mat"].forEach((id) => { const e = document.getElementById(id); if (e && e.data && e.offsetParent) Plotly.Plots.resize(e); });  clearTimeout(S.alignT); S.alignT = setTimeout(() => { alignDepthPlots(); setTimeout(alignDepthPlots, 250); }, 120); }
function csvMat() {
  const el = $("#plot-mat"); if (!el.data) return;
  const lines = [csvRow(["x", ...el.data.map((t) => t.name.replace(/<[^>]+>/g, ""))])];
  el.data[0].x.forEach((x, i) => lines.push(csvRow([x, ...el.data.map((t) => t.y[i])])));
  download(lines.join("\n"), $("#m-mat").value + "_vs_x.csv");
}
function csvRow(a) { return a.map((v) => (v === null || v === undefined ? "" : typeof v === "string" ? `"${v.replace(/"/g, '""')}"` : v)).join(","); }
function csvBands() {
  if (!S.res) return toast("Solve first.", true);
  const B = S.res.bands;
  const head = ["x_nm", "Ec_eV", "Ev_eV", "EF_eV", "Evac_eV", ...B.valleys.map((v) => "Ec_" + v.name + "_eV"), ...B.holes.map((h) => "Ev_" + h.name + "_eV"), "n_cm-3", "p_cm-3", "Nd+_cm-3", "Na-_cm-3", "potential_V"];
  const lines = [csvRow(head)];
  B.x.forEach((x, i) => lines.push(csvRow([x, B.Ec[i], B.Ev[i], 0, B.vacuum[i], ...B.valleys.map((v) => v.E[i]), ...B.holes.map((h) => h.E[i]), B.n[i], B.p[i], B.Ndp[i], B.Nam[i], B.phi[i]])));
  if (B.quantum && B.quantum.states.length) {
    lines.push("", csvRow(["state", "layer", "E_minus_EF_eV", "sheet_density_cm-2", "centroid_nm"]));
    B.quantum.states.forEach((t) => lines.push(csvRow([t.name, t.layer, t.E, t.density, t.centroid])));
    lines.push("", csvRow(["state", "x_nm", "psi2_normalized_to_peak"]));
    B.quantum.states.forEach((t) => t.x.forEach((x, i) => lines.push(csvRow([t.name + " @ " + t.layer, x, t.psi2[i]]))));
  }
  download(lines.join("\n"), slug() + "_bands.csv");
}
function csvField() {
  if (!S.res) return toast("Solve first.", true);
  const F = S.res.field; const lines = [csvRow(["x_nm", "field_kV_per_cm"])];
  F.x.forEach((x, i) => lines.push(csvRow([x, F.E[i]])));
  const B = S.res.bands;
  lines.push("", csvRow(["x_nm", "potential_V", "rho_over_q_cm-3", "rho_pol_graded_over_q_cm-3"]));
  B.x.forEach((x, i) => lines.push(csvRow([x, B.phi[i], (B.p[i] || 0) - (B.n[i] || 0) + (B.Ndp[i] || 0) - (B.Nam[i] || 0), B.rho_pol ? B.rho_pol[i] : 0])));
  lines.push("", csvRow(["interface_x_nm", "above", "below", "sigma_q_per_cm2"]));
  S.res.interfaces.forEach((f) => lines.push(csvRow([f.x, f.above, f.below, f.sigma_cm2])));
  download(lines.join("\n"), slug() + "_field_potential_charge.csv");
}
function csvLayers() {
  if (!S.res) return toast("Solve first.", true);
  const lines = [csvRow(["layer", "material", "x", "y", "x_end", "y_end", "start_nm", "end_nm", "doping_type", "doping_cm-3", "Eg_eV", "Ec_eV", "Ev_eV", "strain_par", "strain_perp", "Psp_C_m2", "Ppz_C_m2", "Ptotal_C_m2", "n_sheet_cm-2", "p_sheet_cm-2"])];
  S.res.layers.forEach((L) => lines.push(csvRow([L.label, L.material, L.x, L.y, L.x_end, L.y_end, L.start, L.end, L.doping_type, L.doping, L.Eg, L.Ec, L.Ev, L.strain?.exx, L.strain?.ezz, L.Psp, L.Ppz, L.Pn, L.ns, L.ps])));
  download(lines.join("\n"), slug() + "_layers.csv");
}

boot();

// Keep a conventional "p-Si" / "n+ GaN" style name in step with the doping type.
function retypeName(name, from, to) {
  const m = /^([np])(\+*|⁺*)([-‑ ])/.exec(name || "");
  if (!m || m[1] !== from) return name;
  if (to === "n" || to === "p") return to + m[2] + m[3] + name.slice(m[0].length);
  return name.slice(m[0].length);  // undoped: drop the prefix
}
