/* GAMMA-Band: browser front end. The physics runs in Python (band_sim/) inside Pyodide. */
"use strict";

const VERSION = "0.1.0";
const PY_FILES = ["__init__.py", "constants.py", "fermi.py", "materials.py", "strain.py", "structure.py", "poisson.py", "api.py"];
const EXAMPLES = [
  { sec: "Teaching basics", file: "si_pn_junction.band.json", label: "Si pn junction (1e17 / 1e17)" },
  { sec: "Teaching basics", file: "gaas_pn_junction.band.json", label: "GaAs pn junction, asymmetric doping" },
  { sec: "Teaching basics", file: "gaas_algaas_heterojunction.band.json", label: "n-AlGaAs / GaAs heterojunction (modulation doping)" },
  { sec: "Teaching basics", file: "gaas_schottky.band.json", label: "Schottky barrier on n-GaAs" },
  { sec: "GaAs and InP", file: "gaas_ingaas_qw.band.json", label: "InGaAs/GaAs quantum wells in a pin diode (compressive strain)" },
  { sec: "GaAs and InP", file: "inp_ingaasp_mqw.band.json", label: "InGaAsP/InP MQW pin (1.55 µm style)" },
  { sec: "GaAs and InP", file: "inp_ingaas_inalas_hemt.band.json", label: "InAlAs/InGaAs/InP HEMT" },
  { sec: "III-nitrides", file: "algan_gan_hemt.band.json", label: "AlGaN/GaN HEMT (Ga-polar)" },
  { sec: "III-nitrides", file: "nplar_gan_algan_hemt.band.json", label: "N-polar GaN/AlGaN HEMT" },
  { sec: "III-nitrides", file: "ingan_mqw_led_cplane.band.json", label: "InGaN/GaN MQW LED, c-plane" },
  { sec: "III-nitrides", file: "ingan_mqw_led_semipolar.band.json", label: "InGaN/GaN MQW LED, semipolar (20-21)" },
  { sec: "III-nitrides", file: "ingan_mqw_led_nonpolar.band.json", label: "InGaN/GaN MQW LED, nonpolar m-plane" },
  { sec: "III-nitrides", file: "graded_algan_pol_doping.band.json", label: "Graded AlGaN: polarization doping" },
  { sec: "III-nitrides", file: "gan_tunnel_junction.band.json", label: "GaN/InGaN tunnel junction (p++/n++)" },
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

const S = { py: null, api: null, cat: [], mat: {}, design: null, sel: null, hist: [], fut: [], res: null, lastPush: 0, timer: null, collapsed: new Set() };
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
    initToolbar(); initMaterialsTab();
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
  return Object.assign({ kind: "layer", name: "Layer", material: "GaN", x: 0, y: 0, x_end: null, y_end: null, thickness: 10, doping_type: "none", doping: 0, Ea: null, relaxed: false }, o);
}
function newGroup(o = {}) {
  return Object.assign({ kind: "group", name: "Wells", repeats: 3, children: [newLayer({ name: "Barrier", thickness: 10 }), newLayer({ name: "Well", material: "InGaN", x: 0.15, thickness: 3 })] }, o);
}
function getAt(path) { let items = S.design.stack, it = null; for (const i of path) { it = items[i]; if (!it) return null; items = it.children || []; } return it; }
function listOf(path) { let items = S.design.stack; for (let k = 0; k < path.length - 1; k++) items = items[path[k]].children; return items; }

function pushHistory(force = false) {
  const now = Date.now();
  if (!force && now - S.lastPush < 700) return;
  S.lastPush = now;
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
  afterLoad();
}
function afterLoad() {
  updUndo(); syncToolbar(); renderStack(); renderProps(); changed(false);
}
function changed(hist = true) {
  if (hist) pushHistory();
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
  matOptions($("#g-sub"));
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
  g("#g-top", (el) => (S.design.top_contact.type = el.value));
  g("#g-barrier", (el) => (S.design.top_contact.barrier = +el.value || 0));
  g("#g-bot", (el) => (S.design.bottom_contact.type = el.value));
  $("#design-name").addEventListener("blur", () => { const n = $("#design-name").textContent.trim() || "Untitled"; if (n !== S.design.name) { pushHistory(true); S.design.name = n; changed(false); } });
  $("#design-name").addEventListener("keydown", (e) => { if (e.key === "Enter") { e.preventDefault(); e.target.blur(); } });
  $$("#tabs button").forEach((b) => b.addEventListener("click", () => {
    $$("#tabs button").forEach((x) => x.classList.toggle("active", x === b));
    $$(".tab").forEach((t) => t.classList.toggle("active", t.id === "tab-" + b.dataset.tab));
    if (b.dataset.tab === "bands") Plotly.Plots.resize("plot-bands");
    if (b.dataset.tab === "materials") plotMaterial();
  }));
  ["#o-carriers", "#o-field", "#o-valleys", "#o-shade", "#o-units"].forEach((id) => $(id).addEventListener("change", plotBands));
  ["#o-xmin", "#o-xmax"].forEach((id) => $(id).addEventListener("change", () => {
    const sc = $("#o-units").value === "um" ? 1000 : 1, a = $("#o-xmin").value, b = $("#o-xmax").value;
    S.design.view = { xmin: a === "" ? null : +a * sc, xmax: b === "" ? null : +b * sc };
    try { localStorage.setItem("band-design", JSON.stringify(S.design)); } catch (e) { /* ignore */ }
    plotBands();
  }));
  window.addEventListener("resize", () => { Plotly.Plots.resize("plot-bands"); });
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
  $("#g-top").value = d.top_contact.type;
  $("#g-barrier").value = d.top_contact.barrier ?? 1.0;
  $("#g-barrier-w").style.display = d.top_contact.type === "schottky" ? "" : "none";
  $("#g-bot").value = d.bottom_contact.type || "ohmic";
  syncZoom(); syncWz();
}
function syncWz() {
  const wz = S.mat[S.design.substrate.material]?.crystal === "wz" || flatLayers().some((l) => S.mat[l.material]?.crystal === "wz");
  $$(".wz-only").forEach((e) => (e.style.display = wz ? "" : "none"));
}
function syncZoom() {
  const v = S.design.view || {}, sc = $("#o-units").value === "um" ? 1e-3 : 1;
  $("#o-xmin").value = v.xmin === null || v.xmin === undefined ? "" : +(v.xmin * sc).toPrecision(6);
  $("#o-xmax").value = v.xmax === null || v.xmax === undefined ? "" : +(v.xmax * sc).toPrecision(6);
}

/* ------------------------------------------------------------------ stack list */
const MAT_COLORS = { GaAs: "#5c7cfa", AlAs: "#91a7ff", AlGaAs: "#74c0fc", InGaAs: "#f783ac", InAs: "#e64980", InP: "#38d9a9", InAlAs: "#63e6be",
  InGaP: "#a9e34b", AlInP: "#c0eb75", GaAsP: "#ffd43b", InAsP: "#20c997", GaP: "#fcc419", AlP: "#ffe066", InGaAsP: "#da77f2", AlGaInAs: "#b197fc",
  GaN: "#4dabf7", AlN: "#ced4da", InN: "#f06595", AlGaN: "#a5d8ff", InGaN: "#ff8787", AlInN: "#d0bfff", AlInGaN: "#e599f7", Si: "#868e96" };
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
  rows.push(`<div class="row boundary"><span class="nm">Top surface: ${tc.type === "schottky" ? "Schottky / pinned, Φ<sub>B</sub> = " + fmt(tc.barrier) + " eV" : tc.type === "free" ? "free surface" : "ohmic contact"}</span></div>`);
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
      rows.push(`<div class="row${sel}" data-path="${key}" ${pad}><span class="nm"><span class="sw" style="background:${colorOf(it)}"></span><span class="t">${esc(it.name)}</span>${graded ? '<span class="badge grade">graded</span>' : ""}${it.relaxed ? '<span class="badge">relaxed</span>' : ""}</span>
        <span class="mat" title="${esc(S.mat[it.material]?.label || it.material)} ${esc(compText(it))}">${esc(S.mat[it.material]?.label || it.material)} <small>${esc(compText(it))}</small></span>
        <span class="num">${fmt(+it.thickness, 2)}</span><span class="num">${dopText(it)}</span></div>`);
    }
  });
  walk(S.design.stack, [], 0);
  const sub = S.design.substrate, sm = S.mat[sub.material];
  rows.push(`<div class="row boundary"><span class="nm">Substrate (strain reference): ${esc(sm?.label || sub.material)}${sm && sm.ncomp ? " x=" + fmt(sub.x) : ""} · bottom ${S.design.bottom_contact.type === "free" ? "free" : "ohmic"}</span></div>`);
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
    h += `<label>Thickness</label><div class="pair"><input type="number" data-f="thickness" min="0.01" step="0.5" value="${it.thickness}"> nm</div>
      <div class="sec-h">Doping</div>
      <label>Type</label><select data-f="doping_type"><option value="none">Undoped</option><option value="n">n-type (donors)</option><option value="p">p-type (acceptors)</option></select>`;
    if (it.doping_type === "n" || it.doping_type === "p") {
      const dflt = def ? (it.doping_type === "n" ? def.Ed : def.Ea) : null;
      h += `<label>Concentration</label><div class="pair"><input type="text" data-f="doping" value="${sci(it.doping)}" style="width:110px"> cm⁻³</div>
        <label>Ionization energy</label><div class="pair"><input type="number" data-f="Ea" step="1" min="0" value="${it.Ea ?? ""}" placeholder="${dflt !== null ? fmt(dflt, 1) : ""}" style="width:96px"> meV <span class="hint">blank = default ${dflt !== null ? fmt(dflt, 1) + " meV" : ""}</span></div>`;
    }
    h += `<div class="sec-h">Strain</div><label></label><label title="Unchecked: coherently strained to the substrate's in-plane lattice"><input type="checkbox" data-f="relaxed" ${it.relaxed ? "checked" : ""}> Fully relaxed (no strain, no piezoelectric charge)</label>`;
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
  else if (f === "doping_type") { it.doping_type = el.value; if (el.value !== "none" && !it.doping) it.doping = 1e18; rerender = true; }
  else if (f === "doping") { const v = Number(String(el.value).replace(/\s/g, "")); if (isFinite(v) && v >= 0) it.doping = v; else { toast("Doping must be a number such as 1e18", true); el.value = sci(it.doping); return; } }
  else if (f === "Ea") it.Ea = el.value === "" ? null : Math.max(0, +el.value);
  else if (f === "relaxed") it.relaxed = el.checked;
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
    renderKpis(); plotBands(); renderLayerTable();
  } catch (e) {
    st.className = "status err"; st.textContent = e.message;
    toast(e.message, true);
  }
}
function renderKpis() {
  const s = S.res.summary;
  const k = (lab, v, u = "") => `<div class="kpi"><div class="k">${lab}</div><div class="v">${v}<span class="u">${u}</span></div></div>`;
  $("#kpis").innerHTML = [
    k("Solver", s.converged ? "converged" : "NOT converged"),
    k("Electrons, total", fmt(s.ns_total), "cm⁻²"),
    k("Holes, total", fmt(s.ps_total), "cm⁻²"),
    k("Peak |field|", fmt(s.max_field / 1000, 3), "MV/cm"),
    k("Potential drop, top → bottom", fmt(-s.potential_drop, 3), "V"),
    k("E<sub>c</sub> − E<sub>F</sub> at surface", fmt(s.Ec_surface, 3), "eV"),
  ].join("");
  $("#warnings").innerHTML = (S.res.warnings || []).map((w) => `<div>${esc(w)}</div>`).join("");
}
function plotBands() {
  if (!S.res) return;
  const B = S.res.bands, F = S.res.field, um = $("#o-units").value === "um", sc = um ? 1e-3 : 1;
  const xs = B.x.map((v) => v * sc);
  const showC = $("#o-carriers").checked, showF = $("#o-field").checked, allV = $("#o-valleys").checked;
  const rows = 1 + (showC ? 1 : 0) + (showF ? 1 : 0);
  const gap = 0.04, mainH = rows === 1 ? 1 : rows === 2 ? 0.62 : 0.5, restH = rows === 1 ? 0 : (1 - mainH - gap * (rows - 1)) / (rows - 1);
  const dom = []; let top = 1; dom.push([1 - mainH, 1]); top = 1 - mainH - gap;
  for (let i = 1; i < rows; i++) { dom.push([top - restH, top]); top = top - restH - gap; }
  const traces = [];
  traces.push({ x: xs, y: B.Ec, name: "E<sub>c</sub>", line: { color: "#1f5fae", width: 2.2 }, hovertemplate: "E<sub>c</sub> %{y:.3f} eV<extra></extra>" });
  traces.push({ x: xs, y: B.Ev, name: "E<sub>v</sub>", line: { color: "#d9480f", width: 2.2 }, hovertemplate: "E<sub>v</sub> %{y:.3f} eV<extra></extra>" });
  traces.push({ x: [xs[0], xs[xs.length - 1]], y: [0, 0], name: "E<sub>F</sub>", mode: "lines", line: { color: "#495057", width: 1.3, dash: "dash" }, hoverinfo: "skip" });
  if (allV) {
    const vc = ["#1f5fae", "#4dabf7", "#15aabf"], hc = ["#d9480f", "#f59f00"];
    B.valleys.forEach((v, i) => traces.push({ x: xs, y: v.E, name: v.name + " valley", line: { color: vc[i % 3], width: 1.2, dash: "dot" }, hovertemplate: v.name + " %{y:.3f} eV<extra></extra>" }));
    B.holes.forEach((v, i) => traces.push({ x: xs, y: v.E, name: v.name, line: { color: hc[i % 2], width: 1.2, dash: "dot" }, hovertemplate: v.name + " %{y:.3f} eV<extra></extra>" }));
  }
  const lay = {
    margin: { l: 70, r: 20, t: 30, b: 48 }, hovermode: "x unified", showlegend: true,
    legend: { orientation: "h", y: 1.06, x: 0, font: { size: 11 } },
    font: { family: "Inter, sans-serif", size: 12 }, plot_bgcolor: "#fff",
    xaxis: { title: um ? "Depth (µm)" : "Depth (nm)", anchor: rows === 1 ? "y" : "y" + rows, zeroline: false, showline: true, mirror: true, linecolor: "#ced4da", ticks: "outside" },
    yaxis: { title: "Energy (eV)", domain: dom[0], zeroline: false, showline: true, mirror: true, linecolor: "#ced4da", ticks: "outside" },
    shapes: [], annotations: [],
  };
  syncZoom();
  const v = S.design.view || {};
  if ((v.xmin ?? null) !== null || (v.xmax ?? null) !== null) lay.xaxis.range = [(v.xmin ?? B.x[0]) * sc, (v.xmax ?? B.x[B.x.length - 1]) * sc];
  let r = 1;
  if (showC) {
    r++;
    const ya = "y" + r, pos = (a) => a.map((v) => (v > 1 ? v : null));
    traces.push({ x: xs, y: pos(B.n), name: "n", yaxis: ya, line: { color: "#1f5fae", width: 1.6 }, hovertemplate: "n %{y:.3e} cm⁻³<extra></extra>" });
    traces.push({ x: xs, y: pos(B.p), name: "p", yaxis: ya, line: { color: "#d9480f", width: 1.6 }, hovertemplate: "p %{y:.3e} cm⁻³<extra></extra>" });
    traces.push({ x: xs, y: pos(B.Ndp), name: "N<sub>D</sub><sup>+</sup>", yaxis: ya, line: { color: "#74c0fc", width: 1, dash: "dot" }, hovertemplate: "N<sub>D</sub><sup>+</sup> %{y:.3e}<extra></extra>" });
    traces.push({ x: xs, y: pos(B.Nam), name: "N<sub>A</sub><sup>−</sup>", yaxis: ya, line: { color: "#ffa8a8", width: 1, dash: "dot" }, hovertemplate: "N<sub>A</sub><sup>−</sup> %{y:.3e}<extra></extra>" });
    lay["yaxis" + r] = { title: "Density (cm⁻³)", type: "log", domain: dom[r - 1], exponentformat: "power", showline: true, mirror: true, linecolor: "#ced4da", ticks: "outside", range: [10, Math.max(20, Math.ceil(Math.log10([B.n, B.p, B.Nd, B.Na].reduce((m, a) => a.reduce((q, v) => (v > q ? v : q), m), 1))) + 0.3)] };
  }
  if (showF) {
    r++;
    const ya = "y" + r;
    traces.push({ x: F.x.map((v) => v * sc), y: F.E.map((v) => v / 1000), name: "Field", yaxis: ya, line: { color: "#2b8a3e", width: 1.6, shape: "hv" }, hovertemplate: "F %{y:.3f} MV/cm<extra></extra>" });
    lay["yaxis" + r] = { title: "Field (MV/cm)", domain: dom[r - 1], zeroline: true, zerolinecolor: "#dee2e6", showline: true, mirror: true, linecolor: "#ced4da", ticks: "outside" };
  }
  traces.forEach((t) => { if (!t.mode) t.mode = "lines"; t.xaxis = "x"; });
  if ($("#o-shade").checked) {
    let prev = null;
    S.res.layers.forEach((L) => {
      const col = MAT_COLORS[L.material] || "#adb5bd";
      lay.shapes.push({ type: "rect", xref: "x", yref: "paper", x0: L.start * sc, x1: L.end * sc, y0: 0, y1: 1, fillcolor: col, opacity: 0.13, line: { width: 0 }, layer: "below" });
      const key = L.material + compText(L);
      if (key !== prev) lay.shapes.push({ type: "line", xref: "x", yref: "paper", x0: L.start * sc, x1: L.start * sc, y0: 0, y1: 1, line: { color: "#dee2e6", width: 1 }, layer: "below" });
      prev = key;
    });
  }
  Plotly.react("plot-bands", traces, lay, { responsive: true, displaylogo: false, toImageButtonOptions: { filename: slug() + "_bands", scale: 3 } });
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
  matOptions($("#m-mat"), (m) => m.ncomp >= 1); $("#m-mat").value = "AlGaAs";
  ["#m-mat", "#m-y", "#m-show"].forEach((id) => $(id).addEventListener("change", plotMaterial));
}
function plotMaterial() {
  const key = $("#m-mat").value, m = S.mat[key];
  $("#m-y-l").style.display = m.ncomp >= 2 ? "" : "none";
  let rows;
  try { rows = call("material_curve", key, +(S.design?.temperature || 300), +$("#m-y").value || 0, 101).rows; } catch (e) { toast(e.message, true); return; }
  const x = rows.map((r) => r.x), show = $("#m-show").value, tr = [];
  if (show === "edges") {
    const names = Object.keys(rows[0].valleys), col = ["#1f5fae", "#4dabf7", "#15aabf"];
    names.forEach((n, i) => tr.push({ x, y: rows.map((r) => r.valleys[n]), name: n + " valley", line: { color: col[i % 3], width: i ? 1.4 : 2.2, dash: i ? "dot" : "solid" } }));
    tr.push({ x, y: rows.map((r) => r.Ev), name: "E<sub>v</sub>", line: { color: "#d9480f", width: 2.2 } });
  } else if (show === "Eg") tr.push({ x, y: rows.map((r) => r.Eg), name: "E<sub>g</sub>", line: { color: "#1f5fae", width: 2.2 } });
  else tr.push({ x, y: rows.map((r) => r.a), name: "a", line: { color: "#2b8a3e", width: 2.2 } });
  Plotly.react("plot-mat", tr, {
    margin: { l: 70, r: 20, t: 20, b: 48 }, font: { family: "Inter, sans-serif", size: 12 }, hovermode: "x unified",
    xaxis: { title: m.comp || "x", showline: true, mirror: true, linecolor: "#ced4da", ticks: "outside" },
    yaxis: { title: show === "a" ? "a (Å)" : "Energy (eV, absolute scale)", showline: true, mirror: true, linecolor: "#ced4da", ticks: "outside" },
  }, { responsive: true, displaylogo: false });
  $("#mat-info").innerHTML = `<p class="note" style="padding:0">Unstrained values at ${fmt(+(S.design?.temperature || 300), 0)} K. Sources are listed under Help &amp; Theory.</p>`;
}

/* ------------------------------------------------------------------ CSV */
function csvRow(a) { return a.map((v) => (v === null || v === undefined ? "" : typeof v === "string" ? `"${v.replace(/"/g, '""')}"` : v)).join(","); }
function csvBands() {
  if (!S.res) return toast("Solve first.", true);
  const B = S.res.bands;
  const head = ["x_nm", "Ec_eV", "Ev_eV", "EF_eV", ...B.valleys.map((v) => "Ec_" + v.name + "_eV"), ...B.holes.map((h) => "Ev_" + h.name + "_eV"), "n_cm-3", "p_cm-3", "Nd+_cm-3", "Na-_cm-3", "potential_V"];
  const lines = [csvRow(head)];
  B.x.forEach((x, i) => lines.push(csvRow([x, B.Ec[i], B.Ev[i], 0, ...B.valleys.map((v) => v.E[i]), ...B.holes.map((h) => h.E[i]), B.n[i], B.p[i], B.Ndp[i], B.Nam[i], B.phi[i]])));
  download(lines.join("\n"), slug() + "_bands.csv");
}
function csvField() {
  if (!S.res) return toast("Solve first.", true);
  const F = S.res.field; const lines = [csvRow(["x_nm", "field_kV_per_cm"])];
  F.x.forEach((x, i) => lines.push(csvRow([x, F.E[i]])));
  download(lines.join("\n"), slug() + "_field.csv");
}
function csvLayers() {
  if (!S.res) return toast("Solve first.", true);
  const lines = [csvRow(["layer", "material", "x", "y", "x_end", "y_end", "start_nm", "end_nm", "doping_type", "doping_cm-3", "Eg_eV", "Ec_eV", "Ev_eV", "strain_par", "strain_perp", "Psp_C_m2", "Ppz_C_m2", "Ptotal_C_m2", "n_sheet_cm-2", "p_sheet_cm-2"])];
  S.res.layers.forEach((L) => lines.push(csvRow([L.label, L.material, L.x, L.y, L.x_end, L.y_end, L.start, L.end, L.doping_type, L.doping, L.Eg, L.Ec, L.Ev, L.strain?.exx, L.strain?.ezz, L.Psp, L.Ppz, L.Pn, L.ns, L.ps])));
  download(lines.join("\n"), slug() + "_layers.csv");
}

boot();
