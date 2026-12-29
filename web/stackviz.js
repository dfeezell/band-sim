/* Layer-stack diagram view (blocks, drag and drop, to-scale strip, PNG/SVG export) and the plot toolbars.
 * Loaded before app.js; uses its globals (S, $, $$, esc, fmt, getAt, listOf, newLayer, newGroup, ...) at call time. */
"use strict";

/* ------------------------------------------------------------------ palette of building blocks */
function paletteItems() {
  const nitride = S.mat[S.design?.substrate?.material]?.crystal === "wz";
  const inp = S.design?.substrate?.material === "InP";
  return {
    layer: { label: "Layer", hint: "a single layer like the one selected", make: () => { const c = S.sel && getAt(S.sel); return newLayer(c && c.kind === "layer" ? clone(c) : {}); } },
    qw: { label: "QWs", hint: nitride ? "GaN barrier + In0.15GaN well × 3" : inp ? "InGaAsP barrier + InGaAs well × 3" : "GaAs barrier + In0.2GaAs well × 3",
      make: () => nitride ? newGroup() : inp
        ? newGroup({ children: [newLayer({ name: "Q1.2 barrier", material: "InGaAsP", x: 0.28, y: 0.6, thickness: 10 }), newLayer({ name: "InGaAs well", material: "InGaAs", x: 0.53, thickness: 6 })] })
        : newGroup({ children: [newLayer({ name: "GaAs barrier", material: "GaAs", thickness: 10 }), newLayer({ name: "InGaAs well", material: "InGaAs", x: 0.2, thickness: 7 })] }) },
    group: { label: "Group", hint: "empty repeated block to drop layers into", make: () => newGroup({ name: "Group", repeats: 2, children: [] }) },
    oxide: { label: "Oxide", hint: "SiO₂ gate oxide, 5 nm", make: () => newLayer({ name: "SiO₂", material: "SiO2", thickness: 5 }) },
    hk: { label: "High-k", hint: "HfO₂, 4 nm", make: () => newLayer({ name: "HfO₂", material: "HfO2", thickness: 4 }) },
  };
}

const DG = { drag: null, scale: "fit" };
try { DG.scale = localStorage.getItem("band-dg-scale") || "fit"; } catch (_) { /* */ }
const VIEW = { mode: "diagram", lastSize: "", scrollToSel: false };
try { VIEW.mode = localStorage.getItem("band-stack-view") || "diagram"; } catch (_) { /* */ }

function dgHeight(d) {
  if (!(d > 0)) return 18;
  if (DG.scale === "equal") return 26;
  return Math.max(18, Math.min(80, 12 + 26 * Math.log10(1 + d / 4)));
}
function textOn(bg) {
  const c = document.createElement("canvas").getContext("2d"); c.fillStyle = bg; const h = c.fillStyle;
  if (!/^#/.test(h)) return "#111";
  const r = parseInt(h.slice(1, 3), 16), g = parseInt(h.slice(3, 5), 16), b = parseInt(h.slice(5, 7), 16);
  return 0.299 * r + 0.587 * g + 0.114 * b > 150 ? "#111" : "#fff";
}
function isGraded(L) { return (L.x_end !== null && L.x_end !== undefined && L.x_end !== "") || (L.y_end !== null && L.y_end !== undefined && L.y_end !== ""); }
function matLabel(L) { const m = S.mat[L.material]; return (m ? m.label : L.material) + (compText(L) ? " " + compText(L) : ""); }
function dopShort(L) { return L.doping_type === "n" && L.doping > 0 ? "n " + sci(L.doping) : L.doping_type === "p" && L.doping > 0 ? "p " + sci(L.doping) : ""; }
function depthOf(items, d = 0) { return items.reduce((m, it) => Math.max(m, it.kind === "group" ? depthOf(it.children, d + 1) : d), d); }
const DG_LABEL_W = 84;

function topText() {
  const t = S.design.top_contact;
  if (t.type === "gate") return `Gate: ${esc(t.metal || "metal")}, Φ<sub>m</sub> = ${fmt(t.workfunction)} eV, V<sub>G</sub> = ${fmt(t.voltage)} V`;
  if (t.type === "schottky") return `Top: Schottky / pinned, Φ<sub>B</sub> = ${fmt(t.barrier)} eV`;
  if (t.type === "free") {
    const ss = t.surface_states;
    if (!ss || !ss.enabled) return "Top: free surface";
    if (ss.model === "dit") return `Top: free surface, D<sub>it</sub> = ${sci(ss.dit ?? 1e13)} cm⁻²eV⁻¹, E<sub>CNL</sub> = E<sub>c</sub> − ${fmt(ss.cnl ?? 1)} eV`;
    return `Top: free surface, ${ss.model === "acceptor" ? "acceptor" : "donor"} states ${sci(ss.density ?? 2e13)} cm⁻² at E<sub>c</sub> − ${fmt(ss.level ?? 1.65)} eV`;
  }
  return "Top: ohmic contact";
}
function subText() {
  const s = S.design.substrate, m = S.mat[s.material];
  return `Substrate (strain reference): ${esc(m?.label || s.material)}${m && m.ncomp ? " x=" + fmt(s.x) : ""} · bottom ${S.design.bottom_contact.type === "free" ? "free" : "ohmic"}`;
}

function diagramHTML(opts = {}) {
  const ed = !!opts.editable, selKey = S.sel ? S.sel.join(".") : "";
  const maxD = depthOf(S.design.stack), LW = DG_LABEL_W;
  const walk = (items, path, depth) => items.map((it, i) => {
    const p = path.concat(i), key = p.join(".");
    if (it.kind === "group") {
      const body = it.children.length ? walk(it.children, p, depth + 1) : `<div class="dg-empty" data-path="${key}" data-drop="into">${ed ? "drop layers here" : "empty"}</div>`;
      const rep = ed ? `<span class="rep">×<input type="number" min="1" max="500" step="1" value="${it.repeats}" data-rep="${key}" title="Repeats"></span>` : `<span class="rep">×${it.repeats}</span>`;
      return `<div class="dg-group ${selKey === key ? "sel" : ""}" data-path="${key}" ${ed ? 'draggable="true"' : ""}>
        <div class="dg-glab" data-path="${key}" data-drop="head" style="left:${-(maxD - depth) * LW}px;width:${LW}px" title="${esc(it.name)}: repeated ${it.repeats}×">
          <div class="dg-gtxt"><span class="dg-name">${esc(it.name)}</span>${rep}</div></div>${body}</div>`;
    }
    const col = colorOf(it), h = dgHeight(+it.thickness);
    const bg = isGraded(it) ? `linear-gradient(${col}, ${shade(col, -0.25)})` : col;
    const dop = it.doping_type === "n" && +it.doping > 0 ? '<span class="badge dop-n" title="n-type (donors)">n</span>' : it.doping_type === "p" && +it.doping > 0 ? '<span class="badge dop-p" title="p-type (acceptors)">p</span>' : "";
    const tags = `${dop}${isGraded(it) ? '<span class="badge grade">graded</span>' : ""}${it.relaxed ? '<span class="badge">relaxed</span>' : +it.relaxation ? `<span class="badge">${+it.relaxation}% relaxed</span>` : ""}${+it.sheet_charge ? '<span class="badge">σ</span>' : ""}`;
    return `<div class="dg-layer ${selKey === key ? "sel" : ""}" data-path="${key}" data-drop="layer" ${ed ? 'draggable="true"' : ""}
        style="height:${h.toFixed(1)}px;background:${bg};color:${textOn(col)}" title="${esc(it.name)}: ${esc(matLabel(it))}, ${fmt(+it.thickness, 4)} nm${dopShort(it) ? ", " + dopShort(it) + " cm⁻³" : ""}">
      <span class="dg-name">${esc(it.name)}</span>${tags}<span class="dg-meta">${esc(matLabel(it))} · ${fmt(+it.thickness, 4)} nm${dopShort(it) ? " · " + dopShort(it) : ""}</span></div>`;
  }).join("");
  return `<div class="dg-wrap" style="padding-left:${maxD * LW}px">
    <div class="dg-bnd" data-drop="after" data-path="top">${topText()}</div>
    <div class="dg-stack" data-path="stack">${walk(S.design.stack, [], 0)}</div>
    <div class="dg-bnd" data-drop="before" data-path="sub">${subText()}</div></div>`;
}
function shade(hex, f) {
  const c = document.createElement("canvas").getContext("2d"); c.fillStyle = hex; const h = c.fillStyle;
  if (!/^#/.test(h)) return hex;
  const v = [1, 3, 5].map((i) => parseInt(h.slice(i, i + 2), 16)).map((x) => Math.round(f < 0 ? x * (1 + f) : x + (255 - x) * f));
  return "#" + v.map((x) => x.toString(16).padStart(2, "0")).join("");
}

function stripSVG(heightPx) {
  const segs = [];
  const walk = (items, path) => items.forEach((it, i) => {
    const p = path.concat(i);
    if (it.kind === "group") { for (let r = 0; r < Math.max(1, it.repeats); r++) walk(it.children, p); }
    else segs.push({ d: +it.thickness || 0, c: colorOf(it), key: p.join(".") });
  });
  walk(S.design.stack, []);
  const tot = segs.reduce((a, s) => a + s.d, 0) || 1, H = Math.max(heightPx, 100);
  const selKey = S.sel ? S.sel.join(".") : null;
  let y = 0, y0 = null, y1 = null;
  const rects = segs.map((s) => {
    const h = (s.d / tot) * H;
    const r = `<rect x="0" y="${y.toFixed(3)}" width="24" height="${Math.max(h, 0.15).toFixed(3)}" fill="${s.c}" data-path="${s.key}"/>`;
    if (selKey && (s.key === selKey || s.key.startsWith(selKey + "."))) { y0 = y0 ?? y; y1 = y + h; }
    y += h; return r;
  }).join("");
  const mark = y0 === null ? "" : `<rect x="26" y="${y0.toFixed(2)}" width="6" height="${Math.max(y1 - y0, 3).toFixed(2)}" fill="#1f5fae" rx="1"/>`;
  return `<svg class="dg-strip-svg" width="34" height="${H}" viewBox="0 0 34 ${H}" preserveAspectRatio="none"><title>Whole stack to scale (${fmt(tot, 4)} nm), every repeat drawn; the blue bar marks the selection</title>${rects}${mark}</svg>`;
}

/* ------------------------------------------------------------------ drag and drop */
const parsePath = (key) => key.split(".").map(Number);
function findPath(obj, items = S.design.stack, path = []) {
  for (let i = 0; i < items.length; i++) {
    if (items[i] === obj) return path.concat(i);
    if (items[i].kind === "group") { const r = findPath(obj, items[i].children, path.concat(i)); if (r) return r; }
  }
  return null;
}
function dgDrop(src, targetKey, where) {
  pushHistory(true);
  let obj, srcList = null, srcIdx = -1;
  if (src.kind === "move") {
    if (targetKey === src.key || targetKey.startsWith(src.key + ".")) return;
    const sp = parsePath(src.key); obj = getAt(sp); srcList = listOf(sp); srcIdx = sp[sp.length - 1];
  } else obj = paletteItems()[src.tpl].make();
  let tlist, tobj = null, atStart = false;
  if (targetKey === "top") { tlist = S.design.stack; atStart = true; }
  else if (targetKey === "sub" || targetKey === "stack") tlist = S.design.stack;
  else {
    const tp = parsePath(targetKey), t = getAt(tp);
    if (where === "into" && t.kind === "group") { tlist = t.children; atStart = true; S.collapsed.delete(targetKey); }
    else { tlist = listOf(tp); tobj = t; }
  }
  if (srcList) srcList.splice(srcIdx, 1);
  const idx = atStart ? 0 : tobj ? tlist.indexOf(tobj) + (where === "after" ? 1 : 0) : tlist.length;
  tlist.splice(idx, 0, obj);
  S.sel = findPath(obj);
  renderStack(); renderProps(); changed(false);
  if (window.edOpen) setTimeout(() => edOpen($("#stack-diagram .sel")), 0);
}
function dropWhere(el, ev) {
  const kind = el.dataset.drop, r = el.getBoundingClientRect(), f = (ev.clientY - r.top) / r.height;
  if (kind === "after" || kind === "before" || kind === "into") return kind;
  if (kind === "head") return f < 0.12 ? "before" : f > 0.88 ? "after" : "into";
  return f < 0.5 ? "before" : "after";
}
function clearDropMarks(root) { $$(".drop-before,.drop-after,.drop-into", root).forEach((e) => e.classList.remove("drop-before", "drop-after", "drop-into")); }

function bindDiagram(root) {
  root.addEventListener("click", (e) => {
    if (e.target.matches("input")) return;
    const strip = e.target.closest(".dg-strip rect[data-path]");
    const el = strip || e.target.closest("[data-path]");
    if (!el) return;
    const key = el.dataset.path;
    if (key === "stack" || key === "top" || key === "sub") return;
    S.sel = parsePath(key); VIEW.scrollToSel = !!strip; renderStack(); renderProps();
  });
  root.addEventListener("change", (e) => {
    if (!e.target.dataset.rep) return;
    const g = getAt(parsePath(e.target.dataset.rep)); pushHistory(true);
    g.repeats = Math.max(1, Math.min(500, Math.round(+e.target.value || 1))); renderStack(); renderProps(); changed(false);
  });
  root.addEventListener("dragstart", (e) => {
    const chip = e.target.closest(".chip[data-tpl]");
    if (chip) { DG.drag = { kind: "tpl", tpl: chip.dataset.tpl }; e.dataTransfer.effectAllowed = "copy"; e.dataTransfer.setData("text/plain", chip.dataset.tpl); return; }
    const el = e.target.closest("[draggable][data-path]"); if (!el) return;
    DG.drag = { kind: "move", key: el.dataset.path }; e.dataTransfer.effectAllowed = "move";
    e.dataTransfer.setData("text/plain", el.dataset.path); el.classList.add("dragging");
  });
  root.addEventListener("dragend", () => { $$(".dragging", root).forEach((x) => x.classList.remove("dragging")); clearDropMarks(root); DG.drag = null; });
  root.addEventListener("dragover", (e) => {
    if (!DG.drag) return;
    const el = e.target.closest("[data-drop]"); if (!el) return;
    e.preventDefault(); e.dataTransfer.dropEffect = DG.drag.kind === "move" ? "move" : "copy";
    clearDropMarks(root); el.classList.add("drop-" + dropWhere(el, e));
  });
  root.addEventListener("dragleave", (e) => { if (!root.contains(e.relatedTarget)) clearDropMarks(root); });
  root.addEventListener("drop", (e) => {
    if (!DG.drag) return;
    const el = e.target.closest("[data-drop]"); if (!el) return;
    e.preventDefault(); const where = dropWhere(el, e); clearDropMarks(root);
    const src = DG.drag; DG.drag = null; dgDrop(src, el.dataset.path, where);
  });
}

function renderDiagramView() {
  const host = $("#stack-diagram"); if (!host || !S.design || VIEW.mode !== "diagram") return;
  const keep = $(".dg-blocks", host)?.scrollTop || 0;
  const pal = Object.entries(paletteItems()).map(([k, p]) => `<span class="chip" draggable="true" data-tpl="${k}" title="Drag into the stack: ${esc(p.hint)}">${esc(p.label)}</span>`).join("");
  host.innerHTML = `<div class="dg-palette"><span class="dg-hint">Drag in:</span>${pal}</div>
    <div class="dg-body"><div class="dg-blocks">${diagramHTML({ editable: true })}</div><div class="dg-strip" title="Whole stack to scale; click a layer to select it"></div></div>`;
  const blocks = $(".dg-blocks", host);
  if (DG.scale === "fit") fitBlocks(blocks);
  blocks.scrollTop = keep;
  $(".dg-strip", host).innerHTML = stripSVG(Math.max(blocks.clientHeight - 4, 120));
  VIEW.lastSize = `${host.clientWidth}x${host.clientHeight}`;
  const sel = $(".dg-blocks .sel", host);
  if (sel && VIEW.scrollToSel) { sel.scrollIntoView({ block: "center" }); VIEW.scrollToSel = false; }
}
const DG_MIN_ROW = 15;
function fitBlocks(blocks) {
  blocks.classList.remove("fitted");
  const avail = blocks.clientHeight;
  const layers = $$(".dg-layer", blocks);
  if (!layers.length) return;
  if (blocks.scrollHeight <= avail + 1) {           // spare room: stretch (at most 2.5x)
    const extra = avail - (blocks.firstElementChild?.getBoundingClientRect().height || avail) - 4;
    if (extra < 8) return;
    const h0 = layers.map((l) => l.getBoundingClientRect().height), sum0 = h0.reduce((a, b) => a + b, 0);
    const k = Math.min(1 + extra / sum0, 2.5);
    layers.forEach((l, i) => { l.style.height = (h0[i] * k).toFixed(2) + "px"; });
    return;
  }
  blocks.classList.add("fitted");
  const h0 = layers.map((l) => l.getBoundingClientRect().height), sum0 = h0.reduce((a, b) => a + b, 0);
  let tgt = avail - (blocks.scrollHeight - sum0) - 2;
  const N = layers.length;
  for (let pass = 0; pass < 8; pass++) {
    const m = Math.min(DG_MIN_ROW + 4, Math.max(DG_MIN_ROW, tgt / N));
    const total = (f) => h0.reduce((a, h) => a + Math.max(m, f * h), 0);
    let lo = 0, hi = 1;
    for (let i = 0; i < 40; i++) { const mid = (lo + hi) / 2; if (total(mid) > tgt) hi = mid; else lo = mid; }
    layers.forEach((l, i) => { const h = Math.max(m, lo * h0[i]); l.style.height = h.toFixed(2) + "px"; l.classList.toggle("tiny", h < 18); });
    const over = blocks.scrollHeight - blocks.clientHeight;
    if (over <= 0) break;
    tgt -= over + 2;
  }
}
function initStackViews() {
  const host = $("#stack-diagram");
  $("#dg-ctrls").innerHTML = `<select id="dg-scale" title="Block heights in the diagram"><option value="fit">Fit panel</option><option value="log">By thickness</option><option value="equal">Equal heights</option></select>
    <button class="pb" data-fig="png" title="Download a labeled drawing of the stack as PNG">PNG</button><button class="pb" data-fig="svg" title="Download a labeled drawing of the stack as SVG">SVG</button>`;
  $("#dg-scale").value = DG.scale;
  $("#dg-ctrls").addEventListener("click", (e) => { const b = e.target.closest("[data-fig]"); if (b) exportStackFigure(b.dataset.fig); });
  $("#dg-scale").addEventListener("change", (e) => { DG.scale = e.target.value; try { localStorage.setItem("band-dg-scale", DG.scale); } catch (_) { /* */ } renderDiagramView(); });
  if (window.ResizeObserver) new ResizeObserver(() => {
    if (VIEW.mode !== "diagram" || !S.design) return;
    const sz = `${host.clientWidth}x${host.clientHeight}`; if (sz === VIEW.lastSize) return;
    clearTimeout(VIEW.rt); VIEW.rt = setTimeout(renderDiagramView, 120);
  }).observe(host);
  bindDiagram(host);
  $$("#view-seg button").forEach((b) => b.addEventListener("click", () => setStackView(b.dataset.view)));
  setStackView(VIEW.mode, false);
}
function setStackView(mode, render = true) {
  VIEW.mode = mode === "list" ? "list" : "diagram";
  try { localStorage.setItem("band-stack-view", VIEW.mode); } catch (_) { /* */ }
  $$("#view-seg button").forEach((b) => b.classList.toggle("on", b.dataset.view === VIEW.mode));
  document.body.classList.toggle("view-diagram", VIEW.mode === "diagram");
  if (render) renderStack();
}

/* ------------------------------------------------------------------ stack drawing for export */
function stackFigureSVG(title) {
  const maxD = depthOf(S.design.stack);
  const ctx = document.createElement("canvas").getContext("2d");
  const textW = (t, px, bold) => { ctx.font = `${bold ? "bold " : ""}${px}px Arial, Helvetica, sans-serif`; return ctx.measureText(t).width; };
  let gW = 0;
  const scanG = (items) => items.forEach((it) => { if (it.kind === "group") { gW = Math.max(gW, textW(`${it.name} ×${it.repeats}`, 13, true)); scanG(it.children); } });
  scanG(S.design.stack);
  const LW = Math.max(120, Math.ceil(gW) + 30), BX = 24 + maxD * LW, BW = 230, TX = BX + BW + 16;
  const F = 'font-family="Arial, Helvetica, sans-serif"';
  const X = (s) => String(s).replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;");
  const out = [], brackets = []; let y = title ? 46 : 16, textMax = 0, gi = 0; const grads = [];
  const hgt = (d) => (d > 0 ? Math.max(22, Math.min(72, 14 + 26 * Math.log10(1 + d / 4))) : 22);
  const plain = (h) => h.replace(/<sub>(.*?)<\/sub>/g, "$1").replace(/<[^>]+>/g, "").replace(/&amp;/g, "&");
  const bnd = (txt) => {
    const t = plain(txt); textMax = Math.max(textMax, textW(t, 13));
    out.push(`<rect x="${BX}" y="${y}" width="${BW}" height="28" fill="url(#hatch)" stroke="#555"/><text x="${TX}" y="${y + 18}" font-size="13" ${F} fill="#333" font-style="italic">${X(t)}</text>`);
    y += 28;
  };
  bnd(topText());
  const walk = (items, depth) => items.forEach((it) => {
    if (it.kind === "group") {
      const y0 = y;
      if (!it.children.length) { out.push(`<rect x="${BX}" y="${y}" width="${BW}" height="16" fill="none" stroke="#999" stroke-dasharray="4 3"/>`); y += 16; }
      walk(it.children, depth + 1);
      brackets.push({ y0, y1: y, depth, name: it.name, rep: it.repeats });
    } else {
      const h = hgt(+it.thickness), col = colorOf(it);
      let fill = col;
      if (isGraded(it)) { const id = "g" + gi++; grads.push(`<linearGradient id="${id}" x1="0" y1="0" x2="0" y2="1"><stop offset="0" stop-color="${col}"/><stop offset="1" stop-color="${shade(col, -0.25)}"/></linearGradient>`); fill = `url(#${id})`; }
      const t = `${it.name}: ${matLabel(it)}, ${fmt(+it.thickness, 4)} nm${dopShort(it) ? ", " + dopShort(it) + " cm⁻³" : ""}`;
      textMax = Math.max(textMax, textW(t, 13));
      out.push(`<rect x="${BX}" y="${y.toFixed(1)}" width="${BW}" height="${h.toFixed(1)}" fill="${fill}" stroke="#333" stroke-width="0.8"/>
        <text x="${TX}" y="${(y + h / 2 + 4.5).toFixed(1)}" font-size="13" ${F} fill="#111">${X(t)}</text>`);
      y += h;
    }
  });
  walk(S.design.stack, 0);
  bnd(subText());
  for (const b of brackets) {
    const x = BX - 10 - (maxD - 1 - b.depth) * LW, xm = x - 8;
    out.push(`<path d="M${x} ${b.y0 + 1} H${xm} V${b.y1 - 1} H${x}" fill="none" stroke="#1f5fae" stroke-width="1.6"/>`);
    out.push(`<text x="${xm - 6}" y="${((b.y0 + b.y1) / 2 + 4.5).toFixed(1)}" text-anchor="end" font-size="13" ${F} fill="#1f5fae" font-weight="bold">${X(b.name)} ×${b.rep}</text>`);
  }
  const H = y + 16, W = Math.ceil(Math.max(TX + textMax + 24, title ? textW(title, 16, true) + 32 : 0));
  const head = title ? `<text x="16" y="26" font-size="16" font-weight="bold" ${F} fill="#111">${X(title)}</text>` : "";
  return `<svg xmlns="http://www.w3.org/2000/svg" width="${W}" height="${H}" viewBox="0 0 ${W} ${H}">
<defs>${grads.join("")}<pattern id="hatch" width="8" height="8" patternUnits="userSpaceOnUse" patternTransform="rotate(45)"><rect width="8" height="8" fill="#fff"/><line x1="0" y1="0" x2="0" y2="8" stroke="#bbb" stroke-width="2"/></pattern></defs>
<rect width="100%" height="100%" fill="#fff"/>${head}${out.join("\n")}</svg>`;
}
function exportStackFigure(kind) {
  const svg = stackFigureSVG(`${S.design.name || "Layer stack"} (groups drawn once, ×N = repeats)`);
  if (kind === "svg") return download(svg, slug() + "_stack.svg", "image/svg+xml");
  const img = new Image(), scale = 3;
  img.onload = () => {
    const c = document.createElement("canvas"); c.width = img.width * scale; c.height = img.height * scale;
    const g = c.getContext("2d"); g.scale(scale, scale); g.drawImage(img, 0, 0);
    c.toBlob((b) => { const a = document.createElement("a"); a.href = URL.createObjectURL(b); a.download = slug() + "_stack.png"; a.click(); setTimeout(() => URL.revokeObjectURL(a.href), 2000); }, "image/png");
  };
  img.onerror = () => toast("Could not render the PNG; try SVG", true);
  img.src = "data:image/svg+xml;charset=utf-8," + encodeURIComponent(svg);
}

/* ------------------------------------------------------------------ plot toolbar */
const PLOT_TOOLS = [["zoom", "⬚ Zoom", "Drag a box to zoom (double-click the plot to reset)"], ["pan", "✥ Pan", "Drag to pan"],
  ["in", "＋", "Zoom in"], ["out", "－", "Zoom out"], ["reset", "⟲ Reset", "Reset axes"],
  ["png", "PNG", "Download as high-resolution PNG"], ["svg", "SVG", "Download as SVG (vector)"], ["csv", "CSV", "Download the plotted data as CSV"]];
function addPlotBar(el, csvFn) {
  const bar = document.createElement("div"); bar.className = "plot-bar";
  bar.innerHTML = PLOT_TOOLS.filter(([k]) => k !== "csv" || csvFn).map(([k, l, t]) => `<button class="pb" data-pb="${k}" title="${t}">${l}</button>`).join("");
  const head = el.parentNode.querySelector(".card-head");
  (head || el.parentNode).appendChild(bar);
  const zoomBy = (f) => {
    if (!el._fullLayout) return; const upd = {};
    for (const ax of Object.keys(el._fullLayout).filter((a) => /^[xy]axis\d*$/.test(a))) {
      const r = el._fullLayout[ax].range; if (!r) continue;
      const c = (r[0] + r[1]) / 2, h = (r[1] - r[0]) / 2 * f;
      upd[`${ax}.range`] = [c - h, c + h]; upd[`${ax}.autorange`] = false;
    }
    Plotly.relayout(el, upd);
  };
  bar.addEventListener("click", (e) => {
    const b = e.target.closest("[data-pb]"); if (!b || !el.data) return;
    const k = b.dataset.pb;
    if (k === "zoom" || k === "pan") { Plotly.relayout(el, { dragmode: k }); $$(".pb", bar).forEach((x) => x.classList.toggle("on", x === b)); }
    else if (k === "in") zoomBy(0.5);
    else if (k === "out") zoomBy(2);
    else if (k === "reset") resetPlot(el);
    else if (k === "csv") csvFn();
    else {
      const ex = el._exportFig ? el._exportFig() : null;        // a plot may export a trimmed copy (e.g. without a legend)
      Plotly.downloadImage(ex ? ex.fig : el, { format: k, width: el.clientWidth, height: ex ? ex.height : el.clientHeight, scale: k === "png" ? 4 : 1, filename: `${slug()}_${el.id.replace("plot-", "")}` });
    }
  });
  $(".pb[data-pb=zoom]", bar).classList.add("on");
  el.addEventListener("dblclick", () => resetPlot(el));
}
/** Record a plot's home view (Reset / double-click) from the layout it was drawn with: fixed ranges stay, the rest autorange. */
function setHome(el, lay) {
  el._home = {};
  for (const ax of Object.keys(el._fullLayout || {}).filter((a) => /^[xy]axis\d*$/.test(a)))
    el._home[ax] = lay[ax] && Array.isArray(lay[ax].range) ? lay[ax].range.slice() : null;
}
function resetPlot(el) {
  if (!el._home && el._fullLayout) setHome(el, {});
  const home = el._home; if (!home) return;
  const upd = {};
  for (const [ax, r] of Object.entries(home)) { if (r) { upd[`${ax}.range`] = r.slice(); upd[`${ax}.autorange`] = false; } else upd[`${ax}.autorange`] = true; }
  Plotly.relayout(el, upd);
}
