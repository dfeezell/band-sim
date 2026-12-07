/* Pop-out layer editor.
   In pop-out mode the Properties panel leaves the left column (so the stack gets the full height) and opens
   as a floating window beside the layer you click. ▲ / ▼ step to the layer above / below; the window can be
   dragged by its title bar and remembers where you put it. "Dock" puts it back under the stack. */
"use strict";
const ED = { float: true, open: false, pos: null, focusFirst: false };

function edOrder() {                 // every item, top -> bottom, groups before their children
  const out = [];
  const walk = (items, p) => items.forEach((it, i) => { const q = p.concat(i); out.push(q); if (it.kind === "group") walk(it.children, q); });
  walk(S.design.stack, []);
  return out;
}
function edStep(dir) {
  if (!S.design || !S.sel) return;
  const ord = edOrder(), key = S.sel.join(".");
  let i = ord.findIndex((p) => p.join(".") === key);
  do { i += dir; } while (i >= 0 && i < ord.length && getAt(ord[i])?.kind === "group");
  if (i < 0 || i >= ord.length) return;
  S.sel = ord[i]; VIEW.scrollToSel = true;
  renderStack(); renderProps(); edUpdateNav();
  const row = $(`#stack .row[data-path="${S.sel.join(".")}"]`); if (row) row.scrollIntoView({ block: "nearest" });
  const first = $("#props input:not([type=range]), #props select"); if (first && ED.focusFirst) first.focus();
}
function edUpdateNav() {
  if (!S.design || !$("#p-pos")) return;
  const key = S.sel ? S.sel.join(".") : "";
  const ord = edOrder().filter((p) => getAt(p)?.kind !== "group" || p.join(".") === key);
  const i = ord.findIndex((p) => p.join(".") === key);
  $("#p-pos").textContent = i >= 0 ? `${i + 1} / ${ord.length}` : "";
  $("#p-prev").disabled = i <= 0; $("#p-next").disabled = i < 0 || i >= ord.length - 1;
}
function edPlace(anchor) {
  const panel = $(".props-panel");
  if (ED.pos) { panel.style.left = ED.pos.x + "px"; panel.style.top = ED.pos.y + "px"; return; }
  const left = $(".left").getBoundingClientRect();
  const w = panel.offsetWidth || 440, h = panel.offsetHeight || 420;
  let x = left.right + 10;
  if (x + w > innerWidth - 8) x = Math.max(8, innerWidth - w - 8);
  let y = anchor ? anchor.getBoundingClientRect().top - 40 : left.top + 40;
  y = Math.min(Math.max(8, y), Math.max(8, innerHeight - h - 8));
  panel.style.left = x + "px"; panel.style.top = y + "px";
}
function edOpen(anchor) {
  if (!ED.float || !S.sel) return;
  const was = ED.open;
  ED.open = true; document.body.classList.add("props-open");
  edUpdateNav();
  if (!was || !ED.pos) edPlace(anchor);
}
function edClose() { ED.open = false; document.body.classList.remove("props-open"); }
function edSetFloat(on, save = true) {
  ED.float = on;
  document.body.classList.toggle("props-float", on);
  if (on) edClose();
  else { const p = $(".props-panel"); p.style.left = p.style.top = ""; }
  $("#btn-dock").textContent = on ? "⇲ Dock" : "⇱ Pop out";
  $("#btn-dock").title = on ? "Put the editor back under the stack" : "Edit layers in a pop-out window beside the stack";
  if (save) try { localStorage.setItem("band-props-float", on ? "1" : "0"); } catch (_) { /* */ }
  edUpdateNav();
  window.dispatchEvent(new Event("resize"));
}

function initLayerEditor() {
  const head = $(".props-panel .panel-head");
  $("#props-title").insertAdjacentHTML("afterend", `<span class="pnav">
      <button class="icon" id="p-prev" title="Layer above (Alt+↑)">▲</button><span id="p-pos"></span>
      <button class="icon" id="p-next" title="Layer below (Alt+↓)">▼</button></span>
    <span class="spacer"></span><button class="icon" id="btn-dock"></button>
    <button class="icon" id="p-close" title="Close (Esc)">✕</button>`);
  $("#p-prev").addEventListener("click", () => edStep(-1));
  $("#p-next").addEventListener("click", () => edStep(1));
  $("#p-close").addEventListener("click", edClose);
  $("#btn-dock").addEventListener("click", () => { const f = !ED.float; edSetFloat(f); if (f) edOpen(); });

  // open on a click in the stack (list rows, diagram blocks, group labels, to-scale strip)
  document.addEventListener("click", (e) => {
    if (!ED.float) return;
    if (e.target.closest("input, select, [data-tog], .chip, #dg-ctrls, .dg-palette")) return;
    const hit = e.target.closest("#stack .row[data-path], #stack-diagram [data-path], #stack-diagram .dg-strip rect[data-path]");
    if (!hit || ["stack", "top", "sub"].includes(hit.dataset.path)) return;
    setTimeout(() => edOpen($("#stack-diagram .dg-blocks .sel, #stack .row.sel")), 0);
  }, true);
  // a click anywhere else (plots, tabs, toolbar) closes it, so it never sits over the graphs
  document.addEventListener("pointerdown", (e) => {
    if (!ED.float || !ED.open) return;
    if (e.target.closest(".props-panel, #stack, #stack-diagram, .stack-tools, .toast, .menu-list")) return;
    edClose();
  });
  $$(".stack-tools [data-act='add-layer'], .stack-tools [data-act='add-group'], .stack-tools [data-act='dup']").forEach((b) =>
    b.addEventListener("click", () => setTimeout(() => edOpen($("#stack-diagram .sel, #stack .row.sel")), 0)));

  document.addEventListener("keydown", (e) => {
    if (!ED.float || !ED.open) return;
    if (e.key === "Escape") { edClose(); return; }
    if (e.altKey && (e.key === "ArrowUp" || e.key === "ArrowDown")) {
      e.preventDefault();
      const a = document.activeElement; if (a && $("#props").contains(a)) a.dispatchEvent(new Event("change", { bubbles: true }));
      ED.focusFirst = $("#props").contains(document.activeElement);
      edStep(e.key === "ArrowUp" ? -1 : 1); ED.focusFirst = false;
    }
  });
  head.addEventListener("pointerdown", (e) => {
    if (!ED.float || e.target.closest("button, input, select")) return;
    const p = $(".props-panel"), r = p.getBoundingClientRect(), dx = e.clientX - r.left, dy = e.clientY - r.top;
    head.setPointerCapture(e.pointerId);
    const mv = (ev) => {
      ED.pos = { x: Math.min(Math.max(0, ev.clientX - dx), innerWidth - 60), y: Math.min(Math.max(0, ev.clientY - dy), innerHeight - 40) };
      p.style.left = ED.pos.x + "px"; p.style.top = ED.pos.y + "px";
    };
    const up = () => { head.removeEventListener("pointermove", mv); head.removeEventListener("pointerup", up); };
    head.addEventListener("pointermove", mv); head.addEventListener("pointerup", up);
  });
  head.addEventListener("dblclick", (e) => { if (ED.float && !e.target.closest("button")) { ED.pos = null; edPlace($("#stack-diagram .sel, #stack .row.sel")); } });
  let f = true; try { f = localStorage.getItem("band-props-float") !== "0"; } catch (_) { /* */ }
  edSetFloat(f, false);
}
