// Runs api.bias in the real browser engine (Pyodide, 32-bit WebAssembly numpy), which native numpy cannot imitate.
// node run_bias.mjs <pyodide dir> <repo dir> <example.json> <Vmax> [full|interface]
import fs from "fs";
const [dir, src, ex, vmax, model = "full"] = process.argv.slice(2);
const { loadPyodide } = await import(dir + "/pyodide.mjs");
const py = await loadPyodide({ indexURL: dir + "/" });
await py.loadPackage(dir + "/" + fs.readdirSync(dir).find((f) => /^numpy-.*wasm32\.whl$/.test(f)));
py.FS.mkdirTree("/home/pyodide/band_sim");
for (const f of fs.readdirSync(src + "/band_sim")) if (f.endsWith(".py"))
  py.FS.writeFile("/home/pyodide/band_sim/" + f, fs.readFileSync(src + "/band_sim/" + f));
py.globals.set("djson", fs.readFileSync(ex, "utf8"));
py.globals.set("vmax", Number(vmax));
py.globals.set("model", model);
const t = Date.now();
try {
  console.log("J", py.runPython(`
import sys, json, numpy as np; sys.path.insert(0, "/home/pyodide")
from band_sim import api
d = json.loads(djson)
d["bias"] = {"btbt": True} if model == "btbt" else {"thermionic": True, "tunnel": True, "tunnel_model": model}
r = api.bias(d, list(np.arange(0, vmax + 1e-9, 0.25)))
str(["%.2e" % j for j in r["J"]])`));
} catch (e) { console.log("ERR", String(e).split("\n").slice(-4).join("\n")); }
console.log("s", (Date.now() - t) / 1000);
