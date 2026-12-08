/* Test stand-in for Pyodide: the page's calls into band_sim.api are sent to the
   local test server (server.py), which runs the same Python code natively.
   Used only by the browser UI test; the real app loads Pyodide from the CDN. */
window.loadPyodide = async () => ({
  loadPackage: async () => {},
  FS: { mkdirTree() {}, writeFile() {} },
  runPython() {},
  pyimport: () => new Proxy({}, {
    get: (_, fn) => (...args) => {
      const x = new XMLHttpRequest();
      x.open("POST", "/api/" + fn, false);
      x.send(JSON.stringify(args));
      if (x.status !== 200) throw new Error(`api.${fn}: HTTP ${x.status} ${x.responseText}`);
      return x.responseText;
    },
  }),
});
