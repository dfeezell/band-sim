# GAMMA-Band

A browser-based 1D band diagram simulator for semiconductor heterostructures: pn and pin junctions, HEMTs,
quantum wells and tunnel junctions in Si, GaAs- and InP-based III-V alloys and the III-nitrides. For III-nitrides
it handles polar, semipolar and nonpolar growth orientations with an adjustable polarization scale.
It is meant as a free tool in the spirit of SiLENSe and nextnano, for research and for teaching.

**Use it online:** https://dfeezell.github.io/band-sim/ (nothing to install; the first load takes about 10 s
while the Python engine downloads into the browser).

![screenshot](docs/screenshot.png)

## Status

| Step | What | State |
|---|---|---|
| 1 | Materials database, strain, III-nitride polarization at any orientation, Poisson at equilibrium, MOS gates, web page | **done (v0.2)** |
| 2 | Schrödinger–Poisson: subbands and wavefunctions in quantum wells and 2DEGs | done (v0.3, optional toggle) |
| 3 | Bias: drift-diffusion, recombination, thermionic emission, tunneling, I–V curves | planned |
| 4 | Validation against published cases, course examples, help pages | planned |

**Later (after the basics are vetted):** optional dopant diffusion tails per layer (exponential decay in nm/decade, e.g. Mg into an InGaN active region); high-frequency C–V (needs the bias solver).

**Decision pending (with step 2):** whether the default nitride band offsets should switch from the 70:30 rule to the VM2003 absolute valence-band energies (both selectable now).

## What version 0.2 does

- **Stack builder** with a block-diagram view (drag and drop, to-scale strip, PNG/SVG export) and a list view; repeated groups
  (quantum wells), graded compositions, n/p doping with incomplete ionization, fixed interface sheet charges; pop-out layer editor.
- **Materials:** GaAs, AlAs, InAs, InP, GaP, AlP and AlGaAs, InGaAs, InAlAs, InGaP, AlInP, GaAsP, InAsP, InGaAsP, AlGaInAs
  (Vurgaftman, Meyer and Ram-Mohan 2001: Γ/X/L valleys, offsets, deformation potentials); GaN, AlN, InN, AlGaN, InGaN,
  AlInN, AlInGaN (Vurgaftman and Meyer 2003; polarization constants selectable; default Romanov et al. 2006 with Bernardini 1997 spontaneous polarization; Auto = Dreyer et al. PRX 2016 for c-plane, Prodhomme et al. PRB 2013 for tilted growth); the antimonides GaSb, AlSb,
  InSb, InGaSb, AlGaSb, AlInSb, InAsSb, GaAsSb, AlAsSb, AlGaAsSb, InGaAsSb; Si, Ge and SiGe; gate dielectrics SiO₂, Si₃N₄, Al₂O₃,
  HfO₂, ZrO₂. All on one absolute (vacuum-referenced) energy scale.
- **MOS gates:** metal gate with work function and gate voltage (V<sub>G</sub> slider), surface potential and semiconductor charge.
- **Strain:** pseudomorphic to the substrate. Zinc blende (001) with hh/lh splitting; Si/Ge/SiGe (001) with Δ2/Δ4 valley
  and hh/lh splitting (Van de Walle 1989; switchable); wurtzite at any inclination angle
  with the full strain tensor (Romanov et al., J. Appl. Phys. 100, 023522, 2006).
- **Polarization:** spontaneous + piezoelectric, projected on the growth direction, interface sheet charges and bulk charge in graded layers.
- **Poisson solver:** Fermi–Dirac statistics, multi-valley conduction band, ohmic / Schottky (pinned) / free boundaries;
  optional surface states on a free surface (donor or acceptor level, or D<sub>it</sub> with a neutral level; Ibbetson model).
- **Schrödinger–Poisson (optional toggle):** quantized electrons and holes in quantum regions (automatic: one per quantum
  well, merged for coupled wells and superlattices, 30 nm around HEMT/MOS channels; or a range you set), position-dependent
  effective masses with BenDaniel–Duke matching, Γ/X/L and Δ2/Δ4 valleys with their masses along (001), heavy and light holes;
  self-consistent with Poisson (Trellakis predictor–corrector). Shows |ψ|² at each level, a table of subbands and sheet
  densities, and for every quantum well the e1–h1 transition energy, wavelength and electron–hole overlap.
- **Parameter sweeps:** vary temperature, gate voltage, barrier, polarization, orientation, surface states or any layer's thickness,
  composition, doping or sheet charge, and plot sheet densities, surface band bending, field or low-frequency C–V against it.
- **Outputs:** band diagram (with vacuum level and gate metal), carrier and ionized-dopant densities, electric field as separate
  linked plots, plus electrostatic potential and space charge (with polarization sheets), each with zoom/pan/PNG/SVG/CSV, layer and interface tables (strain,
  polarization, sheet charges, sheet carrier densities), CSV and PNG export.
- **Examples:** Si MOS capacitors (accumulation, flat band, inversion), a TiN/HfO₂/SiO₂/Si gate stack, a GaN MOS-HEMT, Si and GaAs pn junctions, modulation-doped AlGaAs/GaAs, Schottky barrier, InGaAs/GaAs and InGaAs/InGaAsP
  quantum wells, InAlAs/InGaAs HEMT, Ga- and N-polar GaN HEMTs, InGaN LEDs on c-plane, (20-21) and m-plane,
  graded-AlGaN polarization doping, a GaN tunnel junction, an AlGaN/GaN HEMT with surface donors, and antimonides
  (InAsSb nBn detector, InGaAsSb QW emitter, InAs/AlSb HEMT, InAs/GaSb superlattice).

See *Help & Theory* in the app for the equations, conventions, sources and limitations.

## Using the engine from Python

The engine needs only numpy.

```bash
pip install -e .
```

```python
import json
from band_sim.api import equilibrium

design = json.load(open("examples/algan_gan_hemt.band.json"))
r = equilibrium(design)
print(r["layers"][1]["ns"])          # 2DEG sheet density, cm^-2
x, Ec = r["bands"]["x"], r["bands"]["Ec"]
```

## Tests

```bash
pip install pytest
pytest
```

The tests compare against analytic results: built-in voltage and depletion field of pn junctions, the AlGaN/GaN
2DEG density from the sheet-charge electrostatics, the semipolar sign change of the InGaN/GaN polarization, Miller-index
angles, room-temperature band gaps and lattice matching; and they check that every example converges.

### Browser UI test

`tests/browser/test_ui.py` drives the real page in headless Chromium and checks that the interface does not break:

- every example on every tab (Band Diagram, Sweep with every output, Layers, Materials, Help): no JavaScript errors,
  every plot drawn, no overlapping or clipped plot text (tick labels, axis titles, legends), the stacked depth plots
  aligned, no NaN or "undefined" shown, nothing scrolling sideways;
- workflows: edit then undo and redo (buttons and keyboard), save then reopen, every CSV export plus PNG/SVG, a C–V
  sweep and the reset of the Sweep tab when another structure loads, the surface-state, depletion-overlay and Si/Ge
  strain toggles, the plot options, stack editing, and every material on the Materials tab;
- browser zoom from 80 % to 150 % on every tab, with the stack panel and the tab panel never overlapping;
- a self-check that the overlap and NaN detectors really fire on a deliberately broken page.

```bash
pip install pytest playwright
python -m playwright install chromium
pytest tests/browser -q          # about 5 minutes; skipped if Playwright is missing
```

It needs no internet: a small local server (`tests/browser/server.py`) runs the same Python engine and a stand-in
for Pyodide sends the page's calls to it. `GAMMA_REAL_PYODIDE=1` loads the real Pyodide from the CDN instead.
`python tests/browser/server.py 8765` also serves the app locally for trying changes by hand.
Run it after any change to the web pages; `pytest tests --ignore=tests/browser` runs only the physics tests.

## License

MIT
