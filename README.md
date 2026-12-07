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
| 1 | Materials database, strain, III-nitride polarization at any orientation, Poisson at equilibrium, web page | **done (v0.1)** |
| 2 | Schrödinger–Poisson: subbands and wavefunctions in quantum wells and 2DEGs | next |
| 3 | Bias: drift-diffusion, recombination, thermionic emission, tunneling, I–V curves | planned |
| 4 | Validation against published cases, course examples, help pages | planned |

## What version 0.1 does

- **Stack builder** with repeated groups (quantum wells), graded compositions, n/p doping with incomplete ionization.
- **Materials:** GaAs, AlAs, InAs, InP, GaP, AlP and AlGaAs, InGaAs, InAlAs, InGaP, AlInP, GaAsP, InAsP, InGaAsP, AlGaInAs
  (Vurgaftman, Meyer and Ram-Mohan 2001: Γ/X/L valleys, offsets, deformation potentials); GaN, AlN, InN, AlGaN, InGaN,
  AlInN, AlInGaN (Vurgaftman and Meyer 2003; polarization constants as in Romanov et al. 2006); Si.
- **Strain:** pseudomorphic to the substrate. Zinc blende (001) with hh/lh splitting; wurtzite at any inclination angle
  with the full strain tensor (Romanov et al., J. Appl. Phys. 100, 023522, 2006).
- **Polarization:** spontaneous + piezoelectric, projected on the growth direction, interface sheet charges and bulk charge in graded layers.
- **Poisson solver:** Fermi–Dirac statistics, multi-valley conduction band, ohmic / Schottky (pinned) / free boundaries.
- **Outputs:** band diagram, carrier and ionized-dopant densities, electric field, layer and interface tables (strain,
  polarization, sheet charges, sheet carrier densities), CSV and PNG export.
- **Examples:** Si and GaAs pn junctions, modulation-doped AlGaAs/GaAs, Schottky barrier, InGaAs/GaAs and InGaAs/InGaAsP
  quantum wells, InAlAs/InGaAs HEMT, Ga- and N-polar GaN HEMTs, InGaN LEDs on c-plane, (20-21) and m-plane,
  graded-AlGaN polarization doping and a GaN tunnel junction.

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

## License

MIT
