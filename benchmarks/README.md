# Published benchmarks (step 2 of the validation plan)

Each script reproduces one published data set at zero bias and prints the simulation next to the measured values.
Run from the repository root, e.g. `PYTHONPATH=. python3 benchmarks/heikman2003_algan_gan.py auto romanov karpov2007`.
Results as of v0.3.10 are summarized in `tests/test_benchmarks.py`, which keeps them from drifting.

## Independent solver: 1D-DDCC (Yuh-Renn Wu, NTU)

`ddcc_comparison.py` translates 13 examples, layer by layer, from GAMMA-Band's built structure into
1D-DDCC input (same band edges, masses, dopant levels and polarization sheets) and compares the results
at zero bias. 1D-DDCC is not included here; download it from https://yrwu-wk.ee.ntu.edu.tw/?p=302 and run
`DDCC_EXE=/path/to/user/ddcc.exe PYTHONPATH=. python3 benchmarks/ddcc_comparison.py`.

Results (Dec 2026, GAMMA-Band v0.3.16, DDCC version 465):
- Classical: sheet densities agree within 1% in all 13 cases; band edges within 0.2–13 meV, except
  (a) next to strong polarization sheets, 30–57 meV at DDCC's 2 Å grid, halving each time DDCC's grid
  is halved (DDCC discretization), and (b) at ohmic contacts on undoped material, 39–40 meV, because DDCC
  puts EF at midgap there rather than at the intrinsic level.
- Schrödinger–Poisson: 2DEG ground levels agree within 1 meV and channel densities within 2%
  (AlGaN/GaN, GaAs/AlGaAs, InGaAs/InAlAs); c-plane InGaN MQW e1–hh1 2.8474 vs 2.8475 eV in all 5 wells.
- Not compared: tilted p-i-n wells at zero bias (semipolar/nonpolar LEDs, GaAs QW laser), where DDCC's
  single QM window finds no doubly bound states.
