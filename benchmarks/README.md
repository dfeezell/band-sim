# Published benchmarks (step 2 of the validation plan)

Each script reproduces one published data set at zero bias and prints the simulation next to the measured values.
Run from the repository root, e.g. `PYTHONPATH=. python3 benchmarks/heikman2003_algan_gan.py auto romanov karpov2007`.
Results as of v0.3.10 are summarized in `tests/test_benchmarks.py`, which keeps them from drifting.
