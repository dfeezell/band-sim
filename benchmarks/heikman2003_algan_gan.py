"""Benchmark: 2DEG sheet density of Al0.32GaN/GaN and GaN/Al0.32GaN/GaN vs barrier and cap thickness.
Data: Heikman et al., J. Appl. Phys. 93, 10114 (2003) (Hall, 300 K). Surface donors 1.7 eV (AlGaN) / 0.95 eV (GaN) below E_c
as in the paper. Run: PYTHONPATH=. python3 benchmarks/heikman2003_algan_gan.py auto romanov karpov2007 ..."""
import json, copy, math, sys
from band_sim import api
base=json.load(open("examples/algan_gan_hemt_surface_donors.band.json"))
base["stack"][1]["thickness"]=1000; base["stack"][1]["doping"]=1e15
def L(name, mat, x, t):
    l=copy.deepcopy(base["stack"][0]); l.update(name=name, material=mat, x=x, thickness=t); return l
buf=base["stack"][1]
cases=[("A t=5",[L("b","AlGaN",.32,5),buf],1.7,2.6e12),("A t=10",[L("b","AlGaN",.32,10),buf],1.7,1.03e13),
       ("A t=40",[L("b","AlGaN",.32,40),buf],1.7,1.45e13),("B cap0",[L("b","AlGaN",.32,20),buf],1.7,1.29e13),
       ("B cap30",[L("c","GaN",0,30),L("b","AlGaN",.32,20),buf],0.95,5.9e12),("B cap228",[L("c","GaN",0,228),L("b","AlGaN",.32,20),buf],0.95,7.0e12),
       ("C t=50",[L("c","GaN",0,228),L("b","AlGaN",.32,50),buf],0.95,1.24e13)]
for ps in sys.argv[1:]:
    row=[]; errs=[]
    for name, st, lev, m in cases:
        d=copy.deepcopy(base); d["stack"]=st; d["top_contact"]["surface_states"]["level"]=lev; d["polarization"]["set"]=ps
        r=api.equilibrium(d); ns=r["summary"]["ns_total"]; row.append(f"{ns/1e12:5.2f}"); errs.append(ns/m-1)
    big=[e for e,c in zip(errs,cases) if c[0]!="A t=5"]
    print(f"{ps:14s}", " ".join(row), f" mean err (t>=10) {100*sum(big)/len(big):+.0f}%  rms {100*math.sqrt(sum(e*e for e in big)/len(big)):.0f}%")
print("measured      ", " ".join(f"{c[3]/1e12:5.2f}" for c in cases))
