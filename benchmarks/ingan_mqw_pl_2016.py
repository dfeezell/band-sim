"""Benchmark: c-plane InGaN/(In)GaN 5-period MQW e1-hh1 wavelength vs room-temperature PL, samples A-E of
Nanoscale Res. Lett. 11, 517 (2016) (PMC5122532; fully strained by RSM). A and B keep the full polarization field per the paper;
PL lies a Stokes shift below e1-hh1. Run with polarization set names (or default) as arguments."""
import json, copy, sys
from band_sim import api
def L(name, mat, x, t, typ="none", N=0):
    return dict(kind="layer", name=name, material=mat, x=x, y=0, x_end=None, y_end=None, thickness=t, doping_type=typ, doping=N, Ea=None, relaxed=False)
samples={"A":(0.148,2.90,0.0,12.36,451.0),"B":(0.173,2.48,0.0,9.90,456.0),"C":(0.195,2.10,0.038,10.65,438.1),"D":(0.232,2.30,0.012,10.06,461.7),"E":(0.265,2.62,0.0,9.94,469.5)}
for ps in sys.argv[1:]:
  for k,(xw,tw,xb,tb,lam) in samples.items():
    st=[L("cap","GaN",0,30)]
    for i in range(5):
        st += [L(f"QB{i}","InGaN" if xb else "GaN",xb,tb), L(f"QW{i}","InGaN",xw,tw)]
    st += [L("QBlast","InGaN" if xb else "GaN",xb,tb), L("buffer","GaN",0,500,"n",1e17)]
    d=dict(name=k, temperature=300, substrate=dict(material="GaN",x=0,y=0), orientation=dict(theta=0), polarization=dict(set=ps) if ps!="default" else {},
           top_contact=dict(type="free"), bottom_contact=dict(type="ohmic"), stack=st, quantum=dict(enabled=True))
    r=api.equilibrium(d); q=r["summary"]["quantum"]
    E=[i for i in r["interfaces"]]
    print(f"{ps:10s} {k}: e1-hh1 {q['wavelength']:.1f} nm (PL {lam})  overlap {q['overlap']:.3f}")
