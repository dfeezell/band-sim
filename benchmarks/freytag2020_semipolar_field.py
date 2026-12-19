"""Benchmark: polarization field in semipolar InGaN QWs. Data: Freytag et al., Appl. Phys. Lett. 116, 062106 (2020):
(20-21) In0.13: 0.33 MV/cm, (20-2-1) In0.18: 0.458 MV/cm (magnitudes; sign conventions differ). Prints dP/eps for a 3 nm QW."""
import json, sys
from band_sim import api
EPS0=8.8541878e-12
def L(name, mat, x, t, typ="none", N=0):
    return dict(kind="layer", name=name, material=mat, x=x, y=0, x_end=None, y_end=None, thickness=t, doping_type=typ, doping=N, Ea=None, relaxed=False)
cases=[("(20-21) x=0.13",75.09,0.13,"+0.33"),("(20-2-1) x=0.18",180-75.09,0.18,"-0.458"),("c-plane x=0.15",0,0.15,"")]
for ps in sys.argv[1:]:
    out=[]
    for name,th,x,meas in cases:
        st=[L("b1","GaN",0,20),L("qw","InGaN",x,3),L("b2","GaN",0,20),L("buf","GaN",0,200,"n",1e17)]
        d=dict(name="s",temperature=300,substrate=dict(material="GaN",x=0,y=0),orientation=dict(theta=th),polarization=dict(set=ps),
               top_contact=dict(type="ohmic"),bottom_contact=dict(type="ohmic"),stack=st)
        r=api.equilibrium(d)
        sig=r["interfaces"][0]["sigma"]   # C/m^2 at b1/qw
        eps=[l for l in r["layers"] if l["label"]=="qw"][0].get("eps")
        out.append(f"{name}: dP={sig:+.4f} C/m2 F~{sig/(EPS0*(eps or 10.3))/1e8:+.2f} MV/cm (meas {meas})")
    print(ps, " | ".join(out))
