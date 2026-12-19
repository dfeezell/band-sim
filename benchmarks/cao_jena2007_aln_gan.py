"""Benchmark: AlN/GaN 2DEG vs AlN thickness at 77 K. Data: Cao & Jena, Appl. Phys. Lett. 90, 182112 (2007): about
5e12 cm^-2 at 2 nm, 5.5e13 at 7 nm; free-surface barrier 3.0 eV (as in the paper). Run with polarization set names as arguments."""
import json, copy, sys
from band_sim import api
base=json.load(open("examples/algan_gan_hemt_surface_donors.band.json"))
base["stack"][1]["thickness"]=1000; base["stack"][1]["doping"]=1e15
for ps in sys.argv[1:]:
  row=[]
  for t in (2,3,4,5,6,7):
    d=copy.deepcopy(base); d["stack"][0].update(material="AlN", x=0, thickness=t); d["temperature"]=77
    d["top_contact"]["surface_states"]["level"]=3.0; d["polarization"]["set"]=ps; d["quantum"]={"enabled":True}
    r=api.equilibrium(d); row.append(f"{r['summary']['ns_total']/1e13:.2f}{'' if r['summary']['converged'] else '!'}")
  print(f"{ps:14s}", row)
print("measured: 2 nm 0.5, 7 nm 5.5 (1e13 cm^-2, 77 K)")
