/* Help & Theory tab (static HTML). */
window.ABOUT_HTML = String.raw`
<h2>GAMMA-Band: what it does</h2>
<p>GAMMA-Band computes 1D energy-band diagrams of semiconductor layer stacks: heterostructures, pn and pin junctions,
quantum wells, HEMTs and tunnel junctions, in Si, GaAs- and InP-based III-V alloys and the III-nitrides. For
III-nitrides it handles polar, semipolar and nonpolar growth orientations with adjustable polarization.
Everything runs in your browser: the physics engine is Python (numpy) running in Pyodide.</p>
<p><b>This is version ${"0.3"}:</b> the self-consistent Poisson solution at thermal equilibrium, with optional
Schrödinger–Poisson quantization of wells, 2DEGs and inversion layers, and (step 3) a drift-diffusion
solver for applied bias in the <i>Bias (I–V)</i> tab, with optional thermionic emission at heterointerfaces and tunneling
through barriers, and band-to-band (Zener/Esaki) tunneling for tunnel junctions. Coming next: quantum states under bias.</p>

<h2>How to use it</h2>
<ul>
<li><b>Stack.</b> Layers run from the top surface down to the substrate. The <i>Diagram</i> view draws the stack as blocks
(drag them to reorder, or drag new blocks in from the palette); the strip on the right shows the whole stack to scale. The <i>List</i>
view is a compact table. Use <i>＋ Group</i> for repeated blocks such as quantum wells and set the × number. ⇥ and ⇤ move a layer into or
out of a group. <i>PNG</i> / <i>SVG</i> save a labeled drawing of the stack.</li>
<li><b>Layer editor.</b> Click a layer to open its editor in a pop-out window beside the stack (▲ ▼ or Alt+↑/↓ step through the layers,
drag the title bar to move it, Esc closes it). <i>⇲ Dock</i> puts it back under the stack.</li>
<li><b>Layer properties.</b> Material, composition (slider), thickness, doping and an optional linear composition
grade. The dopant ionization energy defaults to a typical value for the material (shown in the box) and can be overridden.
Tick <i>Fully relaxed</i> for a layer that is not strained to the substrate, or give a partial <i>Relaxation</i> in %: the layer's in-plane lattice constant is then a<sub>sub</sub> + R(a<sub>layer</sub> − a<sub>sub</sub>) (and likewise c for semipolar templates), with strain, band shifts and piezoelectric charge following from it. Each layer relaxes relative to the substrate, not to the layer below.</li>
<li><b>Top bar.</b> Temperature; the substrate, which sets the in-plane lattice constant every coherent layer is strained to;
the growth orientation (wurtzite only); a polarization scale (100 % = full theoretical charge); and the boundary conditions.</li>
<li><b>Auto</b> re-solves after every change. Ctrl+Enter solves, Ctrl+Z / Ctrl+Y undo and redo.</li>
<li><b>Plots.</b> The band diagram, carrier densities and electric field are separate plots that share the depth axis: zooming one
zooms all. Each has its own toolbar (zoom, pan, reset, PNG, SVG, CSV). Type a depth range in <i>Zoom</i> to keep it with the design.</li>
<li><b>Files.</b> Designs are saved as <code>.band.json</code>. The current design is also kept in your browser between visits.</li>
</ul>

<h2>Physics</h2>
<h3>Poisson equation</h3>
<p>Position x is the depth below the top surface; growth runs toward the surface (−x). With the Fermi level fixed at E<sub>F</sub> = 0
(thermal equilibrium), the electrostatic potential φ(x) satisfies</p>
<span class="eq">d/dx( ε dφ/dx ) = −q ( p − n + N<sub>D</sub><sup>+</sup> − N<sub>A</sub><sup>−</sup> ) + dP/dx</span>
<p>and every band edge is E(x) = E<sub>0</sub>(x) − qφ(x), where E<sub>0</sub> is the strained band edge of the local material on
an absolute (vacuum-like) scale. The equation is discretized by finite volumes on a mesh that is 0.1 nm fine at every interface
and coarsens to at most 1 nm inside thick layers (the field is computed on cell faces and drawn as straight segments between them); each heterointerface falls on a cell face. It is solved by Newton iteration from local charge neutrality.</p>
<h3>Carriers and dopants</h3>
<ul>
<li>Fermi–Dirac statistics with parabolic bands: n = Σ N<sub>c,i</sub> F<sub>1/2</sub>((E<sub>F</sub> − E<sub>c,i</sub>)/kT), summed over
the Γ, X and L valleys for zinc-blende materials (so indirect AlGaAs is handled), and over heavy and light holes.
F<sub>1/2</sub> uses the Bednarczyk approximation (error &lt; 0.4 %).</li>
<li>Incomplete ionization: N<sub>D</sub><sup>+</sup> = N<sub>D</sub> / (1 + 2 exp((E<sub>F</sub> − E<sub>D</sub>)/kT)),
N<sub>A</sub><sup>−</sup> = N<sub>A</sub> / (1 + 4 exp((E<sub>A</sub> − E<sub>F</sub>)/kT)). Defaults: Mg in GaN 170 meV (rising
linearly to 510 meV in AlN), Si in GaN 15 meV, shallow donors and acceptors in III-Vs 6 and 30 meV, P and B in Si 45 meV (these are the dilute-limit values).</li>
<li>Heavy doping: the ionization energy falls with concentration as E = E<sub>0</sub> − αN<sup>1/3</sup> (Pearson and Bardeen),
with α fixed by the Mott density N<sub>c</sub> of that dopant, E = E<sub>0</sub>(1 − (N/N<sub>c</sub>)<sup>1/3</sup>). N<sub>c</sub> follows
from the Mott criterion N<sub>c</sub><sup>1/3</sup>a = 0.26 with the hydrogenic radius a = e²/(8πε<sub>0</sub>ε<sub>r</sub>E<sub>0</sub>): about 2×10<sup>16</sup> cm<sup>−3</sup>
for donors in GaAs and InP, 7×10<sup>18</sup> for P and B in Si, 1.4×10<sup>17</sup> for Si in GaN and 2×10<sup>20</sup> for Mg in GaN
(so E<sub>A</sub> ≈ 125 meV at 10<sup>19</sup>, close to measured values). Above N<sub>c</sub> the dopants are fully ionized.
Not included yet: band-gap narrowing at high doping, and compensation (for example self-compensation of Mg above about 10<sup>19</sup>).</li>
</ul>
<h3>Boundary conditions</h3>
<ul>
<li><b>Ohmic:</b> the potential at the contact is the value that makes the adjacent material charge neutral.</li>
<li><b>Schottky / pinned:</b> the conduction-band edge at the surface sits Φ<sub>B</sub> above E<sub>F</sub> (a metal gate or a
surface Fermi level pinned by surface states).</li>
<li><b>Metal gate (MOS):</b> a metal of work function Φ<sub>m</sub> at gate voltage V<sub>G</sub> (bottom contact grounded).
Its Fermi level is at −qV<sub>G</sub> and the vacuum level at the metal surface is Φ<sub>m</sub> above it. The gate dielectric is an
insulator layer in the stack. Because no current flows through the oxide, the semiconductor stays in equilibrium (E<sub>F</sub> flat), so
the solution is exact for an MOS capacitor at any V<sub>G</sub>, with minority carriers in equilibrium (the low-frequency, or inversion-layer
present, case). The KPIs give the surface potential ψ<sub>s</sub> (band bending at the semiconductor surface) and the charge in the
semiconductor.</li>
<li><b>Free surface:</b> zero field outside the stack. The polarization bound charge at the surface is then included, which usually
gives very large fields: real surfaces are pinned, so use this option with care, or turn on surface states.</li>
</ul>
<h3>Surface states (free surface, optional)</h3>
<p>With a free top surface, the <b>Surface states</b> switch adds charge in states at the surface whose occupation follows the Fermi
level, so the surface pins itself instead of being set by hand. Off (the default) leaves the solver exactly as before. Three models:</p>
<ul>
<li><b>Donor level:</b> a density N<sub>ss</sub> (cm⁻²) of donor-like states at one energy E<sub>t</sub> = E<sub>c,s</sub> − E<sub>d</sub>
below the conduction band at the surface. They are neutral when filled and positive when empty:
σ<sub>ss</sub> = qN<sub>ss</sub> / [1 + exp((E<sub>F</sub> − E<sub>t</sub>)/kT)]. This is the model of Ibbetson et al., Appl. Phys. Lett.
77, 250 (2000), for AlGaN/GaN HEMTs: donors near 1.65 eV below E<sub>c</sub> supply the 2DEG electrons, giving a critical barrier
thickness t<sub>cr</sub> = ε(E<sub>d</sub> − ΔE<sub>c</sub>)/(qσ<sub>pol</sub>) (about 4 to 5 nm for Al<sub>0.25</sub>GaN) below which
no 2DEG forms, and n<sub>s</sub> ≈ σ<sub>pol</sub>(1 − t<sub>cr</sub>/t) above it.</li>
<li><b>Acceptor level:</b> the same with acceptor-like states, neutral when empty and negative when filled:
σ<sub>ss</sub> = −qN<sub>ss</sub> / [1 + exp((E<sub>t</sub> − E<sub>F</sub>)/kT)].</li>
<li><b>D<sub>it</sub> + neutral level:</b> a uniform density D<sub>it</sub> (cm⁻² eV⁻¹) across the gap with a charge neutrality level
E<sub>CNL</sub> (Bardeen's model): σ<sub>ss</sub> = qD<sub>it</sub>(E<sub>CNL</sub> − E<sub>F</sub>), with E<sub>F</sub> held inside the
gap at the surface. A large D<sub>it</sub> (10<sup>14</sup> cm⁻² eV⁻¹ and above) pins E<sub>F</sub> at E<sub>CNL</sub>, which reproduces a
pinned surface (for GaAs, E<sub>F</sub> pins about 0.7 to 0.8 eV below E<sub>c</sub>).</li>
</ul>
<p>The KPIs give the trapped charge, the fraction of a single level that is ionized, and the net surface charge (polarization + fixed +
states). If every state is ionized and the polarization charge is still not balanced, a warning says so: the density is too low to pin
the surface. The Newton iteration uses a backtracking line search only when surface states are on, because their charge is a steep
function of the surface potential.</p>
<h3>Quantum states: Schrödinger–Poisson (optional)</h3>
<p>The <b>Quantum (Schrödinger)</b> switch in the toolbar quantizes the carriers in <i>quantum regions</i>. Off (the default), every carrier is
classical, as in the rest of this help. On, inside each region the electrons and holes occupy the subbands of the 1D effective-mass
Schrödinger equation with BenDaniel–Duke boundary conditions (position-dependent mass m<sub>z</sub>, ψ and (1/m<sub>z</sub>)dψ/dx continuous),
</p>
<p style="text-align:center">−(ħ²/2) d/dx [ (1/m<sub>z</sub>) dψ/dx ] + V(x) ψ = E ψ,&nbsp;&nbsp; ψ = 0 at the two edges of the region,</p>
<p>and each subband holds a 2D electron (hole) gas,
n(x) = Σ<sub>i</sub> |ψ<sub>i</sub>(x)|² (m<sub>d</sub>kT/πħ²) ln(1 + e<sup>(E<sub>F</sub> − E<sub>i</sub>)/kT</sup>), where m<sub>d</sub> is the in-plane density-of-states mass of
the valley (times the number of equivalent valleys). Outside the regions the carriers stay classical. The potential V is the band edge from the
Poisson solution, so the two equations are solved together until neither changes (the predictor–corrector scheme of Trellakis et al.,
J. Appl. Phys. 81, 7880 (1997), typically 3–8 Schrödinger solves). The classical solution is the starting point.</p>
<p><b>Regions.</b> <i>Auto</i> puts a region around every heterointerface: each quantum well with half of each neighbouring barrier
(the walls sit at the barrier middles, so each well up to 50 nm wide has its own region), wells merged when the barrier is 5 nm or
thinner or when every layer is a well for one carrier (coupled wells, superlattices: minibands), and 30 nm into thick layers (a HEMT or
MOS channel). A well may be made of several layers, and a region runs through interfaces that only change the doping or change the
composition a little (band edges within 50 meV). A region that would stop less than 10 nm from the surface or the substrate is extended
to it. A homojunction has no region; choose <i>Region from–to</i> to set one by hand. Inside a region the mesh is refined to
0.2 nm so that heavy holes are resolved; a region longer than about 750 nm is too large for the eigensolver and stays classical (with a
warning). A free surface, a Schottky contact and an insulator are real walls (ψ = 0); an ohmic contact is open (carriers pass into the
metal), so it is treated like an artificial edge. At an edge that only bounds the region, the density is the average of
the subbands with ψ = 0 and with zero slope there: for a flat band the two standing-wave sets add up to the bulk density, so a region
ending in a doped layer joins the classical density outside without an artificial dip. Each region is solved 6 nm beyond such an
edge and only its own density is used, so carriers do not pile up against an artificial wall in a strong field; where two regions
meet, their densities are blended over 2 nm on each side of the cut. Subbands up to 25 kT above E<sub>F</sub>, and up to 25 kT above the region's lowest band edge,
are counted (so a well deep in a depletion region keeps all its bound states); the continuum above that cutoff is added classically
(Boltzmann), which keeps the density right in depleted barriers far from E<sub>F</sub>. At an edge where a region meets the classical
region outside, the two densities are blended over 2 nm on each side as well. A region next to one that holds carriers is quantized
too, so the tunnelling tails of bound states continue smoothly across the cut.</p>
<p><b>Valleys and masses.</b> Γ valleys and the nitrides are isotropic. For (001) cubic growth the X valleys split into the valley along
the growth direction (m<sub>z</sub> = m<sub>l</sub>; called Δ2 in Si and Ge) and the in-plane ones (m<sub>z</sub> = m<sub>t</sub>; Δ4), and the four L valleys have
m<sub>z</sub> = 3m<sub>l</sub>m<sub>t</sub>/(m<sub>t</sub> + 2m<sub>l</sub>). Heavy and light holes use their [001] masses 1/(γ<sub>1</sub> ∓ 2γ<sub>2</sub>). This is the single-band
effective-mass model: no valence-band mixing (k·p), no nonparabolicity, no exciton binding (about 10–30 meV in InGaN wells),
and by default the nitrides have one isotropic hole band (m<sub>h</sub>).</p>
<p><b>k·p nitride holes</b> (toolbar, with the Schrödinger solver). Wurtzite valence bands are strongly anisotropic and far from
parabolic: unstrained GaN's top band is 0.26 m<sub>0</sub> along m within its first 5 meV but ≈1.8 m<sub>0</sub> beyond, where it
anticrosses the next band. With this option the solver uses the three valence bands of the 6×6 Chuang–Chang k·p Hamiltonian with strain
(A<sub>1</sub>–A<sub>6</sub> from Vurgaftman and Meyer 2003, linear in composition; the small A<sub>7</sub> term is left out), ordered by
energy in each layer (named hh, lh and ch). Each gets its own offset and, along the growth direction, the chord mass ħ²k²/2ΔE at
ΔE = 25 meV, the scale of the holes' confinement and thermal energies; the in-plane DOS masses come from the same dispersion,
scaled together so that a wide region still recovers the classical hole density. The bands are still solved one at a time (no
mixing at interfaces); a full multiband k·p solve would be the next step.</p>
<p><b>What is shown.</b> On the band diagram each bound state is drawn at its energy with its probability density |ψ|² (electrons
upward, holes downward; the <i>Wavefunctions</i> box hides them all), the lowest two per well and band. Each state has its own entry in the
legend under the diagram: click it to hide or show that state, double-click to show it alone (double-click again for all; toggling never moves the axes). The ticks in the
<i>Plot</i> column of the states table, and its All / None / Electrons only / Holes only buttons, do the same. <i>Show all states</i> above the diagram brings every state back; the state legend is left out of PNG/SVG
downloads unless <i>State legend in PNG/SVG</i> is ticked. A well whose level lies above the far side of a thin, tilted barrier
(the carrier can tunnel out) is still shown, marked <i>quasi-bound</i>: its level is found with the barrier held at its peak. The <i>Quantum states</i> card lists
the states with their energy, sheet density and centroid, and for every type-I quantum well its lowest transition e1–h1 (energy,
wavelength and electron–hole overlap |⟨ψ<sub>e</sub>|ψ<sub>h</sub>⟩|², which sets the radiative rate). A state counts as bound when the potential,
not the edge of the region, holds it; quasi-bound states of a well in a strong field are included. The Sweep tab can plot the
transition energy, its wavelength and overlap, and the lowest electron level.</p>
<p><b>Checks</b> (in the test suite): infinite, finite (BenDaniel–Duke) and triangular (Airy) wells to better than 0.5 %; a flat
GaAs/Al<sub>0.3</sub>Ga<sub>0.7</sub>As well against the analytic levels; the Si(001) inversion layer (Δ2 below Δ4 by 30–90 meV, centroid
as in the Fang–Howard model); the AlGaN/GaN 2DEG (same sheet density as the classical result, peak moved 0.5–2 nm off the interface);
and the quantum-confined Stark shift in InGaN wells, red shift and smaller overlap from nonpolar to semipolar to c-plane.</p>
<h3>Depletion approximation overlay (teaching)</h3>
<p>The <b>Depletion approx.</b> switch draws the textbook result as dashed lines on every plot (bands, carriers, field, potential,
space charge), next to the full solution. It applies to the first pn junction in the stack (an n layer next to a p layer) or, if
there is none, to a Schottky top contact on a doped top layer. The model: inside the depletion region the dopants are fully ionized
and there are no free carriers (ρ = +qN<sub>D</sub> on the n side, −qN<sub>A</sub> on the p side); outside it the material is neutral; the
edges are abrupt. Charge neutrality N<sub>D</sub>x<sub>n</sub> = N<sub>A</sub>x<sub>p</sub> and the total band bending fix the widths,
W = √(2εV<sub>bi</sub>(1/N<sub>A</sub> + 1/N<sub>D</sub>)/q) for a homojunction (one-sided √(2εV<sub>bi</sub>/qN) for a Schottky
contact), and Poisson's equation is integrated with that box charge. V<sub>bi</sub> is taken from the full solution (the potential
difference between the two neutral regions; for a nondegenerate homojunction it equals kT ln(N<sub>A</sub>N<sub>D</sub>/n<sub>i</sub>²)),
so the comparison shows the effect of the depletion assumption alone. What to look for: the carrier tails that smooth the edges over a
few Debye lengths, majority carriers spilling into the depletion region (in a p⁺n junction the holes raise the peak field noticeably), and
the "−2kT/q" correction to the band bending that the box model leaves out. The dashed dopant profile (N<sub>D</sub>, −N<sub>A</sub>) is shown on
the space-charge plot.</p>
<h3>Parameter sweeps</h3>
<p>The <b>Sweep</b> tab varies one parameter of the design (temperature, gate voltage, Schottky barrier, polarization scale,
orientation θ, surface-state density or level, or any layer's thickness, composition, doping or sheet charge), solves the
equilibrium problem at each value, and plots a result against it: total or per-layer electron and hole sheet densities, E<sub>c</sub> − E<sub>F</sub>
at the surface, peak field, potential drop, and for a MOS gate the surface potential, the semiconductor charge Q<sub>s</sub> and the
capacitance. Each point is a full, independent solve; the previous point's potential is only used as the starting guess.</p>
<p><b>C–V:</b> with a metal gate, C = −dQ<sub>s</sub>/dV<sub>G</sub> is taken by centred differences on the sweep grid. Because the whole
structure is in equilibrium, minority carriers follow the gate: this is the <i>low-frequency</i> (quasi-static) C–V curve, which returns to
C<sub>ox</sub> in inversion. The high-frequency curve, where the inversion charge cannot follow, needs the bias solver (step 3).
Use enough points: the capacitance is a derivative, so a coarse grid smooths sharp features.</p>
<p>Click a point on the sweep plot to put that value into the design and see its band diagram.</p>
<h3>Bias and current: drift-diffusion (Bias tab)</h3>
<p>The <b>Bias (I–V)</b> tab applies a voltage V to the top contact (the bottom contact is ground) and solves, at each voltage,
Poisson's equation together with the electron and hole continuity equations. Each carrier has its own quasi-Fermi level
(E<sub>Fn</sub>, E<sub>Fp</sub>); the densities follow from them with the same Fermi–Dirac statistics and dopant ionization as in equilibrium
(donors against E<sub>Fn</sub>, acceptors against E<sub>Fp</sub>), so at V = 0 the equilibrium solution is reproduced exactly.</p>
<ul>
<li><b>Currents:</b> J<sub>n</sub> = μ<sub>n</sub> n ∇E<sub>Fn</sub>, J<sub>p</sub> = μ<sub>p</sub> p ∇E<sub>Fp</sub>, discretized with the
Scharfetter–Gummel scheme generalized to Fermi statistics and position-dependent band edges (effective potentials), which stays
exact for exponential carrier profiles and keeps the current constant across a cell.</li>
<li><b>Recombination:</b> R = (np − n<sub>i</sub>²)-type rate written as np(1 − e<sup>−(E<sub>Fn</sub>−E<sub>Fp</sub>)/kT</sup>) ×
[1/(τ<sub>p</sub>(n+n<sub>i</sub>) + τ<sub>n</sub>(p+n<sub>i</sub>)) + B + C(n+p)]: SRH through a midgap level, radiative and Auger.
The I–V plot can show each part as q∫R dx.</li>
<li><b>Contacts:</b> ohmic and Schottky contacts fix the electrostatic potential (equilibrium value + V) and both quasi-Fermi
levels (−V at the top, 0 at the bottom); this is infinite surface recombination velocity. Free surfaces, gates and insulators are not
supported under bias yet.</li>
<li><b>Solution:</b> one Newton iteration on all three unknowns per cell (analytic Jacobian, block-tridiagonal solve), with the
voltage stepped by at most 50 mV from the previous converged point.</li>
<li><b>Parameters:</b> mobilities, lifetimes and B, C come from the layer material (typical room-temperature values; mobilities of
alloys combined harmonically, the rest log-linearly in composition) and can be changed per layer in the layer editor under
<i>Transport</i>. Mobilities are constant (no doping or field dependence yet). The nitride SRH lifetime is 100 ns, the value
Y.-R. Wu's group uses for blue InGaN LEDs (Ho et al., Phys. Rev. Applied 17, 014033, 2022); with 10 ns, SRH in the first
well takes almost all the current and the c-plane LED passes 300–500× less current near 3.4 V.</li>
<li><b>Check:</b> a GaAs pn diode reproduces the Shockley diffusion current plus the Sah–Noyce–Shockley depletion recombination
current within 0.4–6 % from 0.2 to 1.0 V (ideality factor 2 → 1).</li>
<li><b>Thermionic emission</b> (switch <i>Thermionic emission</i>, off by default): at each abrupt band offset the face current of
each conduction valley (and of the holes) is the net Richardson flux over the step, q·v·N·[F<sub>1/2</sub>(η<sub>1</sub>) −
F<sub>1/2</sub>(η<sub>0</sub>)], with v = (kT/2πm)<sup>½</sup>, both sides referred to the higher band edge, and the smaller
of the two masses (a valley couples only to the same valley). On a fine mesh plain drift-diffusion treats a step as a
steep, very conductive ramp and lets too much current over it: for n⁺GaAs / 5 nm Al<sub>0.4</sub>GaAs / n⁺GaAs it gives
2.6× the full quantum current.</li>
<li><b>Tunneling</b> (switch <i>Tunneling</i>, off by default): at each energy, carriers tunnel through every barrier up to
15 nm thick, with the WKB transmission exp(−2∫κdx) times, at an abrupt interface, the matching factor
4kκ′/(k²+κ′²) (BenDaniel–Duke, k/m and κ/m), and the Tsu–Esaki supply function of the quasi-Fermi levels at the two
classical turning points. The current is added to drift-diffusion (thermionic emission handles energies above the barrier).
Checks: rectangular barriers within 2 % of the exact transfer-matrix current, triangular (field-tilted) barriers within
2–9 %, and the GaAs/AlGaAs barrier above within 10 % of the full quantum current with both switches on. Only intraband
tunneling (electrons through conduction-band barriers, holes through valence-band barriers); band-to-band tunneling
is the next switch.</li>
<li><b>Band-to-band tunneling</b> (Bias tab switch <i>Band-to-band</i>): electrons tunnel through the gap between the valence
band on one side and the conduction band on the other. For each energy E (kT/4 grid) a path runs from a cell whose valence band
holds states at E to a cell whose conduction band does, through cells where Ev &lt; E &lt; Ec. The decay constant is the imaginary
branch of the two-band (Kane) dispersion, κ² = (4m<sub>r</sub>/ħ²)(E<sub>c</sub> − E)(E − E<sub>v</sub>)/E<sub>g</sub>, with
m<sub>r</sub> the reduced mass of the Γ conduction band and the light hole (a single nitride hole band: m<sub>r</sub> = m<sub>e</sub>/2).
Transverse momentum k is conserved, κ² → κ² + k², so T(E,k) = T₀ e<sup>−k²L</sup>, T₀ = e<sup>−2∫κ</sup>, L = ∫dx/κ, and summing k
up to the states that exist at E in both bands gives the current per energy (q/4π²ħ) T₀ (1 − e<sup>−k²<sub>max</sub>L</sup>)/L
[f(E; E<sub>Fp</sub>) − f(E; E<sub>Fn</sub>)], an electron generated at the conduction-band end and a hole at the valence-band end.
When the filled and empty states stop overlapping, k<sub>max</sub> → 0 and the current vanishes: the Esaki peak and the negative
differential resistance after it. Band pockets on a path (a well whose band just crosses E) fade in as path ends over 3 kT, so
no path appears or vanishes with a jump. Direct gap only (phonon-assisted tunneling in Si/Ge is not included); no trap-assisted
(excess) valley current. Checks: GaAs p⁺⁺ 10²⁰/n⁺⁺ 5×10¹⁹ Esaki diode peak 8.5 kA/cm² at 0.1 V, valley near 0.5 V (measured GaAs
tunnel diodes of this doping peak at 10³–10⁴ A/cm²); the N-polar GaN/In<sub>0.33</sub>GaN/GaN junction of Krishnamoorthy et al.
(APL 97, 203502, 2010) 2.1 kA/cm² at −1 V against 118 A/cm² measured, whose contacts and series resistance are not modelled. With
thermionic emission and tunneling along every path also on, a GaN tunnel junction can stall above ~1 kA/cm²; tunneling at interfaces
then works.</li>
<li><b>Interface tunneling</b> (Tunneling menu: <i>at interfaces (fast)</i>): the local thermionic-field-emission model
used by commercial device simulators (K. Yang, J. R. East and G. I. Haddad, Solid-State Electron. 36, 321, 1993). At each
heterointerface the thermionic flux is multiplied by 1 + δ, δ = (1/kT)∫exp((E<sub>top</sub>−E)/kT) T(E) dE from the
emitting side's band edge to the barrier top, with the plain WKB transmission T through the actual potential next to the
interface (up to 30 nm). It turns thermionic emission on at the interfaces. Being local, it converges in a few Newton steps:
the LED examples sweep 0–4 V in 5–30 s instead of up to many minutes. Against the full model on the LED examples it gives
the same current for the m-plane LED (within 9 %) and 0.24–0.65× for the c-plane and semipolar LEDs. Against the exact
quantum current: 5–10 nm AlGaAs barriers 1.7–2.2×; it misses tunneling through a whole thin barrier (0.03× for 3 nm
Al<sub>0.2</sub>GaN in GaN), so the app warns for barriers under 5 nm, where the full model should be used.</li>
<li><b>Contact and series resistance</b> (Bias tab: ρ<sub>c</sub> top and bottom in Ω·cm², series R<sub>s</sub> in Ω with device area A in cm², blank = 0; A defaults to 10⁻³ cm²): the ideal contacts
of the 1D model add no resistance, and the doped layers are only a few hundred nm thick, so past flat band the current rises almost without
limit (an m-plane LED passes 10³–10⁴ A/cm² at 3.25–3.5 V) and the extra voltage tilts the active region beyond flat band. In a real device
the p-contact, current spreading and the lateral path through the n-layer take that voltage. With R = ρ<sub>c,top</sub> + ρ<sub>c,bottom</sub>
+ R<sub>s</sub>A (Ω·cm²), each applied voltage V is split as V = V<sub>d</sub> + J R: the device voltage V<sub>d</sub> is found by a safeguarded
Newton–secant iteration on the monotonic V<sub>d</sub> + J(V<sub>d</sub>) R − V, each trial a full device solve. The I–V is plotted against V,
and the band diagram is the device at V<sub>d</sub> (labelled “device … V”). Typical values: p-GaN contacts 10⁻⁴–10⁻³ Ω·cm²,
n-contacts about 10⁻⁵ Ω·cm²; R<sub>s</sub> covers spreading and lead resistance of a device of area A (e.g. 5 Ω on 10⁻³ cm²).</li>
<li><b>Nitride LEDs:</b> with thermionic emission the polarization spikes at each well/barrier interface hold back electrons
and holes (about 0.1–0.3 eV of quasi-Fermi-level drop each). The c-plane LED example at 3.4 / 3.6 V passes 0.6 / 10 A/cm²
with drift-diffusion only, 2×10⁻⁵ / 7×10⁻⁴ with thermionic emission only, and 0.11 / 1.3 with both switches. Drift-diffusion
alone agrees with Wu's 1D-DDCC within a factor of 2. Tunneling through the thin spike tips helps (it is counted for any
barrier height above the lower side of the barrier, so polarization-tilted barriers are not dropped), but a 1D model with full polarization keeps a high turn-on voltage, as
2D simulations without V-pits also find for green LEDs (Ho et al., Phys. Rev. Applied 17, 014033, 2022); in real devices
V-pits and indium fluctuations open lower-voltage paths (planned).</li>
<li><b>Solver:</b> each voltage is reached in steps of at most 50 mV, halved on failure. With tunneling, each solve
first freezes the tunneling paths (which energies tunnel through which barriers, their turning points and
transmissions) and updates them between Newton passes, half-way per pass after the third, which converges where paths
that follow every iterate made Newton cycle. Where the I–V curve folds (in nitride LEDs the injected carriers screen the
polarization fields and the current runs away at a nearly fixed voltage, typically above 10³ A/cm² with no series
resistance in the model), the curve is followed by stepping the current instead of the voltage. With both barrier
switches and full tunneling, each solve starts from the interface model's solution at the same voltage when the previous
state is not close enough, and the solver that worked at the last voltage is tried first; the result is still the full
model's, to its own convergence test (semipolar LED: 3.0→3.25 V in 3–7 s instead of 155 s). At an abrupt interface the
matching factor and the turning-point cell now change continuously as the carrier's kinetic energy in the outside cell
goes to zero (they jumped before, which kept Newton from settling). Known limits: the
InAs/GaSb superlattice example stops near 0 V in some modes, and the semipolar LED with both barrier switches and full
tunneling is slow above a few hundred A/cm² (interface tunneling is fast there).</li>
<li><b>Other limitations:</b> quantum states (Schrödinger) are not recomputed under bias; mobilities are constant; no
series or contact resistance.</li>
</ul>
<h3>Fixed sheet charges</h3>
<p>Each layer can carry a fixed sheet charge on its top face (in q·cm⁻²), for oxide fixed charge Q<sub>f</sub>, interface donors on
AlGaN, or a delta-doped plane. It adds to any polarization charge on that interface.</p>
<h3>Strain</h3>
<p>Every layer is pseudomorphic (coherently strained) to the substrate's in-plane lattice unless it is marked relaxed, or it is a
different crystal type from the substrate.</p>
<ul>
<li><b>Zinc blende, (001):</b> ε<sub>xx</sub> = (a<sub>sub</sub> − a)/a, ε<sub>zz</sub> = −2C<sub>12</sub>/C<sub>11</sub> ε<sub>xx</sub>.
Band shifts from the deformation potentials of Vurgaftman et al. (2001): ΔE<sub>c</sub> = a<sub>c</sub> tr(ε),
ΔE<sub>hh,lh</sub> = a<sub>v</sub> tr(ε) ∓ b(ε<sub>zz</sub> − ε<sub>xx</sub>). The same a<sub>c</sub> is applied to the X and L valleys
(an approximation).</li>
<li><b>Si, Ge and SiGe, (001)</b> (toolbar switch <i>Si/Ge strain</i>, on by default; shown when a group-IV layer is mismatched to
the substrate). A SiGe substrate stands for a relaxed virtual substrate (graded buffer). Same ε<sub>xx</sub>, ε<sub>zz</sub> with
C<sub>11</sub>, C<sub>12</sub> interpolated linearly (Si 165.8/63.9 GPa, Ge 128.5/48.3 GPa). Band shifts follow C. G. Van de Walle,
Phys. Rev. B 39, 1871 (1989), with δE = 2b(ε<sub>zz</sub> − ε<sub>xx</sub>):
heavy hole a<sub>v</sub>tr(ε) − δE/2; light hole a<sub>v</sub>tr(ε) − Δ<sub>0</sub>/2 + δE/4 + ½√(Δ<sub>0</sub>² + Δ<sub>0</sub>δE + 9δE²/4)
(the spin-orbit coupling matters because Δ<sub>0</sub> of Si is only 44 meV); the six Δ (X) valleys split into Δ2 (the two along the
growth axis), shifted by (Ξ<sub>d</sub> + Ξ<sub>u</sub>/3)tr(ε) + ⅔Ξ<sub>u</sub>(ε<sub>zz</sub> − ε<sub>xx</sub>), and Δ4, shifted by
(Ξ<sub>d</sub> + Ξ<sub>u</sub>/3)tr(ε) − ⅓Ξ<sub>u</sub>(ε<sub>zz</sub> − ε<sub>xx</sub>); L and Γ shift hydrostatically only.
Parameters (eV), Si / Ge: a<sub>v</sub> 2.46 / 1.24, b −2.35 / −2.86, Ξ<sub>d</sub> + Ξ<sub>u</sub>/3 (Δ) 4.18 / 2.55, Ξ<sub>u</sub>(Δ)
9.16 / 9.42, Ξ<sub>d</sub> + Ξ<sub>u</sub>/3 (L) −0.66 / −1.54, Δ<sub>0</sub> 0.044 / 0.29; Γ uses a gap deformation potential of −9.1 eV.
Valley and hole masses are not changed by strain (the DOS of each split group is kept), so strain-enhanced mobility and the
strain-induced change of the hole masses are not included. The relaxed Ge valence band sits 0.60 eV above Si's (model-solid value; this puts the Ge electron affinity at 3.9 eV, a
little below the measured 4.0 to 4.13 eV). Results: compressive Si<sub>0.7</sub>Ge<sub>0.3</sub> on Si gives ΔE<sub>v</sub> ≈ 0.20 eV with
Δ4 lowest; strained Ge on Si gives ΔE<sub>v</sub> = 0.74 eV (People and Bean); tensile Si on relaxed Si<sub>0.7</sub>Ge<sub>0.3</sub> gives
ΔE<sub>c</sub> = 0.17 eV and ΔE<sub>v</sub> = 0.05 eV (Δ2 lowest), matching recent hybrid-functional results (0.170 and 0.058 eV).</li>
<li><b>Wurtzite, any orientation:</b> following Romanov et al., J. Appl. Phys. 100, 023522 (2006), the in-plane strain components
equal the misfit with the template and the three out-of-plane components relax so that the free surface carries no traction. This gives
the full strain tensor, including the shear strain of semipolar layers.</li>
<li><b>Wurtzite band-edge shifts</b> (toolbar <i>Strain shifts</i>, on by default): ΔE<sub>c</sub> = a<sub>cz</sub>ε<sub>zz</sub> + a<sub>ct</sub>(ε<sub>xx</sub>+ε<sub>yy</sub>)
with a<sub>cz</sub> = a<sub>1</sub>+D<sub>1</sub>, a<sub>ct</sub> = a<sub>2</sub>+D<sub>2</sub>; the valence-band edges are the eigenvalues of the 6×6 strain Hamiltonian of
Chuang and Chang, PRB 54, 2491 (1996), at k = 0 with crystal-field and spin-orbit splitting, using the full strain tensor (so semipolar shear is included).
Deformation potentials and splittings from Vurgaftman and Meyer, J. Appl. Phys. 94, 3675 (2003), interpolated linearly in alloys. The menu beside it chooses the strain parameter set: <i>VM2003</i> (default, as above, InGaN bowing 1.4 eV);
<i>VM2003, hydrostatic CB</i>, one conduction-band deformation potential a<sub>c</sub> = (a<sub>cz</sub>+2a<sub>ct</sub>)/3 times the volume change
(ε<sub>xx</sub>+ε<sub>yy</sub>+ε<sub>zz</sub>), so the conduction-band shift no longer depends on the growth plane; or <i>Yan 2014</i>, the hybrid-functional
(HSE) deformation potentials of Yan, Rinke, Janotti, Scheffler and Van de Walle, PRB 90, 125118 (2014), Table III, with InN's own values
(VM2003 reuses GaN's for InN), together with the InGaN bowing of 2.0 eV that the same paper fits to measured gaps after removing its strain shifts.
That paper gives only the band-gap combinations a<sub>cz</sub>−D<sub>1</sub>, a<sub>ct</sub>−D<sub>2</sub>; VM2003's D<sub>1</sub>, D<sub>2</sub> divide the shift between
the bands (this does not change the gap). With VM2003, strained In<sub>0.23</sub>GaN on GaN is 80 meV wider on m-plane than on c-plane; hydrostatic, about 20 meV.
Benchmarks (3 nm In<sub>0.23</sub>GaN well of Feezell et al., JDT 2013, SiLENSe; c-plane MQW photoluminescence, Nanoscale Res. Lett. 11, 517 (2016)):
VM2003 fits c-plane and leaves e1–hh1 7–8 nm short of PL; Yan 2014 matches PL within 1 nm and the non-c planes of the 2013 well within 4 nm, with c-plane 11 nm long;
hydrostatic reproduces the 2013 spacing between planes, all about 13 nm short.
<i>Chuang–Chang CB</i> uses one conduction-band deformation potential a<sub>c</sub> = a<sub>cz</sub> = a<sub>ct</sub> = −4.08 eV for every binary
(Chuang and Chang, PRB 54, 2491 (1996), Table III, a<sub>c</sub> = a/2 for GaN) with VM2003's valence band, gaps and bowing. It reproduces the
SiLENSe-simulated 2013 well on all four planes within 4 nm (c-plane 462.3, (20-21) 459.6, (20-2-1) 449.2, m-plane 448.6 nm against
465.1 / 457.2 / 452.8 / 452.5), so it is the choice for comparing with SiLENSe results of that era.</li>
</ul>
<h3>Polarization (III-nitrides)</h3>
<p>The growth direction makes an angle θ with [0001]: θ = 0° is Ga-polar c-plane, 180° is N-polar, 90° is nonpolar (m- or a-plane),
and the semipolar planes lie in between. For a plane (h k −h−k l), tan θ = 2(c/a)√(h² + hk + k²) / (√3 |l|).
The polarization vector is the spontaneous part P<sub>sp</sub> along [0001] plus the piezoelectric part
P<sub>1</sub> = 2e<sub>15</sub>ε<sub>13</sub>, P<sub>2</sub> = 2e<sub>15</sub>ε<sub>23</sub>,
P<sub>3</sub> = e<sub>31</sub>(ε<sub>11</sub> + ε<sub>22</sub>) + e<sub>33</sub>ε<sub>33</sub>. Its component along the growth
normal, P<sub>n</sub>, enters the Poisson equation: at an interface the bound sheet charge is σ = P<sub>n</sub>(layer below) − P<sub>n</sub>(layer above),
and inside a graded layer it becomes a bulk charge −dP/dx. The <i>Pol.</i> setting scales all polarization charges, as is common when
comparing with experiment (screening by defects or surface states, uncertain constants). For InGaN on GaN the discontinuity changes sign
near θ ≈ 38–39° with the Romanov constants. Romanov et al. (2006) report ≈45° because their Eq. 14 multiplies the Voigt e<sub>15</sub> by the
tensor shear strain ε<sub>13</sub> instead of the engineering strain 2ε<sub>13</sub> (their own appendix uses the factor 2 for the elastic constants);
with that factor removed this code reproduces their ≈45°. The same inconsistency was pointed out by Piprek and co-workers (NUSOD 2015), and Karpov (SiLENSe) agreed
that the factor 2 belongs there. The toolbar selector next to the polarization set switches between <b>Shear 2e<sub>15</sub> (textbook)</b>, the default, and
<b>Shear e<sub>15</sub> (Romanov 2006 error: omits factor 2)</b>, which is physically wrong and is offered only to reproduce papers that used Romanov's Eq. 14 as printed (for example Fig. 2 of Feezell et al., JDT 9, 190 (2013)).
The option changes only tilted (semipolar) layers.</p>

<h2>Materials and sources</h2>
<table class="t"><thead><tr><th>Materials</th><th>Parameters</th><th>Source</th></tr></thead><tbody>
<tr><td>GaAs, AlAs, InAs, InP, GaP, AlP and their ternaries</td><td>Γ/X/L gaps (Varshni), bowing, valence-band offsets, masses, Luttinger parameters, C<sub>11</sub>, C<sub>12</sub>, deformation potentials</td><td>Vurgaftman, Meyer and Ram-Mohan, J. Appl. Phys. 89, 5815 (2001)</td></tr>
<tr><td>In<sub>1−x</sub>Ga<sub>x</sub>As<sub>y</sub>P<sub>1−y</sub>, Al<sub>x</sub>Ga<sub>y</sub>In<sub>1−x−y</sub>As</td><td>Interpolated from the ternaries with the quaternary formulas of the same paper</td><td>ditto</td></tr>
<tr><td>GaN, AlN, InN, AlGaN, InGaN, AlInN, AlInGaN</td><td>Gaps (Varshni) and bowing 0.8 / 1.4 / 2.5 eV</td><td>Vurgaftman and Meyer, J. Appl. Phys. 94, 3675 (2003)</td></tr>
<tr><td></td><td>Lattice, elastic, piezoelectric constants; P<sub>sp</sub></td><td>Romanov et al. (2006), with P<sub>sp</sub> from Bernardini, Fiorentini and Vanderbilt, PRB 56, R10024 (1997)</td></tr>
<tr><td></td><td>Polarization constants (toolbar selector next to <i>Pol.</i>): <b>Romanov 2006</b> (the default; it was also the default before v0.2.17; e<sub>31</sub>, e<sub>33</sub>, e<sub>15</sub> from Romanov et al., P<sub>sp</sub> from Bernardini et al. 1997, linear in alloys);
<b>Prodhomme 2013</b> (proper first-order coefficients and P<sub>sp</sub> from LDA, with composition bowing of e<sub>15</sub>, e<sub>31</sub>, e<sub>33</sub>; second-order strain terms not included; the most complete set for semipolar work);
<b>Ambacher 2021</b> (e<sub>31</sub>, e<sub>33</sub> and bowed P<sub>sp</sub> for AlGaN and InAlN; InGaN linear between its end points; e<sub>15</sub> taken from Prodhomme 2013);
<b>Dreyer 2016</b> (Van de Walle group, hybrid-functional HSE: spontaneous polarization referred to the layered hexagonal structure and paired with the improper e<sub>31</sub> = e<sub>31</sub><sup>proper</sup> − P<sub>sp</sub>, their Eqs. 16 and 18; alloys linear; elastic constants of Vurgaftman and Meyer 2003. Their P<sub>sp</sub> belong to the HSE lattice constants, so each is first carried to the experimental lattice with the same equation, and all are shifted by one constant that puts GaN at −0.035 C/m², which leaves interface charges unchanged. e<sub>15</sub> is not given there; Prodhomme 2013 values are used, so tilted growth with this set is approximate);
<b>Auto</b> (Dreyer 2016 for c-plane, Prodhomme 2013 for any tilted orientation; the default from v0.2.17 to v0.3.10, replaced after the December 2026 benchmarks, where it gave the strongest fields: AlGaN/GaN 2DEG 26% above Heikman 2003, InGaN MQW e1–hh1 longer than PL);
<b>Karpov 2007</b> (for comparison with SiLENSe 2.0, whose set this is: its own a, C<sub>ij</sub>, e<sub>ij</sub> and P<sub>sp</sub>, all linear in composition, with Λ = e<sub>31</sub> − e<sub>33</sub>C<sub>13</sub>/C<sub>33</sub> linear so that c-plane piezo charge follows Vegard's law; c from the default table)</td>
<td>Ambacher et al., J. Phys.: Condens. Matter 14, 3399 (2002); Prodhomme, Beya-Wakata and Bester, PRB 88, 121304(R) (2013); Ambacher et al., J. Appl. Phys. 129, 204501 (2021); Karpov, ch. 14 in Piprek (ed.), Nitride Semiconductor Devices (Wiley-VCH, 2007), Table 14.1; Dreyer, Janotti, Van de Walle and Vanderbilt, Phys. Rev. X 6, 021038 (2016), Tables I, II, S2</td></tr>
<tr><td></td><td>Nitride band offsets only (toolbar <i>Offsets</i>, shown for wurtzite designs): ΔE<sub>c</sub> : ΔE<sub>v</sub> = 70 : 30 (default), or absolute valence-band energies GaN −2.64, AlN −3.44, InN −2.34 eV interpolated linearly (InN/GaN ≈ 89 : 11, AlN/GaN ≈ 71 : 29)</td><td>common practice; Vurgaftman and Meyer, J. Appl. Phys. 94, 3675 (2003), Table II</td></tr>
<tr><td>All zinc-blende III-Vs</td><td>Band offsets are not a fixed ratio: each material has its own valence-band energy (VBO, with bowing), so the split follows from the pair, e.g. Al<sub>0.3</sub>GaAs/GaAs ≈ 62 : 38, InP/In<sub>0.53</sub>GaAs ≈ 40 : 60, In<sub>0.52</sub>AlAs/In<sub>0.53</sub>GaAs ≈ 72 : 28 (ΔE<sub>c</sub> : ΔE<sub>v</sub>, unstrained). InGaAsP/InP comes out near 50 : 50, against the 40 : 60 often used in laser design.
<br>In-containing arsenides (toolbar <i>InGaAs offsets</i>): VM2001 bow the InGaAs valence band (−0.38 eV), which reproduces lattice-matched In<sub>0.53</sub>GaAs/InP (≈ 44 : 56) but gives strained In<sub>0.2</sub>GaAs/GaAs only ≈ 38 : 62, against the measured 60–65 : 40–35.
The model-solid treatment (average valence band linear in composition, deformation potentials added, as in Van de Walle 1989 and Coldren and Corzine) gives ≈ 65 : 35 there.
<i>Auto</i> (default) uses the linear treatment on GaAs, AlGaAs and AlAs substrates and the VM2001 bowing otherwise.</td><td>Vurgaftman, Meyer and Ram-Mohan (2001); C. G. Van de Walle, PRB 39, 1871 (1989); Coldren and Corzine, Diode Lasers and Photonic Integrated Circuits</td></tr>
<tr><td>GaSb, AlSb, InSb, InGaSb, AlGaSb, AlInSb, InAsSb, GaAsSb, AlAsSb, AlGaAsSb, InGaAsSb</td><td>As for the other III-Vs</td><td>Vurgaftman, Meyer and Ram-Mohan (2001)</td></tr>
<tr><td>Si, Ge, Si<sub>1−x</sub>Ge<sub>x</sub></td><td>X, L and Γ valleys (Varshni), DOS masses; electron affinities 4.05 and 4.0 eV; SiGe interpolated linearly
(X → L crossover near x = 0.85), unstrained</td><td>Thurmond, J. Electrochem. Soc. 122, 1133 (1975); Green, J. Appl. Phys. 67, 2944 (1990); Weber and Alonso, PRB 40, 5683 (1989)</td></tr>
<tr><td>SiO₂, Si₃N₄, Al₂O₃, HfO₂, ZrO₂</td><td>Band gap, electron affinity, static dielectric constant</td><td>Robertson, J. Vac. Sci. Technol. B 18, 1785 (2000); Eur. Phys. J. Appl. Phys. 28, 265 (2004)</td></tr>
<tr><td>Gate metals</td><td>Work functions</td><td>Michaelson, J. Appl. Phys. 48, 4729 (1977), typical values</td></tr>
</tbody></table>
<p>All materials share one absolute energy scale whose zero is the vacuum level (fixed by the GaAs electron affinity, 4.07 eV, on the
Vurgaftman valence-band-offset scale), so any combination of materials, metals and oxides lines up. The III-nitrides are placed on it
with χ(GaN) = 4.1 eV. Alloy parameters other than the gaps and offsets are interpolated linearly (Vegard's law). The <i>Materials</i> tab plots the band edges
versus composition.</p>

<h2>Known limitations (version 0.3)</h2>
<ul>
<li>Bias: thermionic emission, tunneling and band-to-band tunneling are optional; band-to-band is direct-gap only with no trap-assisted valley current; constant mobilities, no quantum states under bias, no MOS gates.</li>
<li>Carriers are classical unless the Quantum switch is on; with it, quantization uses the single-band effective-mass model
(no k·p valence-band mixing, no nonparabolicity, no excitons).</li>
<li>Nitrides: one valence band with an effective DOS mass; its edge is the top of the three strained valence bands (heavy, light or crystal-field hole, whichever is highest).</li>
<li>Zinc blende and Si/Ge are (001) only.</li>
<li>Deep levels and bulk traps are not included; no band-gap narrowing at heavy doping.</li>
</ul>

<h2>Relation to SiLENSe</h2>
<p>The inputs follow the same idea as SiLENSe (layer-by-layer structure, alloy composition and grading, doping with ionization energy,
polar/semipolar/nonpolar orientation with a polarization scale) and the outputs are the same kind of band, carrier and field profiles.
The numbers are not calibrated against SiLENSe, whose material database and models differ in detail.</p>
`;
