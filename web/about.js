/* Help & Theory tab (static HTML). */
window.ABOUT_HTML = String.raw`
<h2>GAMMA-Band: what it does</h2>
<p>GAMMA-Band computes 1D energy-band diagrams of semiconductor layer stacks: heterostructures, pn and pin junctions,
quantum wells, HEMTs and tunnel junctions, in Si, GaAs- and InP-based III-V alloys and the III-nitrides. For
III-nitrides it handles polar, semipolar and nonpolar growth orientations with adjustable polarization.
Everything runs in your browser: the physics engine is Python (numpy) running in Pyodide.</p>
<p><b>This is version ${"0.1"}, step 1 of the plan:</b> the self-consistent Poisson solution at thermal equilibrium
(no applied bias). Coming next: Schrödinger–Poisson for quantum wells, then drift-diffusion under bias with
recombination, thermionic emission and tunneling.</p>

<h2>How to use it</h2>
<ul>
<li><b>Stack.</b> Layers are listed from the top surface down to the substrate. Use <i>＋ Group</i> for repeated
blocks such as quantum wells: change the × number to set the repeats. ⇥ and ⇤ move a layer into or out of a group.</li>
<li><b>Layer properties.</b> Material, composition (slider), thickness, doping and an optional linear composition
grade. The dopant ionization energy defaults to a typical value for the material (shown in the box) and can be overridden.
Tick <i>Fully relaxed</i> for a layer that is not strained to the substrate.</li>
<li><b>Top bar.</b> Temperature; the substrate, which sets the in-plane lattice constant every coherent layer is strained to;
the growth orientation (wurtzite only); a polarization scale (100 % = full theoretical charge); and the boundary conditions.</li>
<li><b>Auto</b> re-solves after every change. Ctrl+Enter solves, Ctrl+Z / Ctrl+Y undo and redo.</li>
<li><b>Plots.</b> Drag to zoom, double-click to reset, or type a depth range in <i>Zoom</i> (saved with the design).
The camera icon on the plot saves a PNG. <i>File ▸ Export CSV</i> writes the data.</li>
<li><b>Files.</b> Designs are saved as <code>.band.json</code>. The current design is also kept in your browser between visits.</li>
</ul>

<h2>Physics</h2>
<h3>Poisson equation</h3>
<p>Position x is the depth below the top surface; growth runs toward the surface (−x). With the Fermi level fixed at E<sub>F</sub> = 0
(thermal equilibrium), the electrostatic potential φ(x) satisfies</p>
<span class="eq">d/dx( ε dφ/dx ) = −q ( p − n + N<sub>D</sub><sup>+</sup> − N<sub>A</sub><sup>−</sup> ) + dP/dx</span>
<p>and every band edge is E(x) = E<sub>0</sub>(x) − qφ(x), where E<sub>0</sub> is the strained band edge of the local material on
an absolute (vacuum-like) scale. The equation is discretized by finite volumes on a mesh that is 0.1 nm fine at every interface
and coarsens inside thick layers; each heterointerface falls on a cell face. It is solved by Newton iteration from local charge neutrality.</p>
<h3>Carriers and dopants</h3>
<ul>
<li>Fermi–Dirac statistics with parabolic bands: n = Σ N<sub>c,i</sub> F<sub>1/2</sub>((E<sub>F</sub> − E<sub>c,i</sub>)/kT), summed over
the Γ, X and L valleys for zinc-blende materials (so indirect AlGaAs is handled), and over heavy and light holes.
F<sub>1/2</sub> uses the Bednarczyk approximation (error &lt; 0.4 %).</li>
<li>Incomplete ionization: N<sub>D</sub><sup>+</sup> = N<sub>D</sub> / (1 + 2 exp((E<sub>F</sub> − E<sub>D</sub>)/kT)),
N<sub>A</sub><sup>−</sup> = N<sub>A</sub> / (1 + 4 exp((E<sub>A</sub> − E<sub>F</sub>)/kT)). Defaults: Mg in GaN 170 meV (rising
linearly to 510 meV in AlN), Si in GaN 15 meV, shallow donors and acceptors in III-Vs 6 and 30 meV, P and B in Si 45 meV.</li>
</ul>
<h3>Boundary conditions</h3>
<ul>
<li><b>Ohmic:</b> the potential at the contact is the value that makes the adjacent material charge neutral.</li>
<li><b>Schottky / pinned:</b> the conduction-band edge at the surface sits Φ<sub>B</sub> above E<sub>F</sub> (a metal gate or a
surface Fermi level pinned by surface states).</li>
<li><b>Free surface:</b> zero field outside the stack. The polarization bound charge at the surface is then included, which usually
gives very large fields: real surfaces are pinned, so use this option with care.</li>
</ul>
<h3>Strain</h3>
<p>Every layer is pseudomorphic (coherently strained) to the substrate's in-plane lattice unless it is marked relaxed, or it is a
different crystal type from the substrate.</p>
<ul>
<li><b>Zinc blende, (001):</b> ε<sub>xx</sub> = (a<sub>sub</sub> − a)/a, ε<sub>zz</sub> = −2C<sub>12</sub>/C<sub>11</sub> ε<sub>xx</sub>.
Band shifts from the deformation potentials of Vurgaftman et al. (2001): ΔE<sub>c</sub> = a<sub>c</sub> tr(ε),
ΔE<sub>hh,lh</sub> = a<sub>v</sub> tr(ε) ∓ b(ε<sub>zz</sub> − ε<sub>xx</sub>). The same a<sub>c</sub> is applied to the X and L valleys
(an approximation).</li>
<li><b>Wurtzite, any orientation:</b> following Romanov et al., J. Appl. Phys. 100, 023522 (2006), the in-plane strain components
equal the misfit with the template and the three out-of-plane components relax so that the free surface carries no traction. This gives
the full strain tensor, including the shear strain of semipolar layers.</li>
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
near θ ≈ 45°, as in Romanov et al.</p>

<h2>Materials and sources</h2>
<table class="t"><thead><tr><th>Materials</th><th>Parameters</th><th>Source</th></tr></thead><tbody>
<tr><td>GaAs, AlAs, InAs, InP, GaP, AlP and their ternaries</td><td>Γ/X/L gaps (Varshni), bowing, valence-band offsets, masses, Luttinger parameters, C<sub>11</sub>, C<sub>12</sub>, deformation potentials</td><td>Vurgaftman, Meyer and Ram-Mohan, J. Appl. Phys. 89, 5815 (2001)</td></tr>
<tr><td>In<sub>1−x</sub>Ga<sub>x</sub>As<sub>y</sub>P<sub>1−y</sub>, Al<sub>x</sub>Ga<sub>y</sub>In<sub>1−x−y</sub>As</td><td>Interpolated from the ternaries with the quaternary formulas of the same paper</td><td>ditto</td></tr>
<tr><td>GaN, AlN, InN, AlGaN, InGaN, AlInN, AlInGaN</td><td>Gaps (Varshni) and bowing 0.8 / 1.4 / 2.5 eV</td><td>Vurgaftman and Meyer, J. Appl. Phys. 94, 3675 (2003)</td></tr>
<tr><td></td><td>Lattice, elastic, piezoelectric constants; P<sub>sp</sub></td><td>Romanov et al. (2006), with P<sub>sp</sub> from Bernardini, Fiorentini and Vanderbilt, PRB 56, R10024 (1997)</td></tr>
<tr><td></td><td>Band offsets: ΔE<sub>c</sub> : ΔE<sub>v</sub> = 70 : 30</td><td>common practice</td></tr>
<tr><td>Si</td><td>Gap (Varshni), DOS masses for N<sub>c</sub>, N<sub>v</sub></td><td>Thurmond (1975); Green, J. Appl. Phys. 67, 2944 (1990)</td></tr>
</tbody></table>
<p>Alloy parameters other than the gaps and offsets are interpolated linearly (Vegard's law). The <i>Materials</i> tab plots the band edges
versus composition.</p>

<h2>Known limitations (version 0.1)</h2>
<ul>
<li>Equilibrium only: no applied bias or current yet.</li>
<li>Classical carriers: no quantization in wells or 2DEGs yet (Schrödinger–Poisson is the next step). Carrier densities in thin wells and
2DEG peaks are therefore those of bulk 3D states.</li>
<li>Nitrides: one valence band with an effective DOS mass, and strain shifts of the band edges are not applied (the gaps with bowing are used
as given). Polarization does include the full strain.</li>
<li>Zinc blende is (001) only.</li>
<li>Deep levels, traps, interface states and surface charge other than pinning are not included yet.</li>
</ul>

<h2>Relation to SiLENSe</h2>
<p>The inputs follow the same idea as SiLENSe (layer-by-layer structure, alloy composition and grading, doping with ionization energy,
polar/semipolar/nonpolar orientation with a polarization scale) and the outputs are the same kind of band, carrier and field profiles.
The numbers are not calibrated against SiLENSe, whose material database and models differ in detail.</p>
`;
