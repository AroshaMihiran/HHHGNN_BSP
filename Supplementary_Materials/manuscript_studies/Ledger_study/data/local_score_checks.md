# Independent audit of ledger F5

An independent calculation reconstructed the nine spans from the FEM connectivity. It checked displacements, eligible equilibrium equations and equation counts for all 1,000 combinations of mesh, region, task and model. It also checked 500 rigidity records and 50 pairs of stiffness and force estimates against the inverse output arrays. The largest absolute difference was 5.69 × 10⁻¹³ or less. The [audit](local_score_checks.json) gives counts and discrepancies by quantity.

The whole-ledger displacement scores include each joint once. The sample grows from 41 to 122 joints. NRMSE and NMAE use the original FEM displacement range of 23.348730 mm at all ten levels. Across the 41 shared joints, the maximum change in FEM displacement between the original and finest meshes was 0.01053 mm.

At the finest level the forward ledger score uses 122 moment equations and 81 vertical-force equations. The inverse score uses 122 equations per component, combining individual and connected-joint balances. HHH+Phy gives the lowest inverse equilibrium score at levels 0–7 and HHH at levels 8 and 9.

At level 9, HHH gives the lowest forward displacement NRMSE (17.13%). For inverse reconstruction, HHH+Phy gives the lowest displacement NRMSE (1.85%) and HH the smallest relative RMS error in flexural rigidity (17.53%).

Layout 0789 was held out in both tasks. The controlled case applies a downward 1 kN working load at transom joint J1069 and includes self-weight. L371 connects J1069 to ledger joint J497. The finite vertical stiffness being assessed belongs to L29 between J497 and standard joint J77. The ordinary test evaluation retains the archived combination of live loads.
