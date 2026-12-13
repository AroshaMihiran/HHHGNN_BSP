# Running the ten scaffold models

Open a terminal in the extracted Supplementary_Materials directory. The runner reads ordinary layout CSVs and the frozen checkpoints in this folder. The original project, a GPU, Jupyter, MATLAB and proprietary structural-analysis software are optional for these commands.

## Install the environment

The reviewer example was tested with 64-bit Python 3.13.13 on Windows. Create a virtual environment with Python 3.13 and activate it.

~~~text
python -m venv .venv
~~~

In PowerShell, run

~~~powershell
.\.venv\Scripts\Activate.ps1
~~~

On macOS or Linux, run

~~~sh
source .venv/bin/activate
~~~

Install the dependencies from the tested package list. On Windows and Linux, a CPU-only PyTorch wheel can be installed first to reduce download size. On macOS, install the requirements directly.

~~~sh
python -m pip install torch==2.11.0 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt
~~~

## Compare the models

~~~sh
python run_models.py --layout examples/layout_0496_lc3 --models all --output results/0496
~~~

This runs GNN, H, HH, HHH and HHH+Phy for both tasks and solves the reference scaffold once. For each inverse model it also reassembles and solves the complete 3D scaffold with the predicted parameters and loads. Open the three resulting figures in results/0496. Each is provided as PNG and vector PDF.

| Figure | What to look for |
|---|---|
| forward_shapes | All models use the same geometry and load combination. The model centrelines and dashed FEM centrelines are drawn with the legend's displacement magnification. |
| inverse_shapes | A second FEM analysis gives the scaffold shape implied by each model's predicted properties and nodal forces. |
| inverse_identification | The dots compare assigned and predicted flexural rigidity, vertical lashing stiffness and vertical net nodal force. Each dot represents an eligible element, lashing or joint. The dashed line indicates exact agreement. |

For a direct forward prediction from the geometry and loads alone, use

~~~sh
python run_models.py --layout examples/layout_0902_lc6 --task forward --models HH HHH --skip-reference --output results/0902_forward
~~~

This mode makes no reference solve and needs only Joint_coordinate_FEM.csv, Member.csv and Link.csv. The shape plot overlays the undeformed geometry. The predictions retain their physical units, and the equilibrium score can still be calculated from the predicted movements and assigned loads and properties.

To reconstruct response from observed movements, use

~~~sh
python run_models.py --layout examples/layout_0306_lc7 --task inverse --models HHH+Phy --output results/0306_inverse
~~~

By default, inverse prediction reads the archived Joint_results_FEM.csv. The optional **--observations** argument accepts a separate CSV with one row per joint and the columns Joint_ID, Disp_U1_m, Disp_U3_m and Rot_R2_rad. A Load_Case column, when present, is filtered to COMBO_SW_IL_WL. Supply dense observations at all joints in the same coordinate frame. The network receives geometry, connectivity, restraints and the three measured movements. Its input excludes the target forces and stiffnesses. The labelled layout also supplies the prescribed properties and support/load components retained in the FEM reconstruction. In a custom observation run, the FEM comparison scores still refer to the reference scaffold specified by the layout CSVs.

**--deformation** changes the drawing magnification. **--no-plots** exports tables only. **--device cpu** is the default and **--device cuda** selects an available CUDA device. Use a different output directory for each configuration if keeping several runs. The CPU run uses full float32 matrix-product precision. The original published estimates may differ slightly because GPU inference used the recorded high-precision matrix-product setting. Computing the whole reference and the inverse return solves adds time beyond the network-only timings in the supplement.

## Read the tables

| File | Contents |
|---|---|
| forward_nodes.csv | Ux, Uz in mm and Ry in mrad. The network columns report directly supervised outputs. The model columns also include the display reconstruction at excluded coordinates. Scored flags identify the quantities used in accuracy calculations. |
| inverse_members.csv | Predicted and reference axial rigidity EA in kN and flexural rigidity EI in kN m². |
| inverse_lashings.csv | Predicted and reference KUx and KUz in kN/m and KRy in kN m/rad. Empty entries correspond to prescribed or excluded components. |
| inverse_forces.csv | Predicted signed net forces Sx and Sz in kN. At vertically free joints, the reported live force subtracts the assigned share of gravity. At restrained coordinates, the reaction subtracts the known applied force. Upward is positive. |
| inverse_reconstructed_nodes.csv | Movements from each inverse model's FEM reconstruction. Its comparison with FEM uses the same movement masks as the forward evaluation. |
| fem_reference.csv | The reference FEM solution in m and rad. |
| accuracy.csv | Count of eligible observations, RMSE and range-normalized RMSE for the layout. The denominator is the full test-set range of that component from models/test_ranges.csv. EA is expressed in MN in this table. |
| equilibrium.csv | Dimensionless imbalance for each model. The forward score uses the directly predicted movements. The inverse score uses observed movements with predicted properties and forces before the reconstruction solve. |

H exchanges messages across elements and lashings. HH adds span groups, HHH adds continuous-member groups, and HHH+Phy uses the same full hierarchy with an equilibrium penalty during training. The ten checkpoint files each contain the selected weights, architecture configuration and fitted normalizers for the respective task. The runner verifies the SHA-256 digest before loading each one.

## Compare a run with the published test scores

~~~sh
python verify_outputs.py --case layout_0496_lc3 --results results/0496
~~~

For all five models the checker compares 40 archived values for the selected layout. These comprise forward NRMSE for the three movements, inverse NRMSE for EA, EI and Sz, and the equilibrium scores for both tasks. The four layouts were also tested after extracting only the deployable files to a separate directory. On the tested CPU path, the maximum difference across the 160 archived comparisons was 0.0126 percentage points for NRMSE and 0.000046 for equilibrium. The checker allows 0.05 percentage points and 0.001, respectively, for hardware and arithmetic differences. The supporting tables are in examples/published_case_scores.csv and examples/portable_cpu_check.csv.
