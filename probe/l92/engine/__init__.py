"""flow_engine: the tiling join's one shared engine (wave 83, eng83). Import it; never copy it.
Layers, each importing only the ones before it: rt (run context) -> declared (named declared numbers) -> core (geometry, K, Mass,
closure) -> adjoint (the constraint form, pressure mass, Schur, pa81's beta route) -> hold (the nodal hold N and its controls)
-> dg (R's DG P1 pressure, the build) -> infsup (r1c's beta route, sigma read-outs). H80 (s3h80.py, registry.json) is imported
read-only from h80/ for R's Block, the Q2 tables, the calibration and PARDISO. See ../INTERFACE.md."""
import os as _os
H80_DIR = _os.path.join(_os.path.dirname(_os.path.abspath(__file__)), 'h80')
