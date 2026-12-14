# Pressure surges in a spacecraft propellant feed line (AE 370 Project 2)

1D water-hammer IBVP solved with a staggered 2nd-order finite-difference grid and a from-scratch RK4 integrator.

```
feedline/solver.py     numerical method (grid, RHS, RK4 march, valve laws, exact f=0 solution)
scripts/run_all.py     convergence tests (MMS, exact solution, energy) + results figures
report/main.tex        Overleaf-ready report; figures/ and tables/ are generated
```

## Run
```bash
pip install -r requirements.txt
python scripts/run_all.py     # ~3 min, writes report/figures and report/tables
```

## Overleaf
Upload the `report/` folder (or the whole repo) and compile `report/main.tex` with pdfLaTeX.
