"""Convergence tests + results. Run from repo root:  python scripts/run_all.py
Writes figures to report/figures and tables to report/tables."""
import os, sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from feedline.solver import (Params, march, smooth_closure, linear_closure,
                             steady_state, exact_frictionless)

FIG = os.path.join(os.path.dirname(__file__), "..", "report", "figures")
TAB = os.path.join(os.path.dirname(__file__), "..", "report", "tables")
os.makedirs(FIG, exist_ok=True); os.makedirs(TAB, exist_ok=True)
plt.rcParams.update({"font.size": 10, "figure.dpi": 150})

# Baseline: MON/hydrazine-like liquid (rho ~ 1141 kg/m^3 for LOX shown), Ti line
L, D, rho, a, PT = 5.0, 0.05, 1141.0, 1000.0, 4.0e5
U0 = 2.0
CFL = 0.5

def write_table(name, rows, header):
    with open(os.path.join(TAB, name), "w") as fh:
        fh.write(" & ".join(header) + r" \\ \hline" + "\n")
        for r in rows:
            fh.write(" & ".join(r) + r" \\" + "\n")

# ---------------------------------------------------------------- 1. MMS
def mms_params(f=0.015):
    k = f / (2 * D); w = 2 * np.pi * a / (4 * L); P, Ua = 2e4, 0.5
    kx = np.pi / (2 * L)
    p_m = lambda x, t: PT + P * np.sin(kx * x) * np.cos(w * t)
    u_m = lambda x, t: U0 + Ua * np.cos(kx * x) * np.sin(w * t)
    Sp = lambda x, t: -P * w * np.sin(kx * x) * np.sin(w * t) \
        + rho * a**2 * (-Ua * kx * np.sin(kx * x) * np.sin(w * t))
    def Su(x, t):
        u = u_m(x, t)
        return Ua * w * np.cos(kx * x) * np.cos(w * t) \
            + P * kx * np.cos(kx * x) * np.cos(w * t) / rho + k * u * np.abs(u)
    prm = Params(L, D, rho, a, f, p_tank=lambda t: PT,
                 u_valve=lambda t: U0, du_valve=lambda t: 0.0, Sp=Sp, Su=Su)
    return prm, p_m, u_m

def mms_space():
    prm, p_m, u_m = mms_params()
    T = 0.02; Ns = [25, 50, 100, 200, 400]; errs = []
    for N in Ns:
        dt = 0.1 * (L / N) / a           # small dt -> spatial error dominates
        r = march(prm, N, dt, T, lambda x: p_m(x, 0), lambda x: u_m(x, 0))
        errs.append(np.sqrt(r["dx"] * np.sum((r["p"] - p_m(r["xp"], T))**2)))
    return np.array(Ns), np.array(errs)

def mms_time():
    prm, p_m, u_m = mms_params()
    T, N = 0.02, 50; dx = L / N
    ref = march(prm, N, 0.01 * dx / a, T, lambda x: p_m(x, 0), lambda x: u_m(x, 0))
    cfls = [1.3, 0.65, 0.325]; errs = []; dts = []
    for c in cfls:
        r = march(prm, N, c * dx / a, T, lambda x: p_m(x, 0), lambda x: u_m(x, 0))
        dts.append(r["dt"])
        errs.append(np.sqrt(dx * np.sum((r["p"] - ref["p"])**2)))
    return np.array(dts), np.array(errs)

# ------------------------------------------------- 2. exact (frictionless)
def exact_check():
    Tc = 0.02; uv, duv = smooth_closure(U0, Tc)
    prm = Params(L, D, rho, a, 0.0, p_tank=lambda t: PT, u_valve=uv, du_valve=duv)
    T = 0.03; Ns = [25, 50, 100, 200, 400]; errs = []; last = None
    for N in Ns:
        r = march(prm, N, CFL * (L / N) / a, T, lambda x: PT + 0 * x,
                  lambda x: U0 + 0 * x)
        pe, _ = exact_frictionless(r["xp"], T, L, rho, a, U0, uv)
        errs.append(np.sqrt(r["dx"] * np.sum((r["p"] - PT - pe)**2)))
        last = r
    pe, _ = exact_frictionless(last["xp"], T, L, rho, a, U0, uv)
    return np.array(Ns), np.array(errs), last, pe

# ---------------------------------------------------- 3. energy/conservation
def energy_check():
    """Frictionless, valve already closed: acoustic energy must be (nearly)
    conserved; with friction it must decay monotonically on average."""
    out = {}
    for f in [0.0, 0.015]:
        uv, duv = linear_closure(U0, 1e-3)
        prm = Params(L, D, rho, a, f, p_tank=lambda t: PT, u_valve=uv, du_valve=duv)
        p0, ui = steady_state(prm, U0)
        N = 200; dt = CFL * (L / N) / a; Ts = np.linspace(0.005, 0.2, 40); E = []
        for T in Ts:
            r = march(prm, N, dt, T, p0, ui)
            E.append(np.sum(0.5 * (r["p"] - PT)**2 / (rho * a**2)) * r["dx"]
                     + np.sum(0.5 * rho * r["u"]**2) * r["dx"])
        out[f] = (Ts, np.array(E))
    return out

# -------------------------------------------------------------- 4. results
def peak_vs_closure():
    Tw = 2 * L / a                       # wave round-trip time
    ratios = np.linspace(0.1, 6, 25); peaks = {}
    for f in [0.0, 0.015, 0.03]:
        pk = []
        for rr in ratios:
            uv, duv = linear_closure(U0, rr * Tw)
            prm = Params(L, D, rho, a, f, p_tank=lambda t: PT, u_valve=uv, du_valve=duv)
            p0, ui = steady_state(prm, U0)
            N = 200
            r = march(prm, N, CFL * (L / N) / a, rr * Tw + 3 * Tw, p0, ui)
            pk.append(r["p_valve"].max() - PT)
        peaks[f] = np.array(pk)
    return ratios, peaks

def history():
    Tw = 2 * L / a; out = {}
    for f in [0.0, 0.015, 0.03]:
        uv, duv = linear_closure(U0, 0.2 * Tw)
        prm = Params(L, D, rho, a, f, p_tank=lambda t: PT, u_valve=uv, du_valve=duv)
        p0, ui = steady_state(prm, U0)
        r = march(prm, 200, CFL * (L / 200) / a, 0.3, p0, ui)
        out[f] = r
    return out

def rate(h, e):
    return np.log(e[:-1] / e[1:]) / np.log(h[:-1] / h[1:])

if __name__ == "__main__":
    Ns, es = mms_space(); dxs = L / Ns; rs = rate(dxs, es)
    dts, et = mms_time(); rt = rate(dts, et)
    Ne, ee, last, pe = exact_check(); re_ = rate(L / Ne, ee)
    print("MMS space rates", rs); print("MMS time rates", rt); print("exact rates", re_)

    write_table("mms_space.tex",
        [[f"{n}", f"{d:.4f}", f"{e:.3e}", "--" if i == 0 else f"{rs[i-1]:.2f}"]
         for i, (n, d, e) in enumerate(zip(Ns, dxs, es))],
        [r"$N$", r"$\Delta x$ [m]", r"$\|e_p\|_2$ [Pa m$^{1/2}$]", "rate"])
    write_table("mms_time.tex",
        [[f"{d:.3e}", f"{e:.3e}", "--" if i == 0 else f"{rt[i-1]:.2f}"]
         for i, (d, e) in enumerate(zip(dts, et))],
        [r"$\Delta t$ [s]", r"$\|e_p\|_2$", "rate"])
    write_table("exact.tex",
        [[f"{n}", f"{e:.3e}", "--" if i == 0 else f"{re_[i-1]:.2f}"]
         for i, (n, e) in enumerate(zip(Ne, ee))],
        [r"$N$", r"$\|e_p\|_2$", "rate"])

    fig, ax = plt.subplots(1, 2, figsize=(8, 3.2))
    ax[0].loglog(dxs, es, "o-", label="MMS (friction)")
    ax[0].loglog(L / Ne, ee, "s-", label="exact, $f=0$")
    ax[0].loglog(dxs, es[0] * (dxs / dxs[0])**2, "k--", label=r"$\mathcal{O}(\Delta x^2)$")
    ax[0].set_xlabel(r"$\Delta x$ [m]"); ax[0].set_ylabel("pressure error"); ax[0].legend()
    ax[1].loglog(dts, et, "o-", label="MMS, fixed grid")
    ax[1].loglog(dts, et[0] * (dts / dts[0])**4, "k--", label=r"$\mathcal{O}(\Delta t^4)$")
    ax[1].set_xlabel(r"$\Delta t$ [s]"); ax[1].legend()
    fig.tight_layout(); fig.savefig(os.path.join(FIG, "convergence.pdf"))

    fig, ax = plt.subplots(figsize=(5, 3.2))
    ax.plot(last["xp"], (last["p"] - PT) / 1e5, label="numerical, N=400")
    ax.plot(last["xp"], pe / 1e5, "k--", label="d'Alembert exact")
    ax.set_xlabel("x [m]"); ax.set_ylabel(r"$p-p_{tank}$ [bar]"); ax.legend()
    fig.tight_layout(); fig.savefig(os.path.join(FIG, "exact_compare.pdf"))

    E = energy_check()
    fig, ax = plt.subplots(figsize=(5, 3.2))
    for f, (T, e) in E.items():
        ax.plot(T, e / e[0], "o-", ms=3, label=f"f = {f}")
    ax.set_xlabel("t [s]"); ax.set_ylabel(r"$E(t)/E(t_0)$"); ax.legend()
    fig.tight_layout(); fig.savefig(os.path.join(FIG, "energy.pdf"))
    print("energy drift f=0:", E[0.0][1].max() / E[0.0][1].min() - 1)

    H = history()
    fig, ax = plt.subplots(figsize=(7, 3.2))
    for f, r in H.items():
        ax.plot(r["t"] * 1e3, (r["p_valve"] - PT) / 1e5, label=f"f = {f}")
    ax.axhline(rho * a * U0 / 1e5, color="k", ls=":", label=r"Joukowsky $\rho a u_0$")
    ax.set_xlabel("t [ms]"); ax.set_ylabel(r"valve $p-p_{tank}$ [bar]"); ax.legend(fontsize=8)
    fig.tight_layout(); fig.savefig(os.path.join(FIG, "valve_history.pdf"))

    ratios, peaks = peak_vs_closure()
    fig, ax = plt.subplots(figsize=(5.5, 3.4))
    for f, pk in peaks.items():
        ax.plot(ratios, pk / (rho * a * U0), label=f"f = {f}")
    ax.plot(ratios, np.minimum(1, 1 / ratios), "k--", label="Joukowsky / Michaud")
    ax.set_xlabel(r"$T_c / (2L/a)$"); ax.set_ylabel(r"$\Delta p_{max}/(\rho a u_0)$")
    ax.legend(fontsize=8)
    fig.tight_layout(); fig.savefig(os.path.join(FIG, "peak_vs_closure.pdf"))
    print("peaks f=0 at small Tc:", peaks[0.0][:3] / (rho * a * U0))
