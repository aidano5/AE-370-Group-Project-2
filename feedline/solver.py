"""
Water-hammer solver for a spacecraft propellant feed line.

Governing IBVP (1D, compressible liquid in an elastic pipe):
    p_t + rho a^2 u_x                    = S_p(x,t)
    u_t + p_x / rho + (f / 2D) u |u|     = S_u(x,t)
on 0 < x < L, with
    p(0,t) = p_tank(t)          (propellant tank, upstream)
    u(L,t) = u_valve(t)         (closing valve, downstream)

Method (method of lines):
  * space: second-order central differences on a staggered grid
           (p at cell centres x_i=(i-1/2)dx, u at faces x_{i}=i dx),
  * time : classical explicit 4-stage Runge-Kutta (RK4), written from scratch.
"""
import numpy as np


class Params:
    def __init__(self, L=5.0, D=0.05, rho=1141.0, a=1000.0, f=0.015,
                 p_tank=lambda t: 4.0e5, u_valve=None, du_valve=None,
                 Sp=None, Su=None):
        self.L, self.D, self.rho, self.a, self.f = L, D, rho, a, f
        self.p_tank = p_tank
        self.u_valve, self.du_valve = u_valve, du_valve
        self.Sp, self.Su = Sp, Su


def grid(L, N):
    dx = L / N
    xp = (np.arange(N) + 0.5) * dx      # pressure nodes (cell centres)
    xu = np.arange(N + 1) * dx          # velocity nodes (faces)
    return dx, xp, xu


def rhs(t, p, u, prm, dx, xp, xu):
    rho, a2, k = prm.rho, prm.a ** 2, prm.f / (2.0 * prm.D)
    N = p.size
    dp = -rho * a2 * (u[1:] - u[:-1]) / dx
    du = np.empty(N + 1)
    # tank face: ghost value p_{-1/2} = 2 p_tank - p_{1/2}  ->  (p_1 - p_tank)/(dx/2)
    du[0] = -(p[0] - prm.p_tank(t)) / (rho * 0.5 * dx)
    du[1:N] = -(p[1:] - p[:-1]) / (rho * dx)
    du[:N] -= k * u[:N] * np.abs(u[:N])
    if prm.Sp is not None:
        dp += prm.Sp(xp, t)
        du[:N] += prm.Su(xu[:N], t)
    du[N] = prm.du_valve(t)            # valve velocity is prescribed
    return dp, du


def march(prm, N, dt, T, p0, u0, store_every=None, probes=None):
    """Advance (p,u) from t=0 to t=T with RK4.

    p0, u0 : callables of x giving the initial condition.
    probes : optional list of 'valve' / 'mid' to record pressure history.
    Returns dict with final fields, times, probe histories.
    """
    dx, xp, xu = grid(prm.L, N)
    p, u = p0(xp).astype(float), u0(xu).astype(float)
    u[-1] = prm.u_valve(0.0)
    nsteps = int(round(T / dt))
    dt = T / nsteps
    t = 0.0
    hist_t, hist_valve = [0.0], [p[-1]]
    for n in range(nsteps):
        k1p, k1u = rhs(t, p, u, prm, dx, xp, xu)
        k2p, k2u = rhs(t + dt / 2, p + dt / 2 * k1p, u + dt / 2 * k1u, prm, dx, xp, xu)
        k3p, k3u = rhs(t + dt / 2, p + dt / 2 * k2p, u + dt / 2 * k2u, prm, dx, xp, xu)
        k4p, k4u = rhs(t + dt, p + dt * k3p, u + dt * k3u, prm, dx, xp, xu)
        p = p + dt / 6 * (k1p + 2 * k2p + 2 * k3p + k4p)
        u = u + dt / 6 * (k1u + 2 * k2u + 2 * k3u + k4u)
        t += dt
        hist_t.append(t)
        # extrapolate cell-centre pressure to the valve face (2nd order)
        hist_valve.append(1.5 * p[-1] - 0.5 * p[-2])
    return dict(p=p, u=u, xp=xp, xu=xu, dx=dx, dt=dt,
                t=np.array(hist_t), p_valve=np.array(hist_valve))


# ---------------------------------------------------------------- closures
def linear_closure(u0, Tc):
    uv = lambda t: u0 * np.clip(1 - t / Tc, 0, 1)
    duv = lambda t: -u0 / Tc if t < Tc else 0.0
    return uv, duv


def smooth_closure(u0, Tc):
    uv = lambda t: u0 * 0.5 * (1 + np.cos(np.pi * min(t, Tc) / Tc))
    duv = lambda t: -u0 * 0.5 * np.pi / Tc * np.sin(np.pi * t / Tc) if t < Tc else 0.0
    return uv, duv


def steady_state(prm, u0):
    """Initial steady flow with friction: linear pressure drop along the line."""
    k = prm.f / (2 * prm.D)
    p_t = prm.p_tank(0.0)
    p0 = lambda x: p_t - prm.rho * k * u0 * abs(u0) * x
    u_init = lambda x: u0 * np.ones_like(x)
    return p0, u_init


# ------------------------------------------------- exact frictionless solution
def exact_frictionless(x, t, L, rho, a, u0, uv):
    """d'Alembert solution for f=0, constant tank pressure (gauge p'=p-p_tank).
    p' = phi(t - x/a) - phi(t + x/a),  u = [phi(t-x/a) + phi(t+x/a)]/(rho a),
    phi(s) = rho a u0/2 for |s| <= L/a, phi(s) = rho a u_v(s-L/a) - phi(s-2L/a)."""
    T1 = L / a

    def phi(s):
        s = np.atleast_1d(np.asarray(s, float))
        out = np.full_like(s, rho * a * u0 / 2)
        m = s > T1
        if np.any(m):
            uvs = np.array([uv(si - T1) for si in s[m]])
            out[m] = rho * a * uvs - phi(s[m] - 2 * T1)
        return out

    pp = phi(t - x / a) - phi(t + x / a)
    uu = (phi(t - x / a) + phi(t + x / a)) / (rho * a)
    return pp, uu
