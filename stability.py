"""
stability.py — Análisis lineal en torno al endémico (controlado o no).

Una sola ecuación característica cubre todo el TFG:

    c(λ) = λ² + b0 λ + κ' λ e^{-λθ} + b0 (1 - K(λ)) = 0,

con b0 = (R0'-1)/(1+τ), R0' = R0(1-u0) y κ' = κ/(1-u0).
Sin control: u0 = κ = 0. Sin retraso del gobierno: θ = 0.
λ = 0 es siempre raíz (conservación de masa) y se descarta.
"""
import numpy as np
from scipy.optimize import brentq, fsolve
from model import Erlang, Delta, SIRS, endemic, controlled


# ------------------------------------------------------------ utilidades
def _brackets(g, a, b, N=20000):
    """Todas las raíces de g en [a, b]: rejilla + brentq."""
    x = np.linspace(a, b, N)
    v = g(x)
    out = []
    for k in range(N - 1):
        if np.isfinite(v[k]) and np.isfinite(v[k + 1]) and v[k] * v[k + 1] < 0:
            out.append(brentq(g, x[k], x[k + 1]))
    return out


def _plant(R0, tau, u0):
    """(b0, factor 1/(1-u0)) de la planta con base u0."""
    if u0 == 0:
        return endemic(R0, tau)[2], 1.0
    return controlled(R0, tau, u0)[2], 1.0 / (1.0 - u0)


# ------------------------------------------------------------ raíces
def dominant_erlang(R0, n, tau):
    """Autovalor de mayor parte real del SIRS-Erlang en el endémico (sin el 0)."""
    m = SIRS(R0, Erlang(n, tau))
    ev = np.linalg.eigvals(m.jacobian(m.equilibrium()))
    ev = np.delete(ev, np.argmin(np.abs(ev)))
    return ev[np.argmax(ev.real)]


def characteristic(lam, b0, kernel, kp=0.0, theta=0.0):
    return lam**2 + b0 * lam + kp * lam * np.exp(-lam * theta) + b0 * (1 - kernel.transfer(lam))


def roots(b0, kernel, kp=0.0, theta=0.0, wmax=3.0, nw=90, re_seeds=(0.1, -0.05, -0.3)):
    """Raíces oscilatorias (Im λ > 0) halladas por Newton desde una rejilla de semillas."""
    def f(z):
        c = characteristic(z[0] + 1j * z[1], b0, kernel, kp, theta)
        return [c.real, c.imag]
    found = []
    for w0 in np.linspace(0.02, wmax, nw):
        for r0 in re_seeds:
            z, _, ier, _ = fsolve(f, [r0, w0], full_output=True)
            lam = z[0] + 1j * z[1]
            if ier == 1 and lam.imag > 1e-6 and abs(characteristic(lam, b0, kernel, kp, theta)) < 1e-9:
                if all(abs(lam - q) > 1e-6 for q in found):
                    found.append(lam)
    return np.array(found)


def dominant(R0, kernel, u0=0.0, kappa=0.0, theta=0.0):
    """Raíz de mayor parte real del endémico (controlado si u0, κ > 0)."""
    b0, fac = _plant(R0, kernel.mean, u0)
    r = roots(b0, kernel, kappa * fac, theta, wmax=2.0, nw=50)   # el modo dominante es lento (ω < 2)
    return r[np.argmax(r.real)]


# ------------------------------------------------------------ umbrales
def kappa_star(R0, kernel, u0=0.0):
    """Rozamiento κ'* que hace falta sobre la planta con base u0 (sin retraso).

    Ritmo:   ω² = b0 (1 - Re K(iω))      (fija ω, una ecuación)
    Balance: κ'* = b0 (Im K(iω)/ω - 1)   (se toma el mayor si hay varias ω)
    Devuelve (κ'*, ω); κ'* < 0 significa que la planta ya es estable.
    """
    b0, _ = _plant(R0, kernel.mean, u0)
    F = lambda w: w**2 - b0 * (1 - np.real(kernel.transfer(1j * w)))
    ws = _brackets(F, 1e-4, np.sqrt(2 * b0) + 0.05, N=4000)
    if not ws:
        return -b0, np.nan
    ks = [b0 * (np.imag(kernel.transfer(1j * w)) / w - 1) for w in ws]
    k = int(np.argmax(ks))
    return ks[k], ws[k]


def kappa_min(R0, kernel, u0):
    """Ganancia mínima de la ley u0 + κ(i/i0* - 1): κ > (1-u0) κ'*(R0')."""
    return max((1 - u0) * kappa_star(R0, kernel, u0)[0], 0.0)


def theta_c(R0, kernel, u0, kappa):
    """Margen de retardo del ajuste: menor θ que hace perder la estabilidad.

    Cruce:  κ' ω = |P(iω)|,  P(λ) = λ² + b0 λ + b0 (1 - K(λ))
    Fase:   θ_c = [(π/2 - arg(-P(iω_c))) mod 2π] / ω_c
    """
    b0, fac = _plant(R0, kernel.mean, u0)
    kp = kappa * fac
    P = lambda w: -w**2 + 1j * b0 * w + b0 * (1 - kernel.transfer(1j * w))
    wc = _brackets(lambda w: kp * w - np.abs(P(w)), 1e-4, kp + 2 * np.sqrt(b0) + 1)
    th = [((np.pi / 2 - np.angle(-P(w))) % (2 * np.pi)) / w for w in wc]
    return min(th) if th else np.inf


def hopf_tau_delta(R0, lo=1.0, hi=200.0):
    """Menor τ a partir del cual el endémico de la delta es inestable (κ* = 0)."""
    g = lambda t: kappa_star(R0, Delta(t))[0]
    ts = np.geomspace(lo, hi, 60)
    v = np.array([g(t) for t in ts])
    k = np.where((v[:-1] < 0) & (v[1:] > 0))[0]
    return brentq(g, ts[k[0]], ts[k[0] + 1]) if len(k) else np.nan
