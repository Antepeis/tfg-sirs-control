"""
model.py — Planta del TFG: SIRS con núcleo de inmunidad en el retorno R→S.

Adimensional: tiempo en periodos infecciosos (t̃ = γt), R0 = β/γ, τ = media de
la inmunidad. Recuperación markoviana (flujo i); la memoria vive solo en el
retorno, cuya forma fija el núcleo:

  Erlang(n, τ)  realización finita (EDO) por cadena lineal; n = 1 es el exponencial.
  Delta(τ)      retardo puro (DDE); límite n → ∞. Se integra en delta.py.

Ambos exponen K(λ) = ∫ f(a) e^{-λa} da, que es lo único que usa stability.py.
"""
import math
from dataclasses import dataclass
import numpy as np


# ---------------------------------------------------------------- núcleos
@dataclass(frozen=True)
class Erlang:
    """Núcleo Erlang-n de media τ: n etapas en cascada de tasa μ = n/τ."""
    order: int
    mean: float

    def __post_init__(self):
        if int(self.order) != self.order or self.order < 1:
            raise ValueError("order debe ser un entero >= 1")
        if self.mean <= 0:
            raise ValueError("mean debe ser > 0")

    @property
    def mu(self):
        return self.order / self.mean

    def transfer(self, lam):
        """K(λ) = (μ/(λ+μ))^n."""
        return (self.mu / (lam + self.mu)) ** self.order

    def density(self, a):
        a = np.asarray(a, dtype=float)
        n, mu = self.order, self.mu
        # en logaritmos para que n grande no desborde el factorial
        logf = n * np.log(mu) + (n - 1) * np.log(np.maximum(a, 1e-300)) - mu * a - math.lgamma(n)
        return np.exp(logf)

    def survival(self, a):
        a = np.asarray(a, dtype=float)
        n, mu = self.order, self.mu
        term = np.ones_like(a); tot = np.ones_like(a)
        for j in range(1, n):
            term = term * mu * a / j
            tot = tot + term
        return np.exp(-mu * a) * tot


def Exponential(mean):
    """Exponencial = Erlang de orden 1 (SIRS instantáneo)."""
    return Erlang(1, mean)


@dataclass(frozen=True)
class Delta:
    """Núcleo delta: toda la inmunidad dura exactamente τ (retardo puro)."""
    mean: float

    def transfer(self, lam):
        return np.exp(-lam * self.mean)

    def survival(self, a):
        return (np.asarray(a, dtype=float) < self.mean).astype(float)


# ------------------------------------------------------- fórmulas de equilibrio
def endemic(R0, tau):
    """Endémico (cualquier núcleo de media τ): s* = 1/R0, i* = (1-1/R0)/(1+τ),
    y el grupo dinámico b = R0 i* = (R0-1)/(1+τ). Ley de Little: r* = τ i*."""
    if R0 <= 1:
        raise ValueError("sin endémico: R0 <= 1")
    i_star = (1 - 1 / R0) / (1 + tau)
    return 1 / R0, i_star, R0 * i_star


def controlled(R0, tau, u0):
    """Planta con restricción de base u0: R0' = R0(1-u0), consigna i0* y b0.
    Exige 0 <= u0 < 1 - 1/R0 (si no, no hay endémico controlado)."""
    R0p = R0 * (1 - u0)
    _, i0, b0 = endemic(R0p, tau)
    return R0p, i0, b0


def ceiling(R0, tau, u0, kappa):
    """Techo de los picos de la ley u = u0 + κ(i/i0* - 1) sin retraso:
    i_B = i0* [1 + ((1 - 1/R0) - u0)/κ]. Exacto y global si u_max > 1 - 1/R0."""
    _, i0, _ = controlled(R0, tau, u0)
    return i0 * (1 + ((1 - 1 / R0) - u0) / kappa)


def u0_for_H(R0, tau, kappa, H):
    """Menor base u0 con techo i_B(u0, κ) <= H (H en las mismas unidades que i).
    Devuelve 0 si cualquier base vale (κ suficientemente grande)."""
    from scipy.optimize import brentq
    q = 1 - 1 / R0
    g = lambda u: ceiling(R0, tau, u, kappa) - H
    lo, hi = 1e-9, q - 1e-9
    if g(lo) <= 0:
        return 0.0
    return brentq(g, lo, hi)


# ------------------------------------------------------------- SIRS-Erlang (EDO)
@dataclass(frozen=True)
class SIRS:
    """SIRS con núcleo Erlang. Estado y = [s, i, R_1, ..., R_n]."""
    R0: float
    kernel: Erlang

    @property
    def dim(self):
        return self.kernel.order + 2

    def rhs(self, t, y):
        s, i, R = y[0], y[1], y[2:]
        mu = self.kernel.mu
        out = mu * R                       # salida de cada etapa
        dR = np.empty_like(R)
        dR[0] = i - out[0]
        dR[1:] = out[:-1] - out[1:]
        J = self.R0 * s * i                # incidencia
        return np.concatenate(([out[-1] - J, J - i], dR))

    def jacobian(self, y):
        """Jacobiano en y. Tiene siempre un autovalor 0 (conservación de masa)."""
        s, i = y[0], y[1]
        n, mu, N = self.kernel.order, self.kernel.mu, self.dim
        A = np.zeros((N, N))
        A[0, 0], A[0, 1], A[0, N - 1] = -self.R0 * i, -self.R0 * s, mu
        A[1, 0], A[1, 1] = self.R0 * i, self.R0 * s - 1
        A[2, 1], A[2, 2] = 1.0, -mu
        for k in range(1, n):
            A[2 + k, 1 + k], A[2 + k, 2 + k] = mu, -mu
        return A

    def equilibrium(self):
        s, i, _ = endemic(self.R0, self.kernel.mean)
        n = self.kernel.order
        return np.concatenate(([s, i], np.full(n, self.kernel.mean * i / n)))

    def initial_state(self, s0, i0):
        """[s0, i0, resto repartido por igual entre las etapas]."""
        r = 1.0 - s0 - i0
        if r < -1e-12:
            raise ValueError("s0 + i0 > 1")
        n = self.kernel.order
        return np.concatenate(([s0, i0], np.full(n, max(r, 0.0) / n)))
