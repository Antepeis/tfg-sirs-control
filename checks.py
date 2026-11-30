"""
checks.py — Validaciones. Ejecutar antes de las figuras:  python checks.py
Cada comprobación imprime OK o FALLA con los números; al final, el resumen.
"""
import warnings; warnings.filterwarnings("ignore")
import numpy as np
from scipy.integrate import solve_ivp
from scipy.signal import find_peaks
from model import Erlang, Delta, SIRS, endemic, controlled
import stability as st
import delta

R0, TAU = 3.0, 11.0
D = Delta(TAU)
results = []


def check(name, ok, detail):
    results.append(ok)
    print(f"[{'OK   ' if ok else 'FALLA'}] {name}: {detail}")


# 1. Equilibrio y ley de Little (Erlang)
m = SIRS(R0, Erlang(8, TAU)); ye = m.equilibrium()
s_e, i_e, b = endemic(R0, TAU)
check("rhs nulo en el endémico", np.max(np.abs(m.rhs(0, ye))) < 1e-14,
      f"max|rhs| = {np.max(np.abs(m.rhs(0, ye))):.1e}")
check("ley de Little r* = τ i*", abs(ye[2:].sum() - TAU * i_e) < 1e-14,
      f"r* = {ye[2:].sum():.6f}, τ i* = {TAU * i_e:.6f}")

# 2. Conservación de masa (Erlang y delta)
sol = solve_ivp(m.rhs, (0, 300), m.initial_state(0.99, 1e-3), rtol=1e-9, atol=1e-12)
err = np.max(np.abs(sol.y.sum(axis=0) - 1))
check("conservación (Erlang)", err < 1e-8, f"max|Σ - 1| = {err:.1e}")
t, s, i, _ = delta.simulate(delta.params(R0, TAU), 300, dt=0.01)
L = int(round(TAU / 0.01))
r = np.array([np.trapezoid(i[k - L:k + 1], dx=0.01) for k in range(L, len(t), 500)])
err = np.max(np.abs(s[L::500] + i[L::500] + r - 1))
check("conservación (delta, r = ∫ i en [t-τ, t])", err < 1e-5, f"max|s+i+r - 1| = {err:.1e}  [{delta.BACKEND}]")

# 3. Delta frente a Erlang de orden alto (lineal y no lineal)
lam_d = st.dominant(R0, D)
lam_e = st.dominant_erlang(R0, 400, TAU)
check("raíz dominante: Erlang-400 → delta", abs(lam_e - lam_d) < 0.005,
      f"delta {lam_d:.4f}, Erlang-400 {lam_e:.4f}")
cyc = delta.free_cycle(R0, TAU)
me = SIRS(R0, Erlang(400, TAU))
sol = solve_ivp(me.rhs, (0, 1500), me.initial_state(1 - (1 + TAU) * 1e-3, 1e-3), method="LSODA",
                t_eval=np.arange(1200, 1500, 0.02), rtol=1e-8, atol=1e-11)
ie = sol.y[1]; pk, _ = find_peaks(ie, prominence=0.5 * ie.max())
Pe, peak_e = np.mean(np.diff(sol.t[pk])), ie.max()
check("ciclo: delta frente a Erlang-400", abs(Pe / cyc["P"] - 1) < 0.02 and abs(peak_e / cyc["peak"] - 1) < 0.08,
      f"periodo {cyc['P']:.2f} vs {Pe:.2f}; pico {cyc['peak'] / i_e:.2f} vs {peak_e / i_e:.2f} i*")

# 4. Media del ciclo = endémico
check("media del ciclo = endémico", abs(cyc["mean"] / i_e - 1) < 0.01 and abs(cyc["mean_s"] * R0 - 1) < 0.01,
      f"<i>/i* = {cyc['mean'] / i_e:.4f}, R0 <s> = {cyc['mean_s'] * R0:.4f}")

# 5. Umbrales analíticos contra las raíces
ks, w = st.kappa_star(R0, D)
r_lo = st.dominant(R0, D, 1e-9, 0.99 * ks).real          # u0 ≈ 0: κ' = κ
r_hi = st.dominant(R0, D, 1e-9, 1.01 * ks).real
check("κ* separa estable/inestable", r_lo > 0 > r_hi, f"κ* = {ks:.4f}, Re λ = {r_lo:+.1e} / {r_hi:+.1e}")
from model import ceiling, u0_for_H
U0, KAP = 0.14, 0.45                                       # diseño de referencia (capítulo 3)
th = st.theta_c(R0, D, U0, KAP)
r_lo = st.dominant(R0, D, U0, KAP, 0.97 * th).real
r_hi = st.dominant(R0, D, U0, KAP, 1.03 * th).real
check("θ_c separa estable/inestable (diseño)", r_lo < 0 < r_hi, f"θ_c = {th:.3f}, Re λ = {r_lo:+.1e} / {r_hi:+.1e}")

# 5b. Techo i_B (barrera, sin retraso) y lote vectorizado frente al integrador escalar
o = delta.switch_on_batch(R0, TAU, [(U0, KAP, 0.0), (U0, KAP, 1.0)], nphase=8, T_after=400)
iB = ceiling(R0, TAU, U0, KAP)
check("techo: olas nuevas <= i_B (θ = 0, 8 fases)", o["new_peak"][0].max() <= iB * (1 + 1e-6),
      f"máx {o['new_peak'][0].max() / i_e:.3f} i*, i_B = {iB / i_e:.3f} i*")
check("u0_for_H coherente con el techo", abs(ceiling(R0, TAU, u0_for_H(R0, TAU, KAP, 2 * i_e), KAP) / i_e - 2) < 1e-6,
      f"i_B(u0_H) = {ceiling(R0, TAU, u0_for_H(R0, TAU, KAP, 2 * i_e), KAP) / i_e:.6f} i*")
_, i0d, _ = controlled(R0, TAU, U0)
pk_s = []
for k in range(0, 8, 2):                                  # mismas fases de encendido que el lote
    ton = o["t_on"][1, k]
    t_, s_, i_, _ = delta.simulate(delta.params(R0, TAU, U0, KAP, i0d, 0.7, t_on=ton, theta=1.0), ton + 400, dt=0.01)
    a_ = t_ >= ton - 1e-9; ia = i_[a_]; d_ = np.diff(ia); pk_s.append(ia[np.argmax(d_ > 0):].max())
err = np.max(np.abs(np.array(pk_s) / o["new_peak"][1, ::2] - 1))
check("lote vectorizado = integrador escalar (θ = 1)", err < 1e-3, f"máx error relativo en picos {err:.1e}")

# 6. Tasa de decaimiento simulada = Re λ_dom (perturbación pequeña del endémico controlado)
u0 = 0.3; R0p, i0, b0 = controlled(R0, TAU, u0)
lam = st.dominant(R0, D, u0, u0)
past_old = delta.PAST
delta.PAST = (1 - (1 + TAU) * 1.01 * i0, 1.01 * i0)    # i0* + 1 %, masa total 1
t, s, i, _ = delta.simulate(delta.params(R0, TAU, u0, u0, i0, t_on=0.0), 400, dt=0.02)
delta.PAST = past_old
x = i - i0; pk, _ = find_peaks(np.abs(x)); pk = pk[(t[pk] > 20) & (t[pk] < 150)]          # antes del suelo numérico (~1e-9)
rate = np.polyfit(t[pk], np.log(np.abs(x[pk])), 1)[0]
check("decaimiento simulado = Re λ", abs(rate / lam.real - 1) < 0.05,
      f"simulado {rate:.4f}, raíz {lam.real:.4f}")

print(f"\n{sum(results)}/{len(results)} comprobaciones superadas  (integrador: {delta.BACKEND})")
if not all(results):
    raise SystemExit(1)
