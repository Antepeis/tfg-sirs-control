"""
claims.py — Recalcula las cifras que cita la memoria y las compara con el valor del texto.

Uso:  python claims.py            (unos minutos; usa los barridos de data/ si existen)
      python claims.py --largo    (añade las simulaciones de 3000 periodos de la coexistencia)

Cada línea muestra el apartado de la memoria, la afirmación, el valor del texto y el calculado,
con OK si coinciden dentro de la tolerancia indicada y REVISAR si no.
Los barridos de los mapas (data/*.npz) los generan fig_cap1.py y fig_cap3.py.
"""
import os, sys, warnings
warnings.filterwarnings("ignore")
import numpy as np
from scipy.optimize import brentq
from model import Delta, endemic, controlled, ceiling, u0_for_H
import stability as st
import delta

R0, TAU, UMAX = 3.0, 11.0, 0.7
D = Delta(TAU)
_, I_STAR, B = endemic(R0, TAU)
U0, KAPPA = 0.14, 0.45                       # diseño de referencia
LARGO = "--largo" in sys.argv
rows = []


def claim(sec, text, expected, value, tol, fmt="{:.3g}"):
    ok = abs(value - expected) <= tol
    rows.append(ok)
    print(f"[{'OK     ' if ok else 'REVISAR'}] {sec:5s} {text}: texto {fmt.format(expected)}, calculado {fmt.format(value)}")


def info(sec, text):
    print(f"[  ·    ] {sec:5s} {text}")


def cuts(u0, kappa):
    """Cortes de la circunferencia de controles con la curva de la planta (apartado 4.1):
    frecuencias ω_j, giros ϑ_j (grados) y retrasos ϑ_j/ω_j."""
    _, _, b0 = controlled(R0, TAU, u0) if u0 > 0 else (None, None, B)
    kp = kappa / (1 - u0)
    P = lambda w: -w**2 + 1j * b0 * w + b0 * (1 - D.transfer(1j * w))
    ws = st._brackets(lambda w: kp * w - np.abs(P(w)), 1e-4, kp + 2 * np.sqrt(b0) + 1)
    ang = [((np.pi / 2 - np.angle(-P(w))) % (2 * np.pi)) for w in ws]
    return [(w, np.degrees(a), a / w) for w, a in zip(ws, ang)]


# ===================================================================== capítulo 2
print("\n--- Capítulo 2: modelo, inestabilidad y planta")
claim("2.5", "frontera del núcleo delta, τ* para R0 = 3", 5.5, st.hopf_tau_delta(3.0), 0.05)
claim("2.6", "τ* para R0 = 1.6", 11.0, st.hopf_tau_delta(1.6), 0.2)
claim("2.6", "τ* se aplana en torno a 4.6 (R0 = 5)", 4.6, st.hopf_tau_delta(5.0), 0.05)
taus = np.linspace(4.0, 40.0, 361)
re8 = np.array([st.dominant_erlang(R0, 8, t).real for t in taus])
claim("2.5", "Erlang n = 8: sin ventana inestable (máx. Re λ < 0)", 1.0, float(re8.max() < 0), 0)
re11 = np.array([st.dominant_erlang(R0, 11, t).real for t in taus])
claim("2.5", "Erlang n = 11: sin ventana (n = 12 es el orden mínimo)", 1.0, float(re11.max() < 0), 0)
g12 = lambda t: st.dominant_erlang(R0, 12, t).real
re12 = np.array([g12(t) for t in taus]); k = np.where(np.diff(np.sign(re12)))[0]
w12 = [brentq(g12, taus[j], taus[j + 1]) for j in k]
claim("2.5", "Erlang n = 12: la ventana se abre en", 11.9, w12[0], 0.1)
claim("2.5", "Erlang n = 12: la ventana se cierra en", 17.5, w12[1], 0.1)
lam = st.dominant(R0, D)
claim("2.6", "tasa de crecimiento de la planta σ", 0.041, lam.real, 0.0005)
claim("2.6", "cada ola es ~1.8 veces la anterior, e^{2πσ/ω}", 1.8, np.exp(2 * np.pi * lam.real / lam.imag), 0.05)
claim("2.6", "periodo del modo lineal ~15", 15.0, 2 * np.pi / lam.imag, 0.5)
if os.path.exists("data/mapa_regimenes.npz"):
    z = np.load("data/mapa_regimenes.npz")
    claim("2.6", "máximo de σ en el mapa (R0, τ)", 0.042, z["sig"].max(), 0.0005)
cyc = delta.free_cycle(R0, TAU)
claim("2.6", "periodo del ciclo límite ~17", 17.0, cyc["P"], 0.5)
claim("2.6", "media del ciclo = i*  (en unidades de i*)", 1.0, cyc["mean"] / I_STAR, 0.01)
claim("2.6", "los máximos del ciclo superan 5 i*", 1.0, float(cyc["peak"] / I_STAR > 5), 0)
info("2.6", f"pico del ciclo {cyc['peak'] / I_STAR:.2f} i*, valle {cyc['trough'] / I_STAR:.1e} i*")

# ===================================================================== capítulo 3
print("\n--- Capítulo 3: control sin retraso")
claim("3.1", "umbral de erradicación 1 - 1/R0", 2 / 3, 1 - 1 / R0, 1e-12)
imax = 1 - (1 + np.log(R0)) / R0
claim("3.1", "rebrote tras erradicar: pico SIR > 5 i*", 1.0, float(imax / I_STAR > 5), 0)
us = np.linspace(0.40, 0.55, 301)
u_free = us[np.argmax([st.kappa_star(R0, D, u)[0] <= 0 for u in us])]
claim("3.1", "la medida constante estabiliza desde u0 ≈ 0.46", 0.46, u_free, 0.005)
claim("3.1", "... es decir, R0' ≈ 1.6", 1.6, R0 * (1 - u_free), 0.02)
# figura 2_1: las dos políticas, activas 100 periodos y levantadas a la vez
from scipy.signal import find_peaks
_, i0r, _ = controlled(R0, TAU, U0)
t_on, Dur, Tpost = cyc["t_ref"], 100.0, 160.0
te, se, ie, _ = delta.simulate(delta.params(R0, TAU, u0=0.7, kappa=0.0, i0=1.0, umax=1.0,
                                            t_on=t_on, t_off=t_on + Dur), t_on + Dur + Tpost)
ts, ss, is_, _ = delta.simulate(delta.params(R0, TAU, U0, KAPPA, i0r, UMAX, t_on=t_on, t_off=t_on + Dur),
                                t_on + Dur + Tpost)
ae, as_ = te > t_on + Dur, ts > t_on + Dur
claim("3.1", "erradicar: s llega a ~1 mientras dura la medida", 1.0, se[(te > t_on) & (te < t_on + Dur)].max(), 0.005)
claim("3.1", "erradicar y levantar: rebrote de más de cinco veces i*", 1.0, float(ie[ae].max() / I_STAR > 5), 0)
t_reb = te[ae][np.argmax(ie[ae])] - t_on - Dur
claim("3.1", "... con su pico a ~10 periodos de levantar la medida", 10, t_reb, 1, "{:.0f}")
pk2, _ = find_peaks(is_[as_]); pv = is_[as_][pk2] / I_STAR; tv = ts[as_][pk2] - t_on - Dur
k_H = int(np.argmax(pv > 2.0))
claim("3.1", "estabilizar y levantar: la primera ola por encima de H es la cuarta", 4, k_H + 1, 0, "{:.0f}")
claim("3.1", "... a unos cincuenta periodos de levantar la medida", 50, tv[k_H], 3, "{:.0f}")
claim("3.1", "... mucho después que el rebrote", 1.0, float(tv[k_H] > 3 * t_reb), 0)
claim("3.3", "base que exige el techo con κ = 0.2: un tercio", 1 / 3, u0_for_H(R0, TAU, 0.2, 2 * I_STAR), 0.01)
claim("3.3", "base que exige el techo con κ = 0.45 (diseño de referencia)", 0.14, u0_for_H(R0, TAU, 0.45, 2 * I_STAR), 0.005)
claim("3.3", "base nula para κ ≥ 2/3", 0.0, u0_for_H(R0, TAU, 2 / 3 + 1e-6, 2 * I_STAR), 1e-6)
claim("3.4", "techo del diseño de referencia i_B (en i*)", 1.99, ceiling(R0, TAU, U0, KAPPA) / I_STAR, 0.005)
claim("3.4", "la ganancia es casi el triple de la mínima", 3.0, KAPPA / st.kappa_min(R0, D, U0), 0.3)
o = delta.switch_on_batch(R0, TAU, [(U0, KAPPA, 0.0)], nphase=8, T_after=250, umax=UMAX, keep_every=10)
t, tr, i0 = o["t"], o["trace"][0], o["i0"][0, 0]
pk = o["new_peak"].max()
claim("3.4", "ola nueva más alta (en i*)", 1.74, pk / I_STAR, 0.01)
u_pk = np.clip(U0 + KAPPA * (pk / i0 - 1), 0, UMAX)
claim("3.4", "susceptibles en ese máximo, ~3/4 (R0 (1-u) s = 1)", 0.75, 1 / (R0 * (1 - u_pk)), 0.03)
settle = [t[np.where(np.abs(i / i0 - 1) > 0.05)[0][-1]] for i in tr]
claim("3.4", "asentamiento más corto (periodos infecciosos)", 60, min(settle), 3, "{:.0f}")
claim("3.4", "asentamiento más largo (periodos infecciosos)", 72, max(settle), 3, "{:.0f}")
uu = np.clip(U0 + KAPPA * (np.array(tr) / i0 - 1), 0, UMAX)
claim("3.4", "fracción del tiempo con el recorte inferior activo (%)", 5, 100 * np.mean(uu <= 1e-9), 2, "{:.1f}")
kk = [0.25, 0.4, 0.55, 0.7, 0.85, 1.0]
dd = [(u0_for_H(R0, TAU, k, 2 * I_STAR), k, 0.0) for k in kk]
oc = delta.switch_on_batch(R0, TAU, dd, nphase=8, T_after=500, umax=UMAX)
conv = bool(np.all(oc["dev"].max(1) < 0.05)); under = bool(np.all(oc["new_peak"].max(1) / I_STAR <= 2.0))
claim("3.4", "toda la curva (κ = 0.25…1, base del techo) converge", 1.0, float(conv), 0)
claim("3.4", "... y ninguna ola nueva alcanza H", 1.0, float(under), 0)

# ===================================================================== capítulo 4
print("\n--- Capítulo 4: control con retraso (el texto no lleva cifras: se comprueban las de las figuras)")
c = cuts(U0, KAPPA); c.sort(key=lambda r: r[2])
claim("4.1", "margen del diseño de referencia θc", 3.1, st.theta_c(R0, D, U0, KAPPA), 0.05)
claim("4.1", "corte que fija el margen: ω", 0.54, c[0][0], 0.01)
claim("4.1", "... giro (grados)", 95, c[0][1], 2, "{:.0f}")
claim("4.1", "segundo corte: ω", 0.31, c[1][0], 0.01)
claim("4.1", "... giro (grados)", 268, c[1][1], 3, "{:.0f}")
claim("4.1", "... retraso (periodos infecciosos)", 15, c[1][2], 0.5, "{:.1f}")
claim("4.1", "margen con κ = 0.3", 2.6, st.theta_c(R0, D, U0, 0.3), 0.05)
c6 = min(cuts(U0, 0.6), key=lambda r: r[2])
claim("4.1", "κ = 0.6: frecuencia del corte que fija el margen", 0.93, c6[0], 0.01)
claim("4.1", "κ = 0.6: giro (grados)", 92, c6[1], 2, "{:.0f}")
claim("4.1", "κ = 0.6: margen", 1.7, c6[2], 0.05)
kg = np.linspace(0.2, 1.0, 801); thg = np.array([st.theta_c(R0, D, U0, k) for k in kg])
jump = kg[np.argmin(np.diff(thg))]
claim("4.1", "caída brusca del margen hacia κ ≈ 0.47", 0.47, jump, 0.005)
win = kg[thg >= 2.0]
claim("4.1", "ganancias que toleran θ = 2: extremo inferior", 0.22, win.min(), 0.01)
claim("4.1", "... extremo superior", 0.50, win.max(), 0.01)
claim("4.2", "escala no lineal 1/(R0 - 1)", 0.5, 1 / (R0 - 1), 1e-12)
claim("4.2", "escala lineal 1/ω del corte que fija el margen, ~2", 2.0, 1 / c[0][0], 0.2)
if os.path.exists(f"data/mapa_u0_{U0:.2f}_fino.npz"):
    z = np.load(f"data/mapa_u0_{U0:.2f}_fino.npz"); ths = z["ths"]
    def tol(mask):
        bad = np.where(~mask)[0]
        return ths[-1] if len(bad) == 0 else (ths[bad[0] - 1] if bad[0] > 0 else np.nan)
    j = int(np.argmin(np.abs(z["ks"] - KAPPA)))
    claim("4.2", "diseño de referencia: respeta H y converge hasta θ ≈ 0.3", 0.3, tol(z["conv"][j] & z["okH"][j]), 0.06)
    cm = np.array([tol(z["conv"][q]) for q in range(len(z["ks"]))])
    claim("4.2", "el intervalo de convergencia se cierra hacia θ ≈ 2 (último θ de la rejilla)", 2.0, np.nanmax(cm), 0.11)
# figura 16: la franja gris bajo el margen es convergencia lenta cerca de la ganancia mínima y coexistencia con ganancias intermedias
r5 = delta.switch_on_batch(R0, TAU, [(U0, 0.2, 1.3), (U0, 0.3, 2.0), (U0, KAPPA, 2.8)], nphase=8, T_after=500.0, umax=UMAX)
r25 = delta.switch_on_batch(R0, TAU, [(U0, 0.2, 1.3), (U0, 0.3, 2.0), (U0, KAPPA, 2.8)], nphase=8, T_after=2500.0, umax=UMAX)
claim("4.2", "κ = 0.2, θ = 1.3 (bajo el margen): no converge en 500 periodos...", 1.0, float(r5["dev"][0].max() > 0.05), 0)
claim("4.2", "... pero sí en 2500 (convergencia lenta)", 1.0, float(r25["dev"][0].max() < 0.05), 0)
claim("4.2", "κ = 0.3, θ = 2 y κ = 0.45, θ = 2.8: la oscilación sigue tras 2500 periodos (coexistencia)", 1.0,
      float(np.all(r25["dev"][1:].max(1) > 1.0)), 0)
claim("4.1", "con una base que estabiliza la planta (u0 = 0.55) y κ = 0.02, el margen es infinito", 1.0,
      float(np.isinf(st.theta_c(R0, D, 0.55, 0.02))), 0)
if LARGO:
    r = delta.switch_on_batch(R0, TAU, [(U0, KAPPA, 2.2), (U0, KAPPA, 2.6)], nphase=2, T_after=3000.0)
    claim("4.2", "coexistencia: con θ = 2.2 la oscilación sigue tras 3000 periodos (máx |i/i0-1|)", 4.5, r["dev"][0].max(), 0.3)
    claim("4.2", "... y con θ = 2.6", 4.7, r["dev"][1].max(), 0.3)
else:
    info("4.2", "coexistencia (simulaciones de 3000 periodos): python claims.py --largo")
if os.path.exists("data/diseno_completo_fino.npz"):
    import fig_cap3 as f3
    z = f3.design_sweep(False)
    rows_no = f3.near_optimal(z)
    u0s = {round(r[0], 2): r[1] for r in rows_no}
    for th, val in ((0.3, 0.0), (0.4, 0.08), (0.5, 0.20), (0.6, 0.28), (1.0, 0.37), (2.0, 0.44)):
        claim("4.3", f"base mínima con θ = {th}", val, u0s[th], 0.005, "{:.2f}")
    win = {round(r[0], 2): (r[4], r[5]) for r in rows_no}
    claim("4.3", "ventana casi óptima con θ = 0.6: de 0.2", 0.20, win[0.6][0], 0.005, "{:.2f}")
    claim("4.3", "... a 1.6", 1.60, win[0.6][1], 0.005, "{:.2f}")
    claim("4.3", "ventana casi óptima con θ = 1: de 0.08", 0.08, win[1.0][0], 0.005, "{:.2f}")
    claim("4.3", "... a 0.32", 0.32, win[1.0][1], 0.005, "{:.2f}")
    claim("4.3", "ventana casi óptima con θ = 2: de 0.04", 0.04, win[2.0][0], 0.005, "{:.2f}")
    claim("4.3", "... a 0.12", 0.12, win[2.0][1], 0.005, "{:.2f}")
    us_, ks_, tol_ = z["us"], z["ks"], z["tol"]; dth = float(np.diff(z["ths"]).mean())
    a0 = np.where(tol_[:, 0] >= 0)[0][0]
    claim("4.3", "reducción constante (κ = 0) que cumple la especificación", 0.49, us_[a0], 0.005, "{:.2f}")
    a, b = int(np.argmin(abs(us_ - U0))), int(np.argmin(abs(ks_ - KAPPA)))
    claim("4.3", "retraso admisible del diseño de referencia", 0.3, tol_[a, b], 0.005, "{:.1f}")
    for kq, sim, cei in ((0.2, 0.23, 1 / 3), (0.44, 0.06, 0.14)):
        bq = int(np.argmin(abs(ks_ - kq)))
        claim("4.3", f"frontera sin retraso simulada, κ = {kq:g}", sim, us_[np.where(tol_[:, bq] >= 0)[0][0]], 0.005, "{:.2f}")
    bz = np.where(tol_[0] >= 0)[0][0]
    claim("4.3", "la base nula basta sin retraso desde κ ≈ 0.62", 0.62, ks_[bz], 0.005, "{:.2f}")
    # cota cerrada del techo con retraso: θ_g = ln(H/i_B)/(R0 - 1)
    tg = np.array([[f3.theta_g(u, k) if k > 0 else -np.inf for k in ks_] for u in us_])
    claim("4.2", "el diseño de referencia no tiene retraso garantizado (θ_g ≈ 0)", 0.0, f3.theta_g(U0, KAPPA), 0.005, "{:.3f}")
    dib = (tg > 0) & (tg <= 0.3)                       # curvas dibujadas en la figura 3_6
    claim("4.3", "en el rango dibujado ningún diseño falla antes de su θ_g", 1.0,
          float(np.all(tol_[dib] + dth - 1e-9 >= tg[dib])), 0)
    fal = (tg > 0) & (tol_ >= 0) & (tol_ + dth - 1e-9 < tg)
    claim("4.3", "los que fallan antes de θ_g (todos con θ_g > 0.3) están en la esquina u0 ≥ 0.45, κ ≥ 0.9", 1.0,
          float(np.all(us_[np.argwhere(fal)[:, 0]] >= 0.45) and np.all(ks_[np.argwhere(fal)[:, 1]] >= 0.9) and tg[fal].min() > 0.3), 0)
    lim = np.log(2.0) / (R0 - 1)                       # sin base y ganancia ilimitada: i_B -> i*
    claim("4.3", "límite de la garantía sin base, ln(H/i*)/(R0 - 1), cerca del umbral simulado [0.3, 0.4)", 1.0,
          float(0.3 <= lim < 0.4 and u0s[0.3] == 0.0 and u0s[0.4] > 0), 0)
    # los que fallan antes de θ_g no superan H: dejan de converger al alcanzar su margen lineal, menor que θ_g
    tcf = np.array([st.theta_c(R0, D, us_[p], ks_[q]) for p, q in np.argwhere(fal)])
    tlf = tol_[fal]
    claim("4.3", "... y en todos ellos θc < θ_g y la tolerancia simulada es θc a un paso de la rejilla", 1.0,
          float(np.all(tcf < tg[fal]) and np.all(tlf <= tcf + 1e-9) and np.all(tcf < tlf + dth + 0.01)), 0)   # junto al margen la convergencia es muy lenta
    # ganancias por encima del barrido, sin base: la base nula sigue admisible con θ = 0.4, no con θ = 0.45
    thq = np.round(np.arange(0.0, 0.451, 0.05), 2)
    for kq in (5.0, 10.0):
        r = delta.switch_on_batch(R0, TAU, [(0.0, kq, th) for th in thq], nphase=8, T_after=500.0, umax=UMAX)
        okq = (r["dev"].max(1) < 0.05) & (r["new_peak"].max(1) / I_STAR <= 2.0)
        adm = thq[np.argmin(okq)] - 0.05 if not okq.all() else thq[-1]
        claim("4.3", f"base nula con κ = {kq:g}: admisible hasta θ = 0.40 (pie de la figura 18)", 0.40, adm, 0.005, "{:.2f}")
    # la reducción constante 0.49 frente a 0.46: con 0.47 y 0.48 las olas respetan H, pero la convergencia es lenta
    r5 = delta.switch_on_batch(R0, TAU, [(0.47, 0.0, 0.0), (0.48, 0.0, 0.0)], nphase=8, T_after=500.0, umax=UMAX)
    r3 = delta.switch_on_batch(R0, TAU, [(0.47, 0.0, 0.0), (0.48, 0.0, 0.0)], nphase=8, T_after=3000.0, umax=UMAX)
    claim("4.3", "reducción constante 0.47 y 0.48: ninguna ola nueva supera H", 1.0,
          float(np.all(r5["new_peak"].max(1) / I_STAR < 2.0)), 0)
    claim("4.3", "... no convergen en 500 periodos", 1.0, float(np.all(r5["dev"].max(1) > 0.05)), 0)
    claim("4.3", "... y sí en 3000", 1.0, float(np.all(r3["dev"].max(1) < 0.05)), 0)
    lw = st.dominant(R0, D, 0.48, 0.0)
    claim("4.3", "un cuarto del periodo de la oscilación lenta (u0 = 0.48) supera el mayor retraso estudiado, 3", 1.0,
          float(2 * np.pi / lw.imag / 4 > 3.0), 0)

print(f"\n{sum(rows)}/{len(rows)} cifras coinciden con el texto.")
