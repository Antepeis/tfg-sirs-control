"""
fig_cap2.py — Figuras 2_* = capítulo 3 de la memoria (control de contactos SIN retraso).

Uso:  python fig_cap2.py

Planta: delta, R0 = 3, τ = 11, u_max = 0.7. Ley u = sat[0,u_max][u0 + κ(i/i0* - 1)].
Capacidad H = 2 i* (sensibilidad H = 1.5 i*). Diseño ilustrativo: κ = 0.45 y la menor
base con techo i_B <= H (la elección de κ se discute con el retraso, en el capítulo 4).
Guarda figuras en figures/ y números en data/results_cap2.txt.
"""
import os, warnings
warnings.filterwarnings("ignore")
import numpy as np
import matplotlib.pyplot as plt
import style
from model import Delta, endemic, controlled, ceiling, u0_for_H
import stability as st
import delta

style.apply(); P = style.PALETTE
R0, TAU, UMAX = 3.0, 11.0, 0.7
H_MAIN, H_SENS = 2.0, 1.5                       # en unidades de i*
D = Delta(TAU)
_, I_STAR, _ = endemic(R0, TAU)
KAPPA = 0.45                                    # diseño de referencia
U0 = float(np.ceil(u0_for_H(R0, TAU, KAPPA, H_MAIN * I_STAR) * 100) / 100)
OUT, DATA = "figures", "data"
LOG = []


def note(msg):
    print(msg); LOG.append(msg)


def save(fig, name):
    fig.savefig(f"{OUT}/{name}.pdf"); fig.savefig(f"{OUT}/{name}.png"); plt.close(fig)


def ctrl(u0, kappa, theta=0.0):
    _, i0, _ = controlled(R0, TAU, u0)
    return delta.params(R0, TAU, u0, kappa, i0, UMAX, theta=theta)


# ------------------------------------------------------------------ 2.1
def fig_eradication(cyc):
    """Erradicar frente a estabilizar: las dos políticas activas durante el mismo tiempo y levantadas a la vez."""
    from scipy.signal import find_peaks
    t_on, Dur, Tpost = cyc["t_ref"], 100.0, 160.0
    pe = delta.params(R0, TAU, u0=0.7, kappa=0.0, i0=1.0, umax=1.0, t_on=t_on, t_off=t_on + Dur)
    t, s, i, u = delta.simulate(pe, t_on + Dur + Tpost)
    t2, s2, i2, u2 = delta.simulate(dict(ctrl(U0, KAPPA), t_on=t_on, t_off=t_on + Dur), t_on + Dur + Tpost)
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(7.2, 5.6), sharex=True,
                                 gridspec_kw=dict(height_ratios=[1.6, 1]))
    w = t >= t_on - 25
    for a in (a1, a2):
        a.axvspan(0, Dur, color=P["gray"], alpha=0.12)
    a1.text(Dur / 2, 9, "medidas activas", ha="center", color=P["gray"], fontsize=10)
    a1.semilogy(t[w] - t_on, i[w] / I_STAR, color=P["crimson"], lw=1.6, label="erradicar: $u=0.7$")
    a1.semilogy(t2[w] - t_on, i2[w] / I_STAR, color=P["blue"], lw=1.6, label=rf"estabilizar: $u_0={U0:.2f}$, $\kappa={KAPPA:.2f}$")
    from matplotlib.transforms import blended_transform_factory as _btf
    tr1, tr2 = _btf(a1.transAxes, a1.transData), _btf(a2.transAxes, a2.transData)
    a1.axhline(H_MAIN, color=P["ink"], ls=(0, (5, 3)), lw=1); a1.text(1.01, H_MAIN * 1.3, "$H$", transform=tr1, va="bottom")
    a1.axhline(1, color=P["gray"], ls=":", lw=1); a1.text(1.01, 0.75, r"$i^\ast$", color=P["gray"], transform=tr1, va="top")
    a1.set_ylim(1e-12, 30); a1.set_ylabel(r"$i/i^\ast$"); a1.legend(loc="lower right", fontsize=10)
    a2.plot(t[w] - t_on, s[w], color=P["crimson"], lw=1.6)
    a2.plot(t2[w] - t_on, s2[w], color=P["blue"], lw=1.6)
    a2.axhline(1 / R0, color=P["gray"], ls=":", lw=1); a2.text(1.01, 1 / R0, r"$1/\mathcal{R}_0$", ha="left", va="center", color=P["gray"], transform=tr2)
    a2.set_ylim(0, 1.05); a2.set_ylabel("$s$"); a2.set_xlabel(r"tiempo desde el inicio de las medidas (periodos infecciosos)")
    a2.set_xlim(-25, Dur + Tpost)
    save(fig, "2_1_erradicar_vs_estabilizar")
    after = t > t_on + Dur
    note(f"[2.1] erradicar: s llega a {s[(t > t_on) & (t < t_on + Dur)].max():.3f}; al levantar, rebrote de pico "
         f"{i[after].max() / I_STAR:.2f} i* a los {t[after][np.argmax(i[after])] - t_on - Dur:.0f} periodos "
         f"(fórmula SIR: {(1 - (1 + np.log(R0)) / R0) / I_STAR:.2f} i*)")
    pk, _ = find_peaks(i2[after]); pv = i2[after][pk] / I_STAR; tv = t2[after][pk] - t_on - Dur
    k = int(np.argmax(pv > H_MAIN))
    note("[2.1] estabilizar y levantar: olas " + ", ".join(f"{v:.2f}" for v in pv[:6]) +
         f" i*; la primera que supera H es la n.º {k + 1}, a los {tv[k]:.0f} periodos")


# ------------------------------------------------------------------ 2.2
def fig_curve_H():
    """Base mínima que garantiza H (techo i_B <= H) frente a la ganancia, con la
    frontera de estabilidad κ = κ_min(u0)."""
    ks = np.linspace(0.02, 1.0, 140)
    uH = {H: np.array([u0_for_H(R0, TAU, k, H * I_STAR) for k in ks]) for H in (H_MAIN, H_SENS)}
    us = np.linspace(0.0, 0.5, 60)
    km = np.array([st.kappa_min(R0, D, u) for u in us])
    uf = np.linspace(0.40, 0.55, 301)
    u_free = uf[np.argmax([st.kappa_star(R0, D, u)[0] <= 0 for u in uf])]   # la base sola estabiliza
    fig, ax = plt.subplots(figsize=(6.6, 4.6))
    u_stab = np.interp(ks, km[::-1], us[::-1], right=0.0)   # menor base con κ > κ_min(u0)
    ax.fill_between(ks, np.maximum(uH[H_MAIN], u_stab), 0.6, color=P["blue"], alpha=0.12,
                    label=r"techo por debajo de $H=2i^\ast$")
    ax.plot(ks, uH[H_MAIN], color=P["blue"], lw=2, label=r"base mínima, $H=2i^\ast$")
    ax.plot(ks, uH[H_SENS], color=P["blue"], lw=1.4, ls=(0, (5, 3)), label=r"base mínima, $H=1.5i^\ast$")
    sel = us < u_free
    ax.plot(km[sel], us[sel], color=P["crimson"], lw=2, label=r"estabilidad: $\kappa=\kappa_{\mathrm{mín}}(u_0)$")
    ax.plot([KAPPA], [U0], "o", ms=7, mfc=P["gold"], mec=P["ink"], mew=0.8, zorder=5)
    ax.annotate("diseño de\nreferencia", xy=(KAPPA, U0), xytext=(0.27, 0.035), ha="left",
                fontsize=10, arrowprops=dict(arrowstyle="-", lw=0.8))
    ax.axhline(u_free, color=P["gray"], ls=":", lw=1)
    ax.text(0.3, u_free + 0.012, f"la base sola estabiliza ($u_0\\approx{u_free:.2f}$)", ha="left", color=P["gray"], fontsize=9.5)
    ax.set_xlim(0, 1.0); ax.set_ylim(0, 0.6)
    ax.set_xlabel(r"ganancia $\kappa$"); ax.set_ylabel(r"base $u_0$")
    ax.legend(loc="center right", bbox_to_anchor=(1.0, 0.6), fontsize=9.5)
    save(fig, "2_2_curva_H")
    note("[2.2] base mínima para H = 2 i*: " + ", ".join(f"κ={k:.2f}→{u0_for_H(R0, TAU, k, H_MAIN * I_STAR):.3f}"
                                                         for k in (0.2, 0.3, 0.45, 0.7))
         + f"; la base sola estabiliza desde u0 ≈ {u_free:.2f}")


# ------------------------------------------------------------------ 2.3
def fig_transients():
    """Transitorios del diseño sin retraso desde 8 fases del ciclo, con i_B y H."""
    o = delta.switch_on_batch(R0, TAU, [(U0, KAPPA, 0.0)], nphase=8, T_after=250, umax=UMAX, keep_every=10)
    t, tr, i0 = o["t"], o["trace"][0], o["i0"][0, 0]
    iB = ceiling(R0, TAU, U0, KAPPA)
    cmap = plt.get_cmap("viridis")
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(7.2, 5.6), sharex=True, gridspec_kw=dict(height_ratios=[1.6, 1]))
    us = []
    for k, i in enumerate(tr):
        c = cmap(k / len(tr))
        u = np.clip(U0 + KAPPA * (i / i0 - 1), 0, UMAX); us.append(u)
        a1.plot(t, i / I_STAR, color=c, lw=1.1)
        a2.plot(t, u, color=c, lw=1.1)
    a1.axhline(H_MAIN, color=P["ink"], ls=(0, (5, 3)), lw=1); a1.text(248, H_MAIN + 0.12, "$H$", ha="right")
    a1.axhline(iB / I_STAR, color=P["crimson"], ls=":", lw=1.1); a1.text(200, iB / I_STAR - 0.35, r"techo $i_B$", color=P["crimson"])
    a1.axhline(i0 / I_STAR, color=P["gray"], ls=":", lw=1); a1.text(248, i0 / I_STAR + 0.12, r"$i_0^\ast$", ha="right", color=P["gray"])
    a1.set_ylabel(r"$i/i^\ast$"); a1.set_ylim(0, 5.8)
    a2.axhline(U0, color=P["gray"], ls=":", lw=1); a2.axhline(UMAX, color=P["crimson"], ls=":", lw=1)
    a2.axhline(1 - 1 / R0, color=P["ink"], ls=(0, (2, 2)), lw=0.8)
    a2.text(248, UMAX + 0.03, r"$u_{\mathrm{máx}}$", ha="right", color=P["crimson"]); a2.text(248, U0 + 0.03, "$u_0$", ha="right", color=P["gray"])
    a2.text(248, 1 - 1 / R0 - 0.08, r"$1-1/\mathcal{R}_0$", ha="right", fontsize=9.5)
    a2.set_ylim(0, 0.8); a2.set_ylabel("$u$")
    a2.set_xlabel("tiempo desde que se activa el control (periodos infecciosos)"); a2.set_xlim(0, 250)
    save(fig, "2_3_transitorios")
    us = np.array(us)
    settle = []
    for i in tr:
        late = np.where(np.abs(i / i0 - 1) > 0.05)[0]
        settle.append(t[late[-1]] if len(late) else 0.0)
    note(f"[2.3] diseño u0 = {U0:.2f}, κ = {KAPPA:.2f}: techo i_B = {iB / I_STAR:.3f} i*, consigna i0* = {i0 / I_STAR:.3f} i*; "
         f"κ_min = {st.kappa_min(R0, D, U0):.3f}; Re λ = {st.dominant(R0, D, U0, KAPPA).real:.4f}")
    note(f"[2.3] olas nuevas {o['new_peak'].min() / I_STAR:.2f}–{o['new_peak'].max() / I_STAR:.2f} i* (≤ i_B); "
         f"asentamiento al 5 % en {min(settle):.0f}–{max(settle):.0f}; "
         f"tiempo con u = 0: {100 * np.mean(us <= 1e-9):.1f} %; con u = u_max: {100 * np.mean(us >= UMAX - 1e-9):.1f} %")


# ------------------------------------------------------------------ main
if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True); os.makedirs(DATA, exist_ok=True)
    cyc = delta.free_cycle(R0, TAU)
    note(f"[ciclo] integrador {delta.BACKEND}; periodo {cyc['P']:.2f}; pico {cyc['peak'] / I_STAR:.2f} i*; "
         f"valle {cyc['trough'] / I_STAR:.4f} i*; <i> = {cyc['mean'] / I_STAR:.3f} i*")
    ks, w = st.kappa_star(R0, D)
    note(f"[lineal] sin base: κ* = {ks:.4f} (ω = {w:.3f})")
    fig_eradication(cyc); print("2.1 ok")
    fig_curve_H(); print("2.2 ok")
    fig_transients(); print("2.3 ok")
    with open(f"{DATA}/results_cap2.txt", "w", encoding="utf-8") as f:
        f.write("\n".join(LOG) + "\n")
    print(f"figuras en {OUT}/, números en {DATA}/results_cap2.txt")
