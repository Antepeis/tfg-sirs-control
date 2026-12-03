"""
fig_cap1.py — Figuras 1_* = capítulo 2 de la memoria (modelo, inestabilidad del equilibrio y planta).

Uso:  python fig_cap1.py        (guarda PDF y PNG en figures/)
Parámetros de referencia: R0 = 3; τ y n según la figura; H = 2 i* en la 1.9.
"""
import os, warnings
warnings.filterwarnings("ignore")
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, LogNorm
from matplotlib.cm import ScalarMappable
from scipy.integrate import solve_ivp
import style
from model import SIRS, Erlang, Exponential, Delta, endemic
import stability as st
import delta

style.apply()
P = style.PALETTE
OUT = "figures"
NMAP = LinearSegmentedColormap.from_list("nmap", [P["gray"], P["blue"], P["crimson"]])


def save(fig, name):
    fig.savefig(f"{OUT}/{name}.pdf"); fig.savefig(f"{OUT}/{name}.png"); plt.close(fig)


def traj(m, y0, tmax, nt=6000):
    sol = solve_ivp(m.rhs, (0, tmax), y0, t_eval=np.linspace(0, tmax, nt), rtol=1e-8, atol=1e-11)
    return sol.y[0], sol.y[1]


# ------------------------------------------------------------------ 1.1
def fig_kernels():
    """Familia de Erlang a media fija: densidad y supervivencia, del exponencial a la delta."""
    a = np.linspace(1e-3, 3.5, 600); mean = 1.0
    ks = [(Erlang(1, mean), P["gray"], r"$n=1$ (exponencial)"), (Erlang(4, mean), P["blue"], r"$n=4$"),
          (Erlang(16, mean), P["crimson"], r"$n=16$")]
    fig, (axL, axR) = plt.subplots(1, 2, figsize=(8.2, 3.1))
    for k, c, lab in ks:
        axL.plot(a, k.density(a), color=c, lw=1.8, label=lab)
        axR.plot(a, k.survival(a), color=c, lw=1.8, label=lab)
    top = axL.get_ylim()[1]
    axL.annotate("", xy=(mean, top * 0.92), xytext=(mean, 0), arrowprops=dict(arrowstyle="-|>", color=P["ink"], lw=2))
    axL.text(mean + 0.08, top * 0.86, "delta", color=P["ink"], fontsize=11)
    axR.plot([0, mean, mean, 3.5], [1, 1, 0, 0], color=P["ink"], lw=1.6, ls=(0, (5, 3)), label="delta")
    axL.set_xlabel(r"edad de inmunidad $a/\tau$"); axL.set_ylabel(r"densidad $\tau f_R$")
    axR.set_xlabel(r"edad de inmunidad $a/\tau$"); axR.set_ylabel(r"supervivencia $\Phi_R$")
    axR.legend(fontsize=9.5)
    save(fig, "1_01_nucleos")


# ------------------------------------------------------------------ 1.2
def fig_sir_phase():
    """SIR: curvas de nivel de V = s + i - ln(s)/R0; la epidemia desde s≈1 da una sola ola."""
    from scipy.optimize import brentq
    R0 = 2.5
    s = np.linspace(1e-3, 1.02, 600); S, I = np.meshgrid(s, s); Vf = I + S - np.log(S) / R0
    Vf = np.ma.masked_where(S + I > 1, Vf)
    fig, ax = plt.subplots(figsize=(6.0, 4.2))
    ax.contour(S, I, Vf, levels=[0.80, 0.88, 0.94, 0.98], colors=[P["blue"]], linewidths=0.9, alpha=0.55)
    ax.axvline(1 / R0, color=P["ink"], ls=(0, (5, 3)), lw=1.0)
    ax.text(1 / R0 + 0.012, 0.44, r"$s=1/\mathcal{R}_0$", color=P["ink"], fontsize=11.5)
    ax.plot([0, 1], [1, 0], color=P["gray"], ls=":", lw=1)
    sol = solve_ivp(lambda t, y: [-R0 * y[0] * y[1], (R0 * y[0] - 1) * y[1]], (0, 80), [1 - 1e-4, 1e-4],
                    t_eval=np.linspace(0, 80, 4000), rtol=1e-9, atol=1e-12)
    ax.plot(sol.y[0], sol.y[1], color=P["crimson"], lw=2.0)
    k = int(np.argmin(np.abs(sol.y[0] - 0.7)))
    ax.annotate("", xy=(sol.y[0][k + 3], sol.y[1][k + 3]), xytext=(sol.y[0][k - 3], sol.y[1][k - 3]),
                arrowprops=dict(arrowstyle="-|>,head_width=0.4,head_length=0.8", color=P["crimson"], lw=1.6))
    i_max = 1 - (1 + np.log(R0)) / R0
    ax.plot([1 / R0], [i_max], "o", ms=6, mfc=P["crimson"], mec="white", mew=1)
    ax.text(1 / R0 + 0.02, i_max + 0.015, r"$i_{\mathrm{máx}}$", color=P["crimson"], fontsize=12)
    s_inf = brentq(lambda x: x - np.log(x) / R0 - 1, 1e-6, 1 / R0)
    ax.plot([s_inf], [0], "o", ms=6, mfc=P["crimson"], mec="white", mew=1, clip_on=False, zorder=5)
    ax.text(s_inf - 0.015, 0.02, r"$s_\infty$", color=P["crimson"], fontsize=12, ha="right")
    ax.set_xlim(0, 1.02); ax.set_ylim(0, 0.5)
    ax.set_xlabel("$s$"); ax.set_ylabel("$i$")
    save(fig, "1_02_sir_fases")


# ------------------------------------------------------------------ 1.3
def fig_sirs_phase():
    """SIRS exponencial: campo, nulclinas y remolino amortiguado hacia el endémico."""
    R0, tau = 3.0, 2.0; alpha = 1 / tau
    s = np.linspace(-0.02, 1.02, 400); S, I = np.meshgrid(s, s)
    U, V = -R0 * S * I + alpha * (1 - S - I), (R0 * S - 1) * I
    mask = (1 - S - I) < -1e-9
    U, V = np.ma.masked_where(mask, U), np.ma.masked_where(mask, V)
    fig, ax = plt.subplots(figsize=(5.6, 5.2))
    strm = ax.streamplot(s, s, U, V, color=np.hypot(U, V), cmap="viridis", density=1.4, linewidth=0.7, arrowsize=0.8)
    strm.lines.set_alpha(0.7)
    sg = np.linspace(1e-3, 1, 300)
    ax.plot(sg, alpha * (1 - sg) / (R0 * sg + alpha), color=P["teal"], lw=1.7, label=r"$s$-nulclina")
    ax.plot([1 / R0, 1 / R0], [0, 1.02], color=P["gold"], lw=1.7, label=r"$i$-nulclina")
    m = SIRS(R0, Exponential(tau))
    ss, ii = traj(m, m.initial_state(0.9, 0.08), 70, 3000)
    ax.plot(ss, ii, color=P["ink"], lw=1.1, alpha=0.75)
    _, i_e, _ = endemic(R0, tau)
    ax.plot([1 / R0], [i_e], "o", ms=9, mfc=P["crimson"], mec="white", mew=1.3, label="endémico (foco)")
    ax.plot([1.0], [0.0], "o", ms=9, mfc="white", mec=P["ink"], mew=1.3, label="libre de enfermedad (silla)")
    ax.set_xlim(-0.02, 1.02); ax.set_ylim(-0.02, 1.02); ax.set_aspect("equal")
    ax.set_xlabel("$s$"); ax.set_ylabel("$i$")
    ax.set_title(rf"SIRS instantáneo: remolino amortiguado  $(\mathcal{{R}}_0={R0:g},\ \tau={tau:g})$", fontsize=11.5)
    ax.legend(loc="upper right", fontsize=9.5)
    save(fig, "1_03_sirs_fases")


# ------------------------------------------------------------------ 1.4
def fig_phasors():
    """Retorno K(iω) de núcleos con la misma media; punto: frecuencia propia (modo sin crecimiento).
    Ventana de fase: Im K > 0 (retraso de fase entre media y una vuelta)."""
    R0, TAU = 3.0, 11.0
    ker = [(Exponential(TAU), P["gray"], "exponencial"), (Erlang(4, TAU), P["teal"], "Erlang $n=4$"),
           (Erlang(16, TAU), P["blue"], "Erlang $n=16$"), (Erlang(64, TAU), P["gold"], "Erlang $n=64$"),
           (Delta(TAU), P["crimson"], "delta")]
    w = np.linspace(1e-3, 1.0, 1500)
    fig, ax = plt.subplots(figsize=(7.6, 5.6))
    th = np.linspace(0, 2 * np.pi, 400)
    ax.fill_between([-1.15, 1.15], 0, 1.15, color=P["crimson"], alpha=0.06)
    ax.plot(np.cos(th), np.sin(th), color=P["gray"], lw=0.8, ls=":")
    ax.text(-1.1, 1.04, "ventana de fase", color=P["crimson"], fontsize=11)
    for k, c, lab in ker:
        K = k.transfer(1j * w)
        ax.plot(K.real, K.imag, color=c, lw=1.4 if lab != "delta" else 1.0, alpha=0.9, label=lab)
        ks, wr = st.kappa_star(R0, k)
        if np.isfinite(wr):
            Kr = k.transfer(1j * wr)
            ax.plot([Kr.real], [Kr.imag], "o", ms=7, mfc=c, mec="white", mew=1.1, zorder=5)
    ax.axhline(0, color=P["ink"], lw=0.8); ax.axvline(0, color=P["ink"], lw=0.8)
    ax.set_xlim(-1.15, 1.15); ax.set_ylim(-1.15, 1.15); ax.set_aspect("equal")
    ax.set_xlabel(r"$K_R(\mathrm{i}\omega)$"); ax.set_ylabel(r"$K_I(\mathrm{i}\omega)$")
    ax.legend(loc="center left", bbox_to_anchor=(1.02, 0.5), fontsize=10.5)
    save(fig, "1_04_fasores")


# ------------------------------------------------------------------ 1.5
def fig_stability_vs_n():
    """Re λ_dom frente al orden n del Erlang; asíntota de la delta."""
    R0, TAU = 3.0, 24.0
    ns = np.unique(np.round(np.logspace(0, np.log10(220), 55)).astype(int))
    re = np.array([st.dominant_erlang(R0, int(n), TAU).real for n in ns])
    re_d = st.dominant(R0, Delta(TAU)).real
    k = np.where(np.diff(np.sign(re)))[0][0]
    x0, x1, y0, y1 = np.log(ns[k]), np.log(ns[k + 1]), re[k], re[k + 1]
    n_star = np.exp(x0 - y0 * (x1 - x0) / (y1 - y0))
    fig, ax = plt.subplots()
    ax.axhspan(0, max(re.max(), re_d) * 1.15, color=P["crimson"], alpha=0.06)
    ax.axhline(0, color=P["ink"], lw=0.9)
    ax.axhline(re_d, color=P["gray"], ls=(0, (5, 3)), lw=1.2)
    ax.text(ns[-1], re_d, r"  delta ($n\!\to\!\infty$)", color=P["gray"], va="center", fontsize=10.5)
    ax.plot(ns, re, color=P["blue"], marker="o", ms=3.3, mfc="white", mec=P["blue"], mew=1.0, label=r"Erlang-$n$")
    ax.axvline(n_star, color=P["crimson"], ls=":", lw=1.2)
    ax.plot([n_star], [0], "o", ms=7, mfc=P["crimson"], mec="white", mew=1.2, zorder=5)
    ax.annotate(rf"$n^\ast\approx{n_star:.0f}$", xy=(n_star, 0), xytext=(n_star * 1.3, re.min() * 0.55),
                color=P["crimson"], fontsize=11.5, arrowprops=dict(arrowstyle="-", color=P["crimson"], lw=0.9))
    ax.text(1.1, re.min() * 0.5, "estable", fontsize=10.5)
    ax.text(ns[-1], re_d * 0.5 + 0.004, "inestable", color=P["crimson"], fontsize=10.5, ha="right")
    ax.set_xscale("log"); ax.set_xlim(1, ns[-1] * 1.05)
    ax.set_xlabel(r"orden de Erlang $n$  (varianza $\tau^2/n$)"); ax.set_ylabel(r"$\mathrm{Re}\,\lambda_{\mathrm{dom}}$")
    ax.set_title(rf"El afilamiento del núcleo cruza la Hopf  $(\mathcal{{R}}_0={R0:g},\ \tau={TAU:g})$", fontsize=12)
    ax.legend(loc="lower right")
    save(fig, "1_05_re_vs_n")
    return n_star


# ------------------------------------------------------------------ 1.6
def fig_spectrum():
    """Espectro en C: los autovalores del Erlang generan la escalera de la delta."""
    R0 = 3.0
    NS = np.array([1, 2, 4, 8, 16, 32, 64]); norm = LogNorm(1, NS.max())
    def eroots(tau, n):
        m = SIRS(R0, Erlang(n, tau)); ev = np.linalg.eigvals(m.jacobian(m.equilibrium()))
        ev = ev[np.abs(ev) > 1e-8]; return ev[ev.imag >= -1e-9]
    fig, axes = plt.subplots(1, 2, figsize=(11.6, 4.9))
    for ax, (tau, ttl) in zip(axes, [(12.0, r"$\tau=12 > \tau^\ast$   (la delta cruza)"),
                                     (3.0, r"$\tau=3 < \tau^\ast$   (estable: no cruza)")]):
        ax.axvspan(0, 0.25, color=P["crimson"], alpha=0.05)
        ax.axvline(0, color=P["ink"], lw=1.1, ls=(0, (5, 3)))
        for n in NS:
            ev = eroots(tau, n)
            ax.scatter(ev.real, ev.imag, c=[NMAP(norm(n))], s=22, edgecolors="white", linewidths=0.3, zorder=3)
        b = endemic(R0, tau)[2]
        lad = st.roots(b, Delta(tau), wmax=4.6, nw=140, re_seeds=(-0.02, -0.4, -0.9, -1.6))
        lad = lad[lad.imag <= 4.2]
        ax.scatter(lad.real, lad.imag, marker="x", c=P["ink"], s=40, linewidths=1.3, zorder=4, label=r"delta ($n\!\to\!\infty$)")
        ax.set_xlim(-2.2, 0.25); ax.set_ylim(0, 4.2); ax.set_xlabel(r"$\mathrm{Re}\,\lambda$")
        ax.set_title(ttl, fontsize=11.5); ax.legend(loc="upper left", handletextpad=0.3)
    axes[0].set_ylabel(r"$\mathrm{Im}\,\lambda$"); axes[1].set_yticklabels([])
    sm = ScalarMappable(norm=norm, cmap=NMAP); sm.set_array([])
    cb = fig.colorbar(sm, ax=axes, fraction=0.035, pad=0.02, ticks=NS)
    cb.set_label(r"orden de Erlang  $n$"); cb.ax.set_yticklabels(NS)
    fig.suptitle(r"Espectro en $\mathbb{C}$: el Erlang genera la escalera de la delta al crecer $n$", fontsize=12.5, y=1.0)
    fig.text(0.5, -0.02, r"Solo $\mathrm{Im}\,\lambda\geq0$ (raíces conjugadas).", ha="center", color=P["gray"], fontsize=9.5)
    save(fig, "1_06_espectro")


# ------------------------------------------------------------------ 1.7
def fig_re_vs_tau():
    """Re λ_dom frente a τ: ventanas del Erlang que se ensanchan con n; la delta sin techo."""
    R0 = 3.0; taus = np.linspace(3.0, 55.0, 70)
    fig, ax = plt.subplots(figsize=(6.8, 4.4))
    ax.axhline(0, color=P["ink"], lw=0.9)
    for n, c in ((8, P["gray"]), (12, P["teal"]), (16, P["blue"]), (64, P["gold"])):
        ax.plot(taus, [st.dominant_erlang(R0, n, t).real for t in taus], color=c, lw=1.4, label=f"Erlang $n={n}$")
    rd = np.array([st.dominant(R0, Delta(t)).real for t in taus])
    ax.plot(taus, rd, color=P["crimson"], lw=2.3, label="delta")
    t_star = st.hopf_tau_delta(R0)
    ax.axvline(t_star, color=P["ink"], ls=":", lw=1.0)
    ax.annotate(rf"$\tau^\ast\approx{t_star:.1f}$", xy=(t_star, 0), xytext=(t_star + 2.0, rd.min() * 0.45),
                fontsize=10.5, arrowprops=dict(arrowstyle="-", lw=0.8))
    ax.axhspan(0, rd.max() * 1.18, color=P["crimson"], alpha=0.06)
    ax.set_xlim(taus[0], taus[-1])
    ax.set_xlabel(r"duración media de la inmunidad $\tau$"); ax.set_ylabel(r"parte real de la raíz dominante")
    ax.legend(loc="lower right", fontsize=9.5)
    save(fig, "1_07_re_vs_tau")
    return t_star


# ------------------------------------------------------------------ 1.8
def fig_regime_map():
    """Tasa de crecimiento σ de la raíz dominante del equilibrio endémico (núcleo delta) en el plano
    (R0, τ). La curva σ = 0 es la frontera de estabilidad; curvas finas: niveles de σ; estrella: planta."""
    from matplotlib.colors import TwoSlopeNorm
    path = "data/mapa_regimenes.npz"
    if os.path.exists(path):
        z = np.load(path); R0s, taus, sig = z["R0s"], z["taus"], z["sig"]
    else:
        R0s = np.linspace(1.15, 6.0, 50); taus = np.geomspace(2.5, 40.0, 48)
        def sd(R0, t):
            try:
                return st.dominant(R0, Delta(t)).real
            except ValueError:                      # sin raíz oscilante en la búsqueda: muy estable
                return np.nan
        sig = np.array([[sd(R0, t) for R0 in R0s] for t in taus])
        print("  puntos sin raíz:", int(np.isnan(sig).sum()), "taus:", np.unique(np.where(np.isnan(sig))[0]))
        sig = np.where(np.isnan(sig), -0.12, sig)
        os.makedirs("data", exist_ok=True); np.savez(path, R0s=R0s, taus=taus, sig=sig)
    cmap = LinearSegmentedColormap.from_list("sig", [P["blue"], "#f4f5f8", P["crimson"]])
    norm = TwoSlopeNorm(vmin=-0.12, vcenter=0.0, vmax=0.05)
    fig, ax = plt.subplots(figsize=(6.6, 4.4))
    pc = ax.pcolormesh(R0s, taus, np.clip(sig, -0.12, 0.05), cmap=cmap, norm=norm, shading="gouraud", rasterized=True)
    cs = ax.contour(R0s, taus, sig, levels=[0.02, 0.04], colors=[P["ink"]], linewidths=0.7, alpha=0.55)
    ax.clabel(cs, fmt=lambda v: f"{v:.2f}", fontsize=9, inline_spacing=3)
    cs2 = ax.contour(R0s, taus, sig, levels=[-0.04], colors=[P["ink"]], linewidths=0.7, alpha=0.55, linestyles=":")
    ax.clabel(cs2, fmt=lambda v: f"{v:.2f}", fontsize=9, inline_spacing=3)
    ax.contour(R0s, taus, sig, levels=[0.0], colors=[P["ink"]], linewidths=2.0)
    ax.plot([3.0], [11.0], "*", ms=15, mfc=P["gold"], mec=P["ink"], mew=0.9, zorder=5)
    ax.annotate("planta", xy=(3.0, 11.0), xytext=(3.35, 14.5), fontsize=11, color=P["ink"],
                arrowprops=dict(arrowstyle="-", color=P["ink"], lw=0.8))
    ax.text(5.75, 30, "olas sostenidas", color=P["crimson"], fontsize=11, ha="right", va="center")
    ax.text(5.75, 3.0, "equilibrio estable", color="white", fontsize=11, ha="right", va="center")
    ax.set_yscale("log"); ax.set_ylim(taus[0], taus[-1]); ax.set_xlim(R0s[0], R0s[-1])
    ax.set_yticks([3, 5, 10, 20, 40]); ax.set_yticklabels(["3", "5", "10", "20", "40"]); ax.minorticks_off()
    ax.grid(False)
    ax.set_xlabel(r"$\mathcal{R}_0$"); ax.set_ylabel(r"duración media de la inmunidad $\tau$")
    cb = fig.colorbar(pc, ax=ax, pad=0.02, fraction=0.05, extend="min", ticks=[-0.12, -0.08, -0.04, 0, 0.04])
    cb.set_label(r"tasa de crecimiento $\sigma$")
    save(fig, "1_08_mapa_regimenes")


# ------------------------------------------------------------------ 1.9
def fig_plant_cycle(H=2.0):
    """Ciclo de la planta (delta, R0 = 3, τ = 11). Izquierda: proyección (s, i) de dos trayectorias,
    una desde cerca del equilibrio y otra desde una población casi enteramente susceptible, que
    convergen al mismo ciclo. Derecha: serie temporal del ciclo frente a H; la media es i*."""
    R0, TAU = 3.0, 11.0
    s_e, i_e, _ = endemic(R0, TAU)
    # desde dentro: historia constante con un 2 % más de infección que el equilibrio
    i_p = i_e * 1.02
    delta.PAST = (1 - (1 + TAU) * i_p, i_p)
    t1, s1, i1, _ = delta.simulate(delta.params(R0, TAU), 1500)
    # desde fuera: historia constante casi sin infección (población casi toda susceptible)
    i_p = 1e-4
    delta.PAST = (1 - (1 + TAU) * i_p, i_p)
    t2, s2, i2, _ = delta.simulate(delta.params(R0, TAU), 400)
    delta.PAST = None
    fig, (axL, axR) = plt.subplots(1, 2, figsize=(8.6, 3.3), gridspec_kw=dict(width_ratios=[1, 1.45]))
    w1 = t1 < 700
    axL.plot(s1[w1], i1[w1], color=P["blue"], lw=0.7, alpha=0.6, label="desde el equilibrio")
    w2 = t2 < 120
    axL.plot(s2[w2], i2[w2], color=P["teal"], lw=0.9, alpha=0.8, label="desde $s\\simeq1$")
    wc = t1 > 1400
    axL.plot(s1[wc], i1[wc], color=P["crimson"], lw=2.2, label="ciclo límite")
    axL.plot([s_e], [i_e], "o", ms=8, mfc="white", mec=P["ink"], mew=1.3, label="equilibrio", zorder=5)
    axL.set_xlim(0, 1); axL.set_ylim(0, 0.40)
    axL.set_xlabel("$s$"); axL.set_ylabel("$i$")
    axL.legend(loc="upper right", fontsize=8.5, ncol=2, columnspacing=0.8, handlelength=1.4)
    t, s, i, _ = delta.simulate(delta.params(R0, TAU), 1500)
    w = t > 1400
    axR.plot(t[w] - 1400, i[w] / i_e, color=P["crimson"], lw=1.8)
    axR.axhline(1, color=P["ink"], ls=":", lw=1); axR.text(101, 1, r"$i^\ast$", va="center", fontsize=11)
    axR.axhline(H, color=P["ink"], ls=(0, (5, 3)), lw=1); axR.text(101, H, f"$H={H:g}\\,i^\\ast$", va="center", fontsize=11)
    axR.fill_between(t[w] - 1400, H, np.maximum(i[w] / i_e, H), color=P["crimson"], alpha=0.15)
    axR.set_xlim(0, 100); axR.set_ylim(0, 5.8)
    axR.set_xlabel("tiempo (periodos infecciosos)"); axR.set_ylabel(r"$i/i^\ast$")
    save(fig, "1_09_ciclo_planta")


# ------------------------------------------------------------------ main
if __name__ == "__main__":
    # Por defecto, solo las figuras que usa la memoria; --todas genera también 1.3, 1.5 y 1.6.
    import sys
    os.makedirs(OUT, exist_ok=True)
    todas = "--todas" in sys.argv
    fig_kernels(); print("1.1 ok")
    fig_sir_phase(); print("1.2 ok")
    fig_phasors(); print("1.4 ok")
    if todas:
        fig_sirs_phase(); print("1.3 ok")
        fig_spectrum(); print("1.6 ok")
        n_star = fig_stability_vs_n(); print(f"1.5 ok  (n* ≈ {n_star:.1f} para R0 = 3, τ = 24)")
    t_star = fig_re_vs_tau(); print(f"1.7 ok  (τ* de la delta ≈ {t_star:.2f} para R0 = 3)")
    fig_regime_map(); print("1.8 ok")
    fig_plant_cycle(); print(f"1.9 ok (integrador {delta.BACKEND})")
    print(f"figuras en {OUT}/")
