"""
fig_cap3.py — Figuras 3_* = capítulo 4 de la memoria (control con retraso).

Uso:  python fig_cap3.py              (usa los barridos de data/ si existen)
      python fig_cap3.py --recompute  (rehace los barridos; el de diseño tarda alrededor de una hora)
      python fig_cap3.py --grueso     (barrido de diseño en rejilla gruesa, para pruebas)

Ley con retraso: u(t) = sat[0,u_max][u0 + κ(i(t-θ)/i0* - 1)].
Especificación: activando el control en cualquier fase del ciclo (8 fases),
la epidemia converge (|i/i0* - 1| < 5 % al final) y ninguna ola nueva supera
H = 2 i* (lo que ya estaba por encima al activar y solo baja no cuenta).

  3.0  plano rozamiento-rigidez: curva de la planta y controles posibles (cruces)
  3.1  margen lineal θc(κ) para varias bases
  3.2  mapa (κ, θ) con la base del diseño: dónde se cumple globalmente
  3.3  precio del retraso: base mínima y ventanas de ganancias casi óptimas frente al retraso
  3.6  mapa de diseño: retraso máximo admisible para cada (κ, u0), con la base que exige el techo sin retraso
  3.6  (también) curvas de retraso garantizado θ_g de la cota cerrada; 3.3 con la base que garantiza
  3.5  mecanismo del retraso sobre una ola: prevalencia observada frente a actual y medida que falta/sobra
"""
import os, sys, warnings
warnings.filterwarnings("ignore")
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
import style
from model import Delta, endemic, controlled, u0_for_H, ceiling
import stability as st
import delta

style.apply(); P = style.PALETTE
R0, TAU, UMAX = 3.0, 11.0, 0.7
H = 2.0                                          # en unidades de i*
D = Delta(TAU)
_, I_STAR, _ = endemic(R0, TAU)
KAPPA = 0.45
U0 = float(np.ceil(u0_for_H(R0, TAU, KAPPA, H * I_STAR) * 100) / 100)    # diseño de referencia (capítulo 3)
NPH, T_AFTER, CHUNK = 8, 500.0, 120              # fases, horizonte, diseños por lote
OUT, DATA = "figures", "data"
LOG = []


def note(msg):
    print(msg); LOG.append(msg)


def save(fig, name):
    fig.savefig(f"{OUT}/{name}.pdf"); fig.savefig(f"{OUT}/{name}.png"); plt.close(fig)


def evaluate(designs):
    """Especificación para cada diseño (u0, κ, θ): (converge, respeta H), peor fase."""
    designs = np.asarray(designs, float)
    conv, okH, peak = [], [], []
    for a in range(0, len(designs), CHUNK):
        o = delta.switch_on_batch(R0, TAU, designs[a:a + CHUNK], nphase=NPH, T_after=T_AFTER, umax=UMAX)
        conv.append(o["dev"].max(1) < 0.05)
        peak.append(o["new_peak"].max(1) / I_STAR)
        okH.append(peak[-1] <= H)
        print(f"    {min(a + CHUNK, len(designs))}/{len(designs)} diseños", end="\r", flush=True)
    print()
    return np.concatenate(conv), np.concatenate(okH), np.concatenate(peak)


def cached(name, build, recompute):
    path = f"{DATA}/{name}.npz"
    if os.path.exists(path) and not recompute:
        return dict(np.load(path))
    z = build(); np.savez(path, **z); return z


# ------------------------------------------------------------------ 3.0
def fig_plant_curve():
    """Plano rozamiento-rigidez del cruce. La curva es lo que habría que añadir a la planta
    (con su base) para que oscilara sin crecer ni decaer a cada frecuencia ω:
    (-c(ω), ω - k(ω)/ω), con c = b0(1 - K_I/ω) y k = b0(1 - K_R). El control con
    ganancia κ' y retraso θ es el vector κ'(cos ωθ, sin ωθ): la circunferencia de radio κ'.
    En cada circunferencia se marca el corte que fija el margen (menor giro/frecuencia)."""
    from matplotlib.patches import Arc
    _, i0, _ = controlled(R0, TAU, U0)
    b0 = R0 * (1 - U0) * i0
    w = np.linspace(0.02, 3.0, 300000)
    K = np.exp(-1j * w * TAU)
    X = -b0 * (1 - K.imag / w)                      # rozamiento que falta
    Y = w - b0 * (1 - K.real) / w                   # rigidez que falta, dividida por ω
    km = st.kappa_min(R0, D, U0)

    def cuts(kap):
        F = np.hypot(X, Y) - kap / (1 - U0)
        j = np.where(np.sign(F[1:]) != np.sign(F[:-1]))[0]
        a = np.arctan2(Y[j], X[j]) % (2 * np.pi)
        a[a > 2 * np.pi - 1e-3] = 0.0
        return j, a, a / w[j]

    fig, ax = plt.subplots(figsize=(5.6, 5.6))
    ax.grid(False)
    ax.axhline(0, color=P["gray"], lw=0.7, zorder=0); ax.axvline(0, color=P["gray"], lw=0.7, zorder=0)
    vis = (w > 0.2) & (w < 1.3)
    ax.plot(X[vis], Y[vis], color=P["blue"], lw=2.2, zorder=3)
    for wl in (0.30, 0.47, 0.68, 0.80, 0.98):                     # sentido de barrido en ω
        j = int(np.argmin(abs(w - wl))); j2 = j + 300
        ax.annotate("", xy=(X[j2], Y[j2]), xytext=(X[j], Y[j]),
                    arrowprops=dict(arrowstyle="-|>", color=P["blue"], lw=0, mutation_scale=15), zorder=4)
    phi = np.linspace(0, 2 * np.pi, 400)
    rows = []
    for kap in (km, 0.3, KAPPA, 0.6):
        r = kap / (1 - U0); design = kap == KAPPA
        ax.plot(r * np.cos(phi), r * np.sin(phi), zorder=1,
                color=P["crimson"] if design else P["gray"], lw=1.4 if design else 1.0,
                ls="-" if design else (0, (4, 3)))
        lab = r"$\kappa_{\mathrm{mín}}$" if kap == km else rf"$\kappa={kap:g}$"
        ang = np.radians(135)                                   # todas sobre un mismo rayo,
        rr = r + 0.085                                          # en el hueco por fuera de su circunferencia
        ax.text(rr * np.cos(ang), rr * np.sin(ang), lab, fontsize=10.5,
                color=P["crimson"] if design else P["ink"], ha="center", va="center")
        j, a, th = cuts(kap)
        k = int(np.argmin(th)); rows.append((kap, w[j], a, th))
        if design:
            ax.plot(X[j], Y[j], "o", ms=7, color=P["crimson"], zorder=6)
        else:
            ax.plot(X[j[k]], Y[j[k]], "o", ms=5.5, mfc="white", mec=P["ink"], mew=1.3, zorder=6)
    r = KAPPA / (1 - U0)
    ax.annotate("", xy=(r, 0), xytext=(0, 0), arrowprops=dict(arrowstyle="-|>", color=P["ink"], lw=1.6), zorder=5)
    ax.text(r * 0.80, 0.03, r"$\theta=0$", fontsize=12, ha="center", color=P["ink"])
    j, a, th = cuts(KAPPA); k = int(np.argmin(th))
    ax.annotate("", xy=(X[j[k]], Y[j[k]]), xytext=(0, 0),
                arrowprops=dict(arrowstyle="-|>", color=P["ink"], lw=1.4, ls=(0, (4, 2))), zorder=5)
    ax.add_patch(Arc((0, 0), 0.2, 0.2, theta1=0, theta2=np.degrees(a[k]), color=P["ink"], lw=1.1, zorder=5))
    ax.text(0.075, 0.075, r"$\omega\theta$", fontsize=13, color=P["ink"], zorder=6)
    ax.set_xlim(-0.85, 0.85); ax.set_ylim(-0.85, 0.95); ax.set_aspect("equal")
    ax.set_xlabel("rozamiento", fontsize=13); ax.set_ylabel(r"rigidez $/\,\omega$", fontsize=13)
    ax.tick_params(labelsize=11)
    save(fig, "3_0_curva_planta")
    for kap, wj, aj, tj in rows:
        note(f"[3.0] κ = {kap:.3f}: cortes " + "; ".join(
            f"ω = {x:.3f}, giro {np.degrees(y):.0f}°, θ = {z:.2f}" for x, y, z in zip(wj, aj, tj)))


# ------------------------------------------------------------------ 3.1
def fig_margin():
    """Margen lineal θc(κ): nulo en κ_min, crece, cae de golpe al aparecer un corte en un bucle
    de la curva de la planta. Una horizontal θ = cte corta la curva del diseño en los extremos del
    intervalo de ganancias que estabilizan con ese retraso."""
    fig, ax = plt.subplots(figsize=(6.6, 4.4))
    ax.grid(False)
    rows = []
    TH_LINE = 2.0
    for u0, c in ((0.05, P["teal"]), (U0, P["blue"]), (0.25, P["gold"])):
        km = st.kappa_min(R0, D, u0)
        ks = km + (1.2 - km) * np.linspace(0, 1, 420) ** 1.6
        th = np.array([0.0] + [st.theta_c(R0, D, u0, k) for k in ks[1:]])
        design = u0 == U0
        jumps = np.where(np.diff(th) < -0.05)[0]
        segs = np.split(np.arange(len(ks)), jumps + 1)
        for n, sg in enumerate(segs):
            ax.plot(ks[sg], th[sg], color=c, lw=2.2 if design else 1.2, alpha=1 if design else 0.8,
                    label=rf"$u_0={u0:.2f}$" if n == 0 else None, zorder=3 if design else 2)
        for j in jumps:
            ax.plot([ks[j], ks[j + 1]], [th[j], th[j + 1]], color=c, lw=1, ls=":", alpha=1 if design else 0.8)
        k = int(np.argmax(th)); rows.append((u0, km, ks[k], th[k]))
        if design:
            kd = KAPPA; td = st.theta_c(R0, D, u0, kd)
            ax.plot(kd, td, "o", ms=7, color=P["crimson"], zorder=6)
            ax.annotate("referencia", (kd, td), textcoords="offset points", xytext=(-8, 8), ha="right",
                        fontsize=10.5, color=P["crimson"])
            above = th > TH_LINE
            i1 = int(np.argmax(above)); i2 = len(above) - 1 - int(np.argmax(above[::-1]))
            ax.plot([ks[i1], ks[i2]], [TH_LINE, TH_LINE], color=P["ink"], lw=3, solid_capstyle="butt", zorder=4)
            ax.text(ks[i2] + 0.03, TH_LINE + 0.06, rf"ganancias que toleran $\theta={TH_LINE:g}$",
                    fontsize=10, color=P["ink"], va="bottom")
            rows[-1] = rows[-1] + ((ks[i1], ks[i2]),)
    ax.axhline(TH_LINE, color=P["gray"], ls=":", lw=1, zorder=1)
    ax.set_xlim(0, 1.2); ax.set_ylim(0, 3.5)
    ax.set_xlabel(r"ganancia $\kappa$", fontsize=12); ax.set_ylabel(r"margen de retraso $\theta_c$", fontsize=12)
    ax.legend(loc="upper right", fontsize=10, frameon=False)
    save(fig, "3_1_margen_lineal")
    for r in rows:
        u0, km, kb, tb = r[:4]
        msg = f"[3.1] u0 = {u0:.2f}: κ_min = {km:.3f}; θc máximo {tb:.2f} en κ ≈ {kb:.3f}"
        if len(r) > 4: msg += f"; θc > {TH_LINE:g} para κ en [{r[4][0]:.3f}, {r[4][1]:.3f}]"
        note(msg)


# ------------------------------------------------------------------ 3.2
def fig_map(recompute):
    """Mapa (κ, θ) con u0 fijo: especificación global frente al margen lineal."""
    ks = np.round(np.linspace(0.20, 1.0, 65), 4)
    ths = np.round(np.arange(0.0, 3.301, 0.05), 3)

    def build():
        print(f"  mapa u0 = {U0:.2f}: {len(ks) * len(ths)} diseños × {NPH} fases")
        d = [(U0, k, th) for k in ks for th in ths]
        conv, okH, peak = evaluate(d)
        sh = (len(ks), len(ths))
        return dict(ks=ks, ths=ths, conv=conv.reshape(sh), okH=okH.reshape(sh), peak=peak.reshape(sh))
    z = cached(f"mapa_u0_{U0:.2f}_fino", build, recompute)
    ks, ths = z["ks"], z["ths"]
    cat = np.where(z["conv"] & z["okH"], 2, np.where(z["conv"], 1, 0)).T          # (θ, κ)
    kk = np.linspace(0.20, 1.0, 400)
    thc = np.array([st.theta_c(R0, D, U0, k) for k in kk])
    jmp = np.where(np.diff(thc) < -0.15)[0]
    fig, ax = plt.subplots(figsize=(6.8, 4.6))
    cmap = ListedColormap(["#f2f2f2", "#c9d6ea", P["blue"]])
    dk, dt = np.diff(ks).mean(), np.diff(ths).mean()
    ax.pcolormesh(np.r_[ks - dk / 2, ks[-1] + dk / 2], np.r_[ths - dt / 2, ths[-1] + dt / 2], cat,
                  cmap=cmap, vmin=-0.5, vmax=2.5, shading="flat")
    for n, sg in enumerate(np.split(np.arange(len(kk)), jmp + 1)):
        ax.plot(kk[sg], thc[sg], color=P["crimson"], lw=2, label=r"margen de retraso $\theta_c$" if n == 0 else None)
    for j in jmp:
        ax.plot(kk[j:j + 2], thc[j:j + 2], color=P["crimson"], lw=1, ls=":")
    ax.axvline(KAPPA, color=P["crimson"], lw=0.8, ls=(0, (2, 2)), alpha=0.7)
    ax.text(KAPPA - 0.006, 2.02, "referencia", color=P["crimson"], fontsize=9.5, rotation=90, ha="right", va="bottom")
    kH = brentq_kappa_H(U0)
    from matplotlib.patches import Patch
    from matplotlib.lines import Line2D
    hs = [Patch(color=P["blue"], label="converge y respeta $H$"), Patch(color="#c9d6ea", label="converge, supera $H$"),
          Patch(facecolor="#f2f2f2", edgecolor=P["gray"], lw=0.5, label="no converge"),
          Line2D([], [], color=P["crimson"], lw=2, label=r"margen de retraso $\theta_c$")]
    ax.legend(handles=hs, loc="upper right", fontsize=9.5, frameon=True, framealpha=0.95)
    ax.grid(False)
    ax.set_xlim(ks[0] - dk / 2, ks[-1] + dk / 2); ax.set_ylim(-dt / 2, ths[-1] + dt / 2)
    ax.set_xlabel(r"ganancia $\kappa$"); ax.set_ylabel(r"retraso $\theta$  (periodos infecciosos)")
    save(fig, "3_2_mapa_global")
    def tolerated(mask):
        """Mayor θ con la condición cumplida para todo θ' <= θ (nan si falla ya en θ = 0)."""
        bad = np.where(~mask)[0]
        if len(bad) == 0:
            return ths[-1]
        return ths[bad[0] - 1] if bad[0] > 0 else np.nan
    best = np.array([tolerated(z["conv"][j] & z["okH"][j]) for j in range(len(ks))])
    convmax = np.array([tolerated(z["conv"][j]) for j in range(len(ks))])
    j = int(np.nanargmax(best))
    note(f"[3.2] u0 = {U0:.2f}: retraso máximo que respeta H y converge {best[j]:.1f} (κ = {ks[j]:.2f}); "
         f"converge hasta θ ≈ {np.nanmax(convmax):.1f} (κ = {ks[int(np.nanargmax(convmax))]:.2f}); margen lineal máximo {thc.max():.2f}; κ con i_B = H: {kH:.3f}")


def brentq_kappa_H(u0):
    """Menor κ cuyo techo sin retraso es H para la base u0."""
    from scipy.optimize import brentq
    from model import ceiling
    return brentq(lambda k: ceiling(R0, TAU, u0, k) - H * I_STAR, 0.05, 5.0)


# ------------------------------------------------------------------ 3.3
def design_sweep(recompute, coarse=False):
    """Barrido completo del espacio de diseños (u0, κ) frente al retraso θ.
    Para cada diseño, θ_tol = mayor θ de la rejilla tal que la especificación se cumple para todo θ' <= θ
    (criterio robusto); inf si κ = 0 y se cumple (una ley constante no depende del retraso); -1 si falla ya sin retraso."""
    if coarse:
        us, ks, ths = np.arange(0.0, 0.57, 0.08), np.arange(0.0, 1.61, 0.2), np.arange(0.0, 3.01, 0.5)
    else:
        us, ks, ths = np.arange(0.0, 0.5601, 0.01), np.arange(0.0, 1.6001, 0.02), np.arange(0.0, 3.0001, 0.05)
    us, ks, ths = np.round(us, 3), np.round(ks, 3), np.round(ths, 3)

    def build_early_stop():
        """Recorre los retrasos de menor a mayor y, para cada diseño, deja de simular en su primer fallo:
        da el mismo θ_tol que simular toda la rejilla, con una fracción del coste."""
        ok = np.zeros((len(us), len(ks), len(ths)), bool)
        pairs = [(a, b) for a in range(len(us)) for b in range(len(ks))]
        alive = pairs
        for j, th in enumerate(ths):
            if j > 0:
                alive = [(a, b) for (a, b) in alive if ks[b] > 0]      # κ = 0 no depende del retraso
            if not alive:
                break
            print(f"  θ = {th:.2f}: {len(alive)} diseños × {NPH} fases")
            conv, okH, _ = evaluate([(us[a], ks[b], th) for (a, b) in alive])
            good = conv & okH
            for (a, b), g in zip(alive, good):
                ok[a, b, j] = g
                if j == 0 and ks[b] == 0:
                    ok[a, b, :] = g
            alive = [p for p, g in zip(alive, good) if g]
        return dict(us=us, ks=ks, ths=ths, ok=ok)

    def build():
        d = [(u, k, th) for u in us for k in ks for th in (ths if k > 0 else ths[:1])]
        print(f"  barrido de diseño: {len(d)} diseños × {NPH} fases")
        conv, okH, peak = evaluate(d)
        ok = np.zeros((len(us), len(ks), len(ths)), bool); n = 0
        for a in range(len(us)):
            for b in range(len(ks)):
                m = len(ths) if ks[b] > 0 else 1
                ok[a, b, :m] = (conv & okH)[n:n + m]
                if m == 1:
                    ok[a, b, :] = ok[a, b, 0]                       # κ = 0: no depende del retraso
                n += m
        return dict(us=us, ks=ks, ths=ths, ok=ok)
    z = cached("diseno_completo" + ("_grueso" if coarse else "_fino"), build if coarse else build_early_stop, recompute)
    us, ks, ths, ok = z["us"], z["ks"], z["ths"], z["ok"]
    tol = np.full(ok.shape[:2], -1.0)
    for a in range(len(us)):
        for b in range(len(ks)):
            if not ok[a, b, 0]:
                continue
            if ks[b] == 0:
                tol[a, b] = np.inf; continue
            bad = np.where(~ok[a, b])[0]
            tol[a, b] = ths[bad[0] - 1] if len(bad) else ths[-1]
    # diseño óptimo para cada θ: menor base admisible; ventana de κ en esa base; κ más robusto de la ventana
    opt = []
    for th in ths:
        adm = tol >= th - 1e-9
        rows = np.where(adm.any(1))[0]
        if len(rows) == 0:
            opt.append((th, np.nan, np.nan, np.nan, np.nan)); continue
        a = rows[0]; kk = ks[adm[a]]
        b = np.where(adm[a])[0][np.argmax(np.where(np.isinf(tol[a, adm[a]]), 1e9, tol[a, adm[a]]))]
        opt.append((th, us[a], ks[b], kk.min(), kk.max()))
    z.update(tol=tol, opt=np.array(opt))
    return z


def near_optimal(z, tol_base=0.02):
    """Para cada retraso: base mínima admisible, ganancias admisibles con esa base y con la base mínima + tol_base."""
    us, ks, ths, tol = z["us"], z["ks"], z["ths"], z["tol"]
    rows = []
    for th in ths:
        adm = tol >= th - 1e-9
        r = np.where(adm.any(1))[0]
        if len(r) == 0:
            rows.append((th, np.nan, np.nan, np.nan, np.nan, np.nan)); continue
        a = r[0]; b = np.where(us <= us[a] + tol_base + 1e-9)[0][-1]
        k0 = ks[adm[a]]; k1 = ks[adm[a:b + 1].any(0)]
        rows.append((th, us[a], k0.min(), k0.max(), k1.min(), k1.max()))
    return np.array(rows)


def theta_g(u0, kappa):
    """Retraso garantizado por la condición e^{(R0-1)θ} i_B <= H (capítulo 4): ln(H/i_B)/(R0-1).
    Garantiza que ninguna ola supera H con cualquier retraso hasta θ_g; no dice nada de la convergencia."""
    i0 = (1 - 1 / (R0 * (1 - u0))) / (1 + TAU)
    iB = i0 * (1 + ((1 - 1 / R0) - u0) / kappa)
    return np.log(H * I_STAR / iB) / (R0 - 1)


def fig_design_map(z):
    """Mapa de diseño: mayor retraso admisible (simulado) para cada (κ, u0), con las curvas de retraso
    garantizado θ_g de la cota cerrada (θ_g = 0 es el techo i_B = H del capítulo 3) y el diseño de referencia."""
    from matplotlib.colors import BoundaryNorm, ListedColormap
    from matplotlib.lines import Line2D
    from scipy.optimize import brentq
    us, ks, tol = z["us"], z["ks"], z["tol"]
    edges = [-0.05, 0.05, 0.15, 0.25, 0.45, 0.95, 1.95, 2.95, 4.0]
    labels = ["0", "0.05–0.1", "0.15–0.2", "0.25–0.4", "0.45–0.9", "0.95–1.9", "1.95–2.9", "2.95–3"]
    base = plt.get_cmap("YlGnBu")
    cmap = ListedColormap([base(x) for x in np.linspace(0.08, 0.95, len(labels))]); cmap.set_bad("#d6d6d6")
    norm = BoundaryNorm(edges, cmap.N)
    T = np.ma.masked_less(np.where(np.isinf(tol), 3.5, np.minimum(tol, 3.5)), -0.01)
    du, dk = us[1] - us[0], ks[1] - ks[0]
    fig, ax = plt.subplots(figsize=(7.0, 5.0))
    ax.grid(False)
    pm = ax.pcolormesh(np.r_[ks - dk / 2, ks[-1] + dk / 2], np.r_[us - du / 2, us[-1] + du / 2], T,
                       cmap=cmap, norm=norm, shading="flat", rasterized=True)
    ax.set_xlim(ks[0] - dk / 2, ks[-1] + dk / 2); ax.set_ylim(us[0] - du / 2, us[-1] + du / 2)
    kk = np.linspace(0.01, ks[-1] + dk / 2, 500); uu = np.linspace(0.0, us[-1] + du / 2, 400)
    KK, UU = np.meshgrid(kk, uu)
    levels = [0.0, 0.1, 0.2, 0.3]
    ax.contour(KK, UU, theta_g(UU, KK), levels=levels, colors=P["crimson"], linewidths=1.5,
               linestyles=[(0, (5, 3))], zorder=4)
    for L, kl in zip(levels, (0.30, 0.62, 0.98, 1.34)):                 # etiqueta sobre cada curva
        ul = brentq(lambda u: theta_g(u, kl) - L, 0.0, 0.66)
        dudk = (brentq(lambda u: theta_g(u, kl + 0.01) - L, 0.0, 0.66) - ul) / 0.01
        p0, p1 = ax.transData.transform([(kl, ul), (kl + 0.05, ul + 0.05 * dudk)])
        ang = np.degrees(np.arctan2(p1[1] - p0[1], p1[0] - p0[0]))
        ax.text(kl, ul, f"{L:g}", rotation=ang, rotation_mode="anchor", ha="center", va="center",
                fontsize=9.5, color=P["crimson"], zorder=6,
                bbox=dict(boxstyle="round,pad=0.18", fc="white", ec="none", alpha=0.95))
    ax.plot(KAPPA, U0, "o", ms=8, mfc="white", mec=P["ink"], mew=1.6, zorder=7)
    ax.annotate("referencia", (KAPPA, U0), textcoords="offset points", xytext=(-8, -12), fontsize=9.5,
                color=P["ink"], ha="right", va="center",
                bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none", alpha=0.85))
    ax.legend([Line2D([], [], color=P["crimson"], lw=1.5, ls=(0, (5, 3)))],
              [r"retraso garantizado $\theta_g$"], loc="upper right", fontsize=9.5,
              framealpha=0.95, edgecolor="none")
    cb = fig.colorbar(pm, ax=ax, pad=0.02, ticks=[(a + b) / 2 for a, b in zip(edges[:-1], edges[1:])])
    cb.ax.set_yticklabels(labels); cb.ax.tick_params(length=0)
    cb.set_label(r"retraso admisible simulado", fontsize=10.5)
    ax.set_xlabel(r"ganancia $\kappa$", fontsize=12); ax.set_ylabel(r"base $u_0$", fontsize=12)
    save(fig, "3_6_mapa_diseno")


def fig_price(z):
    """Precio del retraso: base mínima frente al retraso, con el umbral de la cota sin base,
    y ventana de ganancias casi óptimas (base a menos de un paso de la rejilla de la mínima)."""
    ths, tol, us = z["ths"], z["tol"], z["us"]
    no = near_optimal(z)
    u_ol = us[np.where(np.isinf(tol[:, 0]))[0][0]] if np.any(np.isinf(tol[:, 0])) else np.nan
    th_lim = np.log(H) / (R0 - 1)                             # ln(H/i*)/(R0-1): techo sin base con ganancia ilimitada
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(6.6, 5.0), sharex=True, gridspec_kw=dict(hspace=0.08))
    for a in (a1, a2):
        a.grid(False)
    a1.step(no[:, 0], no[:, 1], where="post", color=P["blue"], lw=2.2)
    for a in (a1, a2):
        a.axvline(th_lim, color=P["crimson"], lw=1.2, ls=(0, (5, 3)), zorder=0)
    a1.text(th_lim + 0.04, 0.6, r"$\ln(H/i^\ast)/(\mathcal{R}_0-1)$", color=P["crimson"], fontsize=10, va="center")
    if np.isfinite(u_ol):
        a1.axhline(u_ol, color=P["gray"], ls=":", lw=1.1)
        a1.text(1.15, u_ol + 0.012, rf"reducción constante ($\kappa=0$), $u_0\approx{u_ol:.2f}$", color=P["gray"], fontsize=9.5)
    a1.set_ylabel(r"base mínima $u_0$", fontsize=11.5); a1.set_ylim(0, 0.7)
    a2.fill_between(no[:, 0], no[:, 4], no[:, 5], step="post", color=P["crimson"], alpha=0.4, lw=0)
    a2.axhline(z["ks"][-1], color=P["gray"], lw=0.8, ls=":")
    a2.text(no[-1, 0] - 0.03, z["ks"][-1] + 0.03, "límite del barrido", color=P["gray"], fontsize=9, ha="right", va="bottom")
    a2.set_ylabel(r"ganancias casi óptimas $\kappa$", fontsize=11.5); a2.set_ylim(0, 1.85)
    a2.set_xlabel(r"retraso $\theta$  (periodos infecciosos)", fontsize=11.5); a2.set_xlim(no[0, 0], no[-1, 0])
    save(fig, "3_3_precio_retraso")
    pick = [0.0, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 1.0, 1.5, 2.0, 2.5, 3.0]
    note("[3.6] θ → base mínima, ganancias con ella, ganancias con base mínima + 0.02: " + "; ".join(
        f"{r[0]:.1f}→{r[1]:.2f} [{r[2]:.2f},{r[3]:.2f}] [{r[4]:.2f},{r[5]:.2f}]" for r in no if np.any(np.isclose(r[0], pick)))
         + f"; reducción constante u0 ≈ {u_ol:.2f}")
    a, b = np.argmin(abs(z["us"] - U0)), np.argmin(abs(z["ks"] - KAPPA))
    note(f"[3.6] diseño de referencia: retraso admisible {z['tol'][a, b]:.2f}")


# ------------------------------------------------------------------ 3.5
def fig_mechanism(th=1.0):
    """Mecanismo del retraso sobre una ola real (primera ola nueva de la figura 3.4, θ = 1).
    Arriba (log): prevalencia actual y observada; su distancia vertical es G = ln[i(t)/i(t-θ)].
    Abajo: medida aplicada U(i(t-θ)) frente a la de diseño con la prevalencia actual U(i(t))."""
    o = delta.switch_on_batch(R0, TAU, [(U0, KAPPA, th)], nphase=NPH, T_after=40, umax=UMAX, keep_every=1)
    k = int(np.argmax(o["new_peak"][0]))
    t, i0 = o["t"], o["i0"][0, 0]
    i = o["trace"][0, k]
    obs = np.interp(t - th, t, i, left=i[0])
    U = lambda x: np.clip(U0 + KAPPA * (x / i0 - 1), 0, UMAX)
    ua, ud = U(obs), U(i)
    iB = ceiling(R0, TAU, U0, KAPPA) / I_STAR
    jmin = int(np.argmax((i[1:-1] < i[:-2]) & (i[1:-1] <= i[2:]))) + 1
    jp = jmin + int(np.argmax(i[jmin:jmin + int(30 / (t[1] - t[0]))]))
    tp = t[jp]
    w = (t > tp - 5.2) & (t < tp + 5.0)
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(6.8, 5.6), sharex=True, gridspec_kw=dict(height_ratios=[1.35, 1], hspace=0.08))
    for a in (a1, a2):
        a.grid(False)
    a1.semilogy(t[w], i[w] / I_STAR, color=P["crimson"], lw=2.2, label=r"prevalencia actual, $i(t)$")
    a1.semilogy(t[w], obs[w] / I_STAR, color=P["ink"], lw=1.6, ls=(0, (5, 2.5)), label=r"prevalencia observada, $i(t-\theta)$")
    a1.axhline(iB, color=P["gray"], lw=1, ls=":")
    a1.text(t[w][-1] - 0.1, iB * 1.15, r"techo $i_B\simeq H$", ha="right", va="bottom", color=P["gray"], fontsize=10)
    ya, yo = i[jp] / I_STAR, obs[jp] / I_STAR
    a1.plot(tp, ya, "o", ms=6, color=P["crimson"], zorder=5)
    a1.plot(tp, yo, "o", ms=6, mfc="white", mec=P["ink"], mew=1.4, zorder=5)
    tr = tp - 1.55                                                  # en la subida: distancia vertical = G
    yr, yq = np.interp(tr, t, i) / I_STAR, np.interp(tr, t, obs) / I_STAR
    a1.annotate("", xy=(tr, yr * 0.9), xytext=(tr, yq * 1.1),
                arrowprops=dict(arrowstyle="<->", color=P["ink"], lw=1.1, shrinkA=0, shrinkB=0), zorder=4)
    a1.text(tr + 0.12, np.sqrt(yr * yq), r"$G$", fontsize=13, color=P["ink"], ha="left", va="center")
    a1.set_ylim(2e-3, 12)
    a1.set_ylabel(r"$i/i^\ast$  (escala logarítmica)", fontsize=11.5)
    a1.legend(loc="lower right", fontsize=10, frameon=False)
    a2.plot(t[w], ud[w], color=P["ink"], lw=1.4, ls=(0, (5, 2.5)), label=r"ley sin retraso, $U(i(t))$")
    a2.plot(t[w], ua[w], color=P["crimson"], lw=2.2, label=r"medida aplicada, $U(i(t-\theta))$")
    lo, hi = ua[w] < ud[w] - 1e-6, ua[w] > ud[w] + 1e-6
    a2.fill_between(t[w], ua[w], ud[w], where=lo, color=P["crimson"], alpha=0.16, lw=0)
    a2.fill_between(t[w], ua[w], ud[w], where=hi, color=P["teal"], alpha=0.22, lw=0)
    tl = t[w][lo]; th_ = t[w][hi]
    a2.text(tl.min() - 0.35, 0.36, "falta", color=P["crimson"], fontsize=10.5, ha="right", va="center")
    a2.text(th_.mean() + 0.35, 0.36, "sobra", color=P["teal"], fontsize=10.5, ha="left", va="center")
    a2.axvline(tp, color=P["gray"], lw=0.8, ls=":")
    a1.axvline(tp, color=P["gray"], lw=0.8, ls=":", zorder=0)
    a2.set_ylim(0, 1.0); a2.set_ylabel(r"reducción de contactos $u$", fontsize=11.5)
    a2.set_xlabel("tiempo desde la activación del control (periodos infecciosos)", fontsize=11.5)
    a2.legend(loc="upper left", fontsize=9.5, frameon=False)
    a2.set_xlim(t[w][0], t[w][-1])
    save(fig, "3_5_mecanismo_retraso")
    note(f"[3.5] θ = {th:g}: pico {ya:.2f} i*, observado en el pico {yo:.2f} i*, e^G = {ya / yo:.2f}")


# ------------------------------------------------------------------ 3.4
if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True); os.makedirs(DATA, exist_ok=True)
    recompute = "--recompute" in sys.argv
    note(f"[diseño] u0 = {U0:.2f}, κ = {KAPPA:.2f} (capítulo 3); H = {H:g} i*; {NPH} fases; horizonte {T_AFTER:g}")
    fig_plant_curve(); print("3.0 ok")
    fig_margin(); print("3.1 ok")
    fig_mechanism(); print("3.5 ok")
    fig_map(recompute); print("3.2 ok")
    z = design_sweep(recompute, coarse="--grueso" in sys.argv)
    fig_design_map(z); print("3.6 ok")
    fig_price(z); print("3.3 ok")
    with open(f"{DATA}/results_cap3.txt", "w", encoding="utf-8") as f:
        f.write("\n".join(LOG) + "\n")
    print(f"figuras en {OUT}/, números en {DATA}/results_cap3.txt")
