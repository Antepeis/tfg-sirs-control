"""
delta.py — Integración de la planta delta (DDE) con la ley de control de los capítulos 3 y 4 de la memoria.

    s' = i(t-τ) - R0 (1-u) s i
    i' = R0 (1-u) s i - i
    u  = sat_[0, umax][ u0 + κ (i(t-θ)/i0* - 1) ]   si t_on <= t < t_off,  0 si no

Sin control: t_on > T. Erradicación: κ = 0, u0 > 1 - 1/R0 y t_off finito.
Pasado constante i = 1e-3 y s = 1 - (1+τ)·1e-3 (masa total 1): la primera ola arranca el ciclo.

Integrador: por defecto, un Heun de paso fijo propio (h = 0.01), que solo necesita numpy y
se ha validado contra jitcdde (mismos picos a 4 cifras). Con la variable de entorno
TFG_JITCDDE=1 se usa jitcdde (paso adaptativo, compila a C), si está instalado.

Para los barridos del capítulo 4 hay además switch_on_batch: el mismo Heun,
vectorizado con numpy sobre muchas trayectorias a la vez (diseños × fases de
encendido). Solo necesita numpy.
"""
import os
import numpy as np

PAST = None                  # pasado constante (s, i); None = i 1e-3 con masa total 1
_cache = {}
BACKEND = None if os.environ.get("TFG_JITCDDE") == "1" else "heun"   # Heun por defecto; TFG_JITCDDE=1 prueba jitcdde


def _jit(theta):
    """Compila (una vez por proceso y por θ) el modelo simbólico con parámetros libres."""
    from jitcdde import jitcdde, y, t
    from jitcxde_common import conditional
    import symengine as se
    R0, tau, u0, kap, i0, umax, t_on, t_off = se.symbols("R0 tau u0 kap i0 umax t_on t_off")
    i_obs = y(1, t - theta) if theta > 0 else y(1)
    raw = u0 + kap * (i_obs / i0 - 1)
    u = conditional(raw, 0, 0, conditional(raw, umax, raw, umax))     # recorte a [0, umax]
    u = conditional(t, t_on, 0, conditional(t, t_off, u, 0))          # ventana de actuación
    f = [y(1, t - tau) - R0 * (1 - u) * y(0) * y(1),
         R0 * (1 - u) * y(0) * y(1) - y(1)]
    dde = jitcdde(f, control_pars=[R0, tau, u0, kap, i0, umax, t_on, t_off],
                  max_delay=200.0, verbose=False)
    dde.compile_C(simplify=False, verbose=False)
    return dde


def _get(theta):
    global BACKEND
    if BACKEND is None:
        try:
            _cache[theta] = _jit(theta)
            BACKEND = "jitcdde"
        except ImportError:                         # jitcdde no instalado o no carga: lo normal
            print("[delta] integrador: Heun de paso fijo (validado contra jitcdde)")
            BACKEND = "heun"
        except Exception as e:                      # instalado pero no compila
            msg = str(e).strip().splitlines()[-1][:300] if str(e).strip() else ""
            print(f"[delta] jitcdde no disponible -> {type(e).__name__}: {msg}\n"
                  f"[delta] uso Heun de paso fijo (mismos resultados). Diagnóstico: "
                  f'python -c "import delta; delta._jit(0.0)"')
            BACKEND = "heun"
    if BACKEND == "jitcdde" and theta not in _cache:
        _cache[theta] = _jit(theta)
    return _cache.get(theta)


def law(i, t, p):
    """La misma ley, en numpy (para reconstruir u(t) a partir de i(t))."""
    i_obs = i(t - p["theta"]) if callable(i) else i
    raw = p["u0"] + p["kappa"] * (i_obs / p["i0"] - 1)
    u = np.clip(raw, 0.0, p["umax"])
    return np.where((t >= p["t_on"]) & (t < p["t_off"]), u, 0.0)


def params(R0=3.0, tau=11.0, u0=0.0, kappa=0.0, i0=1.0, umax=0.7,
           t_on=np.inf, t_off=np.inf, theta=0.0):
    return dict(R0=R0, tau=tau, u0=u0, kappa=kappa, i0=i0, umax=umax,
                t_on=t_on, t_off=t_off, theta=theta)


def _past(p):
    if PAST is not None:
        return PAST
    i_p = 1e-3
    return (1 - (1 + p["tau"]) * i_p, i_p)


def simulate(p, T, dt=0.02):
    """Integra hasta T. Devuelve t, s, i, u muestreados cada dt."""
    past = _past(p)
    big = 1e9
    vals = [p["R0"], p["tau"], p["u0"], p["kappa"], p["i0"], p["umax"],
            min(p["t_on"], big), min(p["t_off"], big)]
    dde = _get(p["theta"])
    ts = np.arange(0.0, T + dt / 2, dt)
    if BACKEND == "jitcdde":
        dde.purge_past()
        dde.constant_past(list(past), time=0.0)
        dde.set_parameters(*vals)
        dde.adjust_diff()
        dde.set_integration_parameters(rtol=1e-8, atol=1e-11, max_step=0.5)
        Y = np.array([dde.integrate(tt) for tt in ts[1:]])
        s = np.concatenate(([past[0]], Y[:, 0])); i = np.concatenate(([past[1]], Y[:, 1]))
    else:
        s, i = _heun(p, ts, past)
    # u(t) reconstruida con la misma ley (i retrasado por interpolación)
    i_of = lambda tq: np.interp(tq, ts, i, left=past[1])
    u = law(i_of if p["theta"] > 0 else i, ts, p)
    return ts, s, i, u


def _heun(p, ts, past, h=0.01):
    """Respaldo: Heun de paso fijo con buffer de historia (τ y θ múltiplos de h)."""
    R0, tau, theta = p["R0"], p["tau"], p["theta"]
    L, M = int(round(tau / h)), int(round(theta / h))
    n = int(round(ts[-1] / h))
    off = max(L, M) + 1
    I = np.empty(n + 1 + off); I[:off + 1] = past[1]          # índice off = t 0
    S = np.empty(n + 1); S[0] = past[0]
    def U(k, ival):
        tk = k * h
        if not (p["t_on"] <= tk < p["t_off"]):
            return 0.0
        iobs = I[off + k - M] if M > 0 else ival
        return min(max(p["u0"] + p["kappa"] * (iobs / p["i0"] - 1), 0.0), p["umax"])
    for k in range(n):
        ik = I[off + k]; W0 = I[off + k - L]; W1 = I[off + k + 1 - L]
        u0 = U(k, ik)
        f1s = W0 - R0 * (1 - u0) * S[k] * ik; f1i = R0 * (1 - u0) * S[k] * ik - ik
        sp, ip = S[k] + h * f1s, ik + h * f1i
        I[off + k + 1] = ip                                   # provisional para U con M
        u1 = U(k + 1, ip)
        f2s = W1 - R0 * (1 - u1) * sp * ip; f2i = R0 * (1 - u1) * sp * ip - ip
        S[k + 1] = S[k] + h / 2 * (f1s + f2s); I[off + k + 1] = ik + h / 2 * (f1i + f2i)
    tt = np.arange(n + 1) * h
    return np.interp(ts, tt, S), np.interp(ts, tt, I[off:])


# ------------------------------------------------------------ el ciclo libre
T_FREE = 1500.0      # tiempo de ciclo libre antes de encender el control


def free_cycle(R0=3.0, tau=11.0):
    """Ciclo límite sin control: periodo, pico, valle, media, y los tiempos de un
    periodo completo tras T_FREE (para encender el control en fases distintas)."""
    t, s, i, _ = simulate(params(R0, tau), T_FREE + 120)
    w = t > T_FREE - 300
    from scipy.signal import find_peaks
    pk, _ = find_peaks(i[w], prominence=0.5 * i[w].max())
    tp = t[w][pk]
    P = float(np.mean(np.diff(tp)))
    last = (t > tp[-2]) & (t <= tp[-1])           # un periodo completo
    return dict(P=P, peak=float(i[w].max()), trough=float(i[w].min()),
                mean=float(np.mean(i[last])), mean_s=float(np.mean(s[last])),
                t_ref=float(tp[tp > T_FREE][0]) if np.any(tp > T_FREE) else float(tp[-1]))


def switch_on(p_ctrl, cyc, nphase=8, T_after=300.0, dt=0.02):
    """Enciende el control en nphase fases equiespaciadas de un periodo del ciclo.
    Devuelve una lista de (t - t_on, i, u) para cada fase."""
    out = []
    for k in range(nphase):
        t_on = cyc["t_ref"] + k * cyc["P"] / nphase
        p = dict(p_ctrl, t_on=t_on)
        t, s, i, u = simulate(p, t_on + T_after, dt)
        w = t >= t_on - 30
        out.append((t[w] - t_on, i[w], u[w]))
    return out


# ------------------------------------------------------------ barridos en lote
H_STEP = 0.01
_cyc_cache = {}


def _cycle_grid(R0, tau):
    """Ciclo libre integrado con el Heun en la rejilla de paso H_STEP (en caché).
    Devuelve (S, I, P, n_ref): series en la rejilla, periodo e índice de un máximo."""
    key = (R0, tau)
    if key not in _cyc_cache:
        from scipy.signal import find_peaks
        p = params(R0, tau)
        T = T_FREE + 120
        grid = np.arange(0.0, T + H_STEP / 2, H_STEP)
        S, I = _heun(p, grid, _past(p), h=H_STEP)
        w = grid > T_FREE - 300
        pk, _ = find_peaks(I[w], prominence=0.5 * I[w].max())
        tp = grid[w][pk]
        P = float(np.mean(np.diff(tp)))
        t_ref = float(tp[tp > T_FREE][0])           # mismo máximo de referencia que free_cycle
        _cyc_cache[key] = (S, I, P, int(round(t_ref / H_STEP)))
    return _cyc_cache[key]


def switch_on_batch(R0, tau, designs, nphase=8, T_after=500.0, umax=0.7,
                    window=60.0, keep_every=0):
    """Enciende el control en nphase fases de un periodo del ciclo libre, para
    cada diseño (u0, kappa, theta), integrando todas las trayectorias a la vez.

    Devuelve un dict con arrays de forma (n_diseños, nphase):
      new_peak  máximo de i desde que empieza a crecer tras encender
                (lo que ya estaba por encima y solo baja no cuenta),
      dev       máx |i/i0* - 1| en la ventana final (convergencia),
      i_on      i en el instante de encendido,
    y, si keep_every > 0, 'trace' con i cada keep_every pasos.
    """
    from model import controlled
    designs = np.atleast_2d(np.asarray(designs, dtype=float))
    nd = len(designs)
    S_c, I_c, P, n_ref = _cycle_grid(R0, tau)
    h = H_STEP
    L = int(round(tau / h))
    u0 = np.repeat(designs[:, 0], nphase)
    kap = np.repeat(designs[:, 1], nphase)
    M = np.repeat(np.round(designs[:, 2] / h).astype(int), nphase)
    i0 = np.array([controlled(R0, tau, x)[1] for x in u0])
    n_on = np.tile(n_ref + np.round(np.arange(nphase) * P / nphase / h).astype(int), nd)
    N = nd * nphase
    B = max(L, int(M.max())) + 2
    rows = np.arange(N)
    # Misma convención que el Heun escalar: el paso que termina en t_on ya aplica el
    # control en su segunda etapa. Se arranca un paso antes (m = 0 acaba en t_on).
    R = np.empty((N, B))                                    # anillo de historia de i
    for m in range(-(B - 1), 1):
        R[:, m % B] = I_c[n_on - 1 + m]
    S = S_c[n_on - 1].copy()
    steps = int(round(T_after / h)) + 1
    w0 = steps - int(round(window / h))
    rising = np.zeros(N, bool)
    new_peak = np.zeros(N)
    dev = np.zeros(N)
    trace = []
    for m in range(steps):
        ik = R[:, m % B]
        W0 = R[:, (m - L) % B]; W1 = R[:, (m + 1 - L) % B]
        ob0 = R[rows, (m - M) % B]
        ua = np.clip(u0 + kap * (ob0 / i0 - 1), 0.0, umax) if m > 0 else 0.0
        f1s = W0 - R0 * (1 - ua) * S * ik; f1i = R0 * (1 - ua) * S * ik - ik
        sp = S + h * f1s; ip = ik + h * f1i
        R[:, (m + 1) % B] = ip                              # provisional (θ = 0)
        ob1 = R[rows, (m + 1 - M) % B]
        ub = np.clip(u0 + kap * (ob1 / i0 - 1), 0.0, umax)
        f2s = W1 - R0 * (1 - ub) * sp * ip; f2i = R0 * (1 - ub) * sp * ip - ip
        S = S + h / 2 * (f1s + f2s)
        inew = ik + h / 2 * (f1i + f2i)
        R[:, (m + 1) % B] = inew
        if m == 0:
            i_on = inew.copy()                              # i en el instante de encendido
        else:
            rising |= inew > ik
            new_peak = np.where(rising, np.maximum(new_peak, inew), new_peak)
        if m >= w0:
            dev = np.maximum(dev, np.abs(inew / i0 - 1))
        if keep_every and m % keep_every == 0:
            trace.append(inew.copy())
    out = dict(new_peak=new_peak.reshape(nd, nphase), dev=dev.reshape(nd, nphase),
               i_on=i_on.reshape(nd, nphase), i0=i0.reshape(nd, nphase), P=P,
               t_on=(n_on * h).reshape(nd, nphase))
    if keep_every:
        out["trace"] = np.array(trace).T.reshape(nd, nphase, -1)
        out["t"] = np.arange(len(trace)) * keep_every * h
    return out
