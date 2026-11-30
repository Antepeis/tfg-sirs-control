"""
reproducir_todo.py — Reproduce todas las figuras y cifras de la memoria.

Uso:  python reproducir_todo.py              (usa los barridos guardados en data/; unos 5 min)
      python reproducir_todo.py --recompute  (rehace también los barridos; alrededor de una hora)

Orden: validaciones (checks.py), figuras de los capítulos 2, 3 y 4 (fig_cap1/2/3.py) y
comprobación de las cifras citadas en el texto (claims.py). Las figuras quedan en figures/,
los barridos en data/ y los registros de cada paso en data/*.txt.
"""
import subprocess, sys, time, os

steps = [["checks.py"], ["fig_cap1.py"], ["fig_cap2.py"], ["fig_cap3.py"], ["claims.py"]]
if "--recompute" in sys.argv:
    for f in ("data/mapa_regimenes.npz",):
        if os.path.exists(f):
            os.remove(f)                      # fig_cap1 lo recalcula si no existe
    steps[3].append("--recompute")
t0 = time.time()
for s in steps:
    print(f"\n========== python {' '.join(s)}", flush=True)
    t = time.time()
    r = subprocess.run([sys.executable] + s)
    print(f"---------- {s[0]}: {'ok' if r.returncode == 0 else 'ERROR'} ({time.time() - t:.0f} s)", flush=True)
    if r.returncode != 0:
        sys.exit(r.returncode)
print(f"\nTodo reproducido en {time.time() - t0:.0f} s. Figuras en figures/.")
