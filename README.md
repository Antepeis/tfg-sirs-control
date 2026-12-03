# tfg-sirs-control

Código del TFG «Supresión de olas epidémicas recurrentes mediante realimentación con retraso» (Pablo Antepara, Grado en Ingeniería Electrónica, UPV/EHU). Reproduce todas las figuras de la memoria y comprueba las cifras que se citan en el texto.

## Instalación (una sola vez)

Con Python 3.10 o posterior, en la carpeta del proyecto:

```
python -m venv .venv
.venv\Scripts\activate            (en Linux o macOS: source .venv/bin/activate)
pip install -r requirements.txt
```

Solo usa NumPy, SciPy y Matplotlib.

## Uso

```
python reproducir_todo.py               todas las figuras, con los barridos guardados en data/
python reproducir_todo.py --recompute   rehace también los barridos (alrededor de una hora)
```

Cada script se puede ejecutar por separado, también desde JupyterLab con `%run fig_cap3.py`. Las figuras se guardan en `figures/` (PDF y PNG) y los barridos en `data/`.

| Script | Qué hace |
|---|---|
| `fig_cap1.py` | Figuras `1_*`, capítulo 2: modelo, inestabilidad y planta. |
| `fig_cap2.py` | Figuras `2_*`, capítulo 3: control sin retraso. |
| `fig_cap3.py` | Figuras `3_*`, capítulo 4: control con retraso. `--recompute` rehace sus barridos. |
| `checks.py` | Validaciones numéricas del modelo, la linealización y el integrador. |
| `claims.py` | Recalcula las cifras de la memoria y marca cada una como OK o REVISAR. |

| Módulo | Contenido |
|---|---|
| `model.py` | Núcleos de inmunidad, modelo SIRS-Erlang, equilibrios con y sin control, techo de las olas. |
| `stability.py` | Raíces de la ecuación característica, ganancia mínima y margen de retraso. |
| `delta.py` | Integración de la planta delta con la ley de control, con o sin retraso (método de Heun de paso fijo). |
| `style.py` | Estilo común de las figuras. |

Los diagramas de bloques (figuras 4, 10 y 13) son TikZ y están en `diagramas/`.

## Correspondencia con las figuras de la memoria

| Figura | Fichero | Figura | Fichero |
|---|---|---|---|
| 2 | `1_02_sir_fases` | 11 | `2_2_curva_H` |
| 3 | `1_01_nucleos` | 12 | `2_3_transitorios` |
| 5 | `1_04_fasores` | 14 | `3_0_curva_planta` |
| 6 | `1_07_re_vs_tau` | 15 | `3_1_margen_lineal` |
| 7 | `1_08_mapa_regimenes` | 16 | `3_2_mapa_global` |
| 8 | `1_09_ciclo_planta` | 17 | `3_6_mapa_diseno` |
| 9 | `2_1_erradicar_vs_estabilizar` | 18 | `3_3_precio_retraso` |

`fig_cap3.py` genera también `3_5_mecanismo_retraso`, que ya no figura en la memoria.

El código se ha desarrollado con la asistencia de Claude (Anthropic) como herramienta, bajo la dirección y supervisión del autor.
