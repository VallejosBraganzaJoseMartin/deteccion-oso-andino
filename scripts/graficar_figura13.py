#!/usr/bin/env python3
"""
Figura 13 de la tesis: curvas de entrenamiento de los tres tamaños de YOLO26.

Lee los results.csv de Ultralytics de las seis corridas (nano, small y medium,
con las semillas 0 y 1) y dibuja dos paneles sobre el conjunto de validación:
  (a) pérdida de caja por época,
  (b) mAP50-95 por época, con un punto en la mejor época de cada corrida.

La figura sale al tamaño final (16 cm de ancho) y a 300 ppp, así que en Word
se pega al 100 % sin reescalar. No modifica ningún archivo de entrada.

Uso (desde la raíz del proyecto):
    python scripts\\graficar_figura13.py
    python scripts\\graficar_figura13.py --dir docs\\modelado --salida docs\\modelado\\figura13_curvas_tamanos.png
"""

import argparse
import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

AZUL, NARANJA, AQUA = "#257de0", "#f47230", "#00b894"
CORRIDAS = [
    # (archivo, rótulo de la leyenda, color, estilo de línea, marcador)
    ("e1_n_deg0_s0_results.csv", "Nano, semilla 0", AZUL, "-", "o"),
    ("e1b_n_deg0_s1_results.csv", "Nano, semilla 1", AZUL, "--", "o"),
    ("e3_s_deg0_s0_results.csv", "Small, semilla 0", NARANJA, "-", "s"),
    ("e3b_s_deg0_s1_results.csv", "Small, semilla 1", NARANJA, "--", "s"),
    ("e4_m_deg0_s0_results.csv", "Medium, semilla 0", AQUA, "-", "^"),
    ("e4b_m_deg0_s1_results.csv", "Medium, semilla 1", AQUA, "--", "^"),
]
COL_EPOCA = "epoch"
COL_PERDIDA = "val/box_loss"
COL_MAP = "metrics/mAP50-95(B)"
# Mejores épocas según experimentos.md (medium: la 100 con las dos semillas)
MEJORES_ESPERADAS = {"e1_n_deg0_s0_results.csv": 99,
                     "e1b_n_deg0_s1_results.csv": 95,
                     "e3_s_deg0_s0_results.csv": 91,
                     "e3b_s_deg0_s1_results.csv": 97,
                     "e4_m_deg0_s0_results.csv": 100,
                     "e4b_m_deg0_s1_results.csv": 100}


def buscar(raiz, nombre):
    """Busca el archivo en la carpeta y en todas sus subcarpetas."""
    hallados = [os.path.join(d, nombre) for d, _, archivos in os.walk(raiz) if nombre in archivos]
    if not hallados:
        sys.exit(f"No se encontró {nombre} dentro de {raiz} ni de sus subcarpetas.")
    if len(hallados) > 1:
        sys.exit(f"Hay más de un {nombre}, no sé cuál usar:\n  " + "\n  ".join(hallados)
                 + "\nIndica la carpeta correcta con --dir.")
    return hallados[0]


def leer(ruta):
    df = pd.read_csv(ruta)
    df.columns = [c.strip() for c in df.columns]
    faltan = [c for c in (COL_EPOCA, COL_PERDIDA, COL_MAP) if c not in df.columns]
    if faltan:
        sys.exit(f"{ruta}: faltan las columnas {faltan}. Columnas disponibles: {list(df.columns)}")
    return df


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default=os.path.join("docs", "modelado"))
    ap.add_argument("--salida", default="figura13_curvas_tamanos.png")
    ap.add_argument("--fuente", default="Times New Roman",
                    help="Fuente del documento (por ejemplo Arial o Times New Roman)")
    ap.add_argument("--puntos", type=float, default=9,
                    help="Tamaño de letra en puntos, a tamaño final")
    args = ap.parse_args()

    if os.path.exists(args.salida):
        sys.exit(f"Ya existe {args.salida}. Bórralo o elige otra salida con --salida.")

    plt.rcParams.update({
        "font.family": "serif" if "Times" in args.fuente else "sans-serif",
        "font.serif": [args.fuente, "DejaVu Serif"],
        "font.sans-serif": [args.fuente, "DejaVu Sans"],
        "font.size": args.puntos,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.edgecolor": "#555555",
        "axes.labelcolor": "#000000",
        "xtick.color": "#333333",
        "ytick.color": "#333333",
        "axes.grid": True,
        "grid.color": "#dddddd",
        "grid.linewidth": 0.6,
        "axes.formatter.use_locale": False,
    })

    cm = 1 / 2.54
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16 * cm, 7.5 * cm), dpi=300)

    for archivo, rotulo, color, estilo, marca in CORRIDAS:
        ruta = buscar(args.dir, archivo)
        print(f"Leyendo {ruta}")
        df = leer(ruta)
        ep = df[COL_EPOCA]
        if ep.min() == 0:          # por si alguna versión numera desde 0
            ep = ep + 1
        comunes = dict(color=color, linestyle=estilo, linewidth=1.2, marker=marca, markersize=3.5,
                       markevery=list(range(9, len(df), 10)), markerfacecolor="white" if estilo == "--" else color,
                       markeredgecolor=color, label=rotulo)
        ax1.plot(ep, df[COL_PERDIDA], **comunes)
        ax2.plot(ep, df[COL_MAP], **comunes)
        i = df[COL_MAP].idxmax()
        ax2.plot(ep[i], df[COL_MAP][i], marker="*", color=color, markersize=9,
                 markeredgecolor="black", markeredgewidth=0.5, zorder=5, linestyle="none")
        print(f"{archivo}: {len(df)} épocas, mejor mAP50-95 {df[COL_MAP][i]:.4f} en la época {int(ep[i])}"
              f" (esperada {MEJORES_ESPERADAS[archivo]}); pérdida de caja final {df[COL_PERDIDA].iloc[-1]:.4f}")

    ax1.set_title("(a) Pérdida de caja en validación", fontsize=args.puntos, loc="left")
    ax2.set_title("(b) mAP50-95 en validación", fontsize=args.puntos, loc="left")
    for ax in (ax1, ax2):
        ax.set_xlabel("Época")
        ax.set_xlim(0, 101)
    ax1.set_ylabel("Pérdida")
    ax2.set_ylabel("mAP50-95")

    manejadores, rotulos = ax1.get_legend_handles_labels()
    fig.legend(manejadores, rotulos, loc="upper center", ncol=3, frameon=False,
               bbox_to_anchor=(0.5, 1.0), handlelength=2.6)
    fig.tight_layout(rect=(0, 0, 1, 0.83))
    fig.savefig(args.salida, dpi=300)
    print(f"Figura guardada en {args.salida} (16 × 7.5 cm, 300 ppp). En el panel (b), la estrella marca la mejor época.")


if __name__ == "__main__":
    main()
