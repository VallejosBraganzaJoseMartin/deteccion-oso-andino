#!/usr/bin/env python3
"""
Figura 14 de la tesis: mAP50-95 de validación por época de RT-DETRv3-R18
(semillas 0 y 1, 100 épocas) y de YOLO26m con 200 épocas (semilla 0).

Fuentes, buscadas dentro de --dir y de sus subcarpetas:
  - e6_rtdetrv3r18_s0_epocas.csv y e6b_rtdetrv3r18_s1_epocas.csv
    (columnas "epoca" y "mAP50_95", calculadas por PaddleDetection);
  - e7_m_deg0_s0_results.csv (columnas "epoch" y "metrics/mAP50-95(B)",
    calculadas por Ultralytics).

La figura sale al tamaño final (16 cm de ancho) y a 300 ppp. No modifica
ningún archivo de entrada.

Uso (desde la raíz del proyecto):
    python scripts\\graficar_figura14.py --salida docs\\modelado\\figura14_rtdetrv3_yolo26m.png
"""

import argparse
import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

AZUL, NARANJA = "#257de0", "#f47230"
CORRIDAS = [
    # (archivo, columna de época, columna de mAP, rótulo, color, línea, marcador, mejor época esperada)
    ("e6_rtdetrv3r18_s0_epocas.csv", "epoca", "mAP50_95", "RT-DETRv3-R18, semilla 0", AZUL, "-", "D", 85),
    ("e6b_rtdetrv3r18_s1_epocas.csv", "epoca", "mAP50_95", "RT-DETRv3-R18, semilla 1", AZUL, "--", "D", 44),
    ("e7_m_deg0_s0_results.csv", "epoch", "metrics/mAP50-95(B)", "YOLO26m con 200 épocas, semilla 0",
     NARANJA, "-", "^", 165),
]


def buscar(raiz, nombre):
    """Busca el archivo en la carpeta y en todas sus subcarpetas."""
    hallados = [os.path.join(d, nombre) for d, _, archivos in os.walk(raiz) if nombre in archivos]
    if not hallados:
        sys.exit(f"No se encontró {nombre} dentro de {raiz} ni de sus subcarpetas.")
    if len(hallados) > 1:
        sys.exit(f"Hay más de un {nombre}, no sé cuál usar:\n  " + "\n  ".join(hallados)
                 + "\nIndica la carpeta correcta con --dir.")
    return hallados[0]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default=os.path.join("docs", "modelado"))
    ap.add_argument("--salida", default="figura14_rtdetrv3_yolo26m.png")
    ap.add_argument("--fuente", default="Times New Roman")
    ap.add_argument("--puntos", type=float, default=9)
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
        "xtick.color": "#333333",
        "ytick.color": "#333333",
        "axes.grid": True,
        "grid.color": "#dddddd",
        "grid.linewidth": 0.6,
    })

    cm = 1 / 2.54
    fig, ax = plt.subplots(figsize=(16 * cm, 7.5 * cm), dpi=300)

    for archivo, c_ep, c_map, rotulo, color, estilo, marca, esperada in CORRIDAS:
        ruta = buscar(args.dir, archivo)
        print(f"Leyendo {ruta}")
        df = pd.read_csv(ruta)
        df.columns = [c.strip() for c in df.columns]
        faltan = [c for c in (c_ep, c_map) if c not in df.columns]
        if faltan:
            sys.exit(f"{ruta}: faltan las columnas {faltan}. Columnas disponibles: {list(df.columns)}")
        df = df.dropna(subset=[c_map]).sort_values(c_ep).reset_index(drop=True)
        ep, m = df[c_ep], df[c_map]
        if ep.min() == 0:
            ep = ep + 1
        ax.plot(ep, m, color=color, linestyle=estilo, linewidth=1.2, marker=marca, markersize=3.5,
                markevery=list(range(9, len(df), 10)),
                markerfacecolor="white" if estilo == "--" else color, markeredgecolor=color, label=rotulo)
        mejor = m.max()
        i = m[m == mejor].index[-1]     # empate: la época más tardía, como Ultralytics y PaddleDetection
        ax.plot(ep[i], mejor, marker="*", color=color, markersize=9, markeredgecolor="black",
                markeredgewidth=0.5, zorder=5, linestyle="none")
        print(f"{archivo}: {len(df)} épocas, mejor mAP50-95 {mejor:.4f} en la época {int(ep[i])} (esperada {esperada})")

    ax.set_xlabel("Época")
    ax.set_ylabel("mAP50-95 en validación")
    ax.set_xlim(0, 201)
    ax.legend(loc="lower right", frameon=True, framealpha=0.95, edgecolor="#cccccc", handlelength=2.6)
    fig.tight_layout()
    fig.savefig(args.salida, dpi=300)
    print(f"Figura guardada en {args.salida} (16 × 7.5 cm, 300 ppp). La estrella marca la mejor época.")


if __name__ == "__main__":
    main()
