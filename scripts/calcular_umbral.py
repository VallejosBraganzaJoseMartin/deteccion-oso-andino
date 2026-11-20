#!/usr/bin/env python3
"""
Umbral de confianza con la regla B (revisión del 30 de septiembre de 2026 de
criterios_exito_provisional.md, apartado 1.1) y lectura de la evaluación final
con los umbrales congelados en validación (ficha D27, 18 de noviembre de 2026).

Regla B: se elige, sobre ENA24 de validación, el umbral más alto que cumpla a la
vez las dos metas de recall de los criterios:
  - recall por imagen >= 0.95 (fotos con oso en las que hay al menos una
    detección por encima del umbral), y
  - recall de cajas >= 0.90 (la meta "no negociable"; es el umbral de la regla
    anterior, que ya calculó evaluar_umbral_yolo26.ipynb).
Restricción: con ese umbral, las falsas alarmas (fotos sin oso con alguna
detección por encima del umbral) deben quedar por debajo del 10 % en los
negativos de ENA24 y en los de iNaturalist, por separado. Si no se cumple, se
sube el umbral hasta el valor más bajo que la cumpla y se informa que la meta
de recall no se alcanza con ese modelo.

Si un modelo no alcanza alguna de las dos metas de recall ni con la confianza
mínima, se informa cuál falla y se reporta con el umbral más bajo que deja las
falsas alarmas por debajo del 10 %: es el mayor recall que ese modelo da sin
pasarse de falsas alarmas.

No usa GPU ni imágenes: trabaja sobre los archivos que deja la celda 7 del
cuaderno evaluar_umbral_yolo26.ipynb.

Dos modos:

1. Sin --umbrales-de, como la versión 2: calcula la regla B sobre validación y
   escribe <dir>/umbral_opcion_b.csv. Solo sobre validación: sobre prueba no se
   calcula ningún umbral (D27).
       python scripts\\calcular_umbral.py
       python scripts\\calcular_umbral.py --dir docs\\modelado\\eval_coco_ablacion

2. Con --umbrales-de, la evaluación final (D27). No calcula ningún umbral sobre
   prueba: aplica a prueba el umbral B de cada modelo fijado en validación
   (umbrales_congelados.csv). Antes hace los controles del punto 7 de D27 y, si
   alguno no pasa, se detiene sin mostrar nada de prueba:
     - las fotos de validación y de prueba son las del informe de preparación;
     - la parte de validación de la corrida nueva repite las anteriores: la regla B
       recalculada da los umbrales congelados y los mismos conteos y cajas que el
       archivo de origen de cada modelo (además informa cuánto cambió la confianza
       máxima de cada foto frente al umbral_imagenes.csv de ese origen);
     - el mAP común de validación repite el de la evaluación anterior
       (--map-anterior) con una diferencia de 0.0005 o menos.
   Con --solo-control se detiene después de los controles. Si pasan, sigue la
   lectura de D27, empezando por el resultado principal (E1 en ENA24 de prueba).
       python scripts\\calcular_umbral.py --dir docs\\modelado\\eval_final --umbrales-de docs\\modelado\\eval_final\\umbrales_congelados.csv --solo-control
       python scripts\\calcular_umbral.py --dir docs\\modelado\\eval_final --umbrales-de docs\\modelado\\eval_final\\umbrales_congelados.csv
   Los archivos de origen que nombra umbrales_congelados.csv se buscan a partir de
   --raiz (por defecto, la carpeta desde donde se corre: la raíz del proyecto).

Versión 2 (2 oct 2026): distingue si lo inalcanzable es el recall de cajas, el
recall por imagen o los dos (antes, cuando fallaba el de cajas, el mensaje
culpaba al recall por imagen), y redondea hacia abajo el umbral de la regla A a
los 4 decimales con que el cuaderno guarda las confianzas, para que la detección
que lo define no se pierda por el redondeo. Las cifras de la regla B del 30 de
septiembre no cambian: en los seis modelos el umbral B quedó por debajo del A y
salió de las confianzas ya redondeadas. Solo la columna umbral_regla_A sale
ahora con 4 decimales. El texto del estado usa los valores de --max-falsas y
--recall-imagen. Probado con datos sintéticos.

Versión 3 (18 nov 2026): añade el modo de la evaluación final (--umbrales-de,
--solo-control, --map-anterior, --raiz, --permitir-ausentes,
--aceptar-diferencias). En el modo de la versión 2, el cálculo y las salidas no
cambian (comprobado: repite byte a byte la salida de la versión 2 con los datos
de septiembre, de la ablación y de eval_p33), pero ahora se niega a sobrescribir
un archivo de salida sin --sobrescribir (la versión 2 reemplazaba
umbral_opcion_b.csv sin avisar) y no acepta --conjunto test sin --umbrales-de.
"""

import argparse
import contextlib
import math
import sys
from importlib.metadata import version
from pathlib import Path

import numpy as np
import pandas as pd

PARTICIONES = ["ena24", "inat", "global", "ena24_dia", "ena24_noche"]
TITULOS = {"ena24": "ENA24 (resultado principal)", "inat": "iNaturalist", "global": "Global",
           "ena24_dia": "ENA24 de día", "ena24_noche": "ENA24 de noche"}

# ---------------------------------------------------------------------------------------------
# Fijado en la ficha D27 el 18 de noviembre de 2026, antes de tocar el conjunto de prueba.
# No se cambia después de ver prueba.
# ---------------------------------------------------------------------------------------------
PRINCIPAL = "e1_n_deg0_s0"                       # resultado principal: E1 en ENA24 de prueba
META_RECALL_IMAGEN = 0.95                        # criterios, apartado 1.1 (leídas sobre ENA24, D15)
META_RECALL_CAJAS = 0.90
META_PRECISION_CAJAS = 0.70
META_FALSAS = 0.10                               # por debajo, en ENA24 y en iNaturalist por separado
META_MAP50 = 0.85                                # pycocotools (D26)
MARGEN_GLOBAL = 0.015                            # diferencias de mAP50-95 que no se interpretan
MARGEN_FUENTE = 0.03
TOL_MAP = 0.0005                                 # control: mAP común de validación frente a la evaluación anterior
TOL_IGUAL = 1e-9                                 # "igual": la misma cifra, salvo el redondeo de coma flotante
GRUPO_RTDETR = ["e6_rtdetrv3r18_s0", "e6b_rtdetrv3r18_s1"]
GRUPO_YOLO26M = ["e4_m_deg0_s0", "e4b_m_deg0_s1"]
APARTE = ["e7_m_deg0_s0"]                        # YOLO26m con 200 épocas, una semilla: se informa aparte
TAMANOS = {"nano": ["e1_n_deg0_s0", "e1b_n_deg0_s1"], "small": ["e3_s_deg0_s0", "e3b_s_deg0_s1"],
           "medium": ["e4_m_deg0_s0", "e4b_m_deg0_s1"]}
SOLO_RECALL = ["e1_n_deg0_s0", "e1b_n_deg0_s1", "a1_n_ena24_s0", "a1b_n_ena24_s1"]  # lectura de la ablación
ESPERADO = {  # informe de preparación (los mismos conteos que comprueba el cuaderno de evaluación)
    "val": {"imagenes": 598, "positivas": 326, "cajas": 351, "ena24": 338, "inat": 260,
            "ena24_pos_dia": 52, "ena24_pos_noche": 104, "ena24_neg_dia": 62, "ena24_neg_noche": 120,
            "inat_pos": 170, "inat_neg": 90},
    "test": {"imagenes": 578, "positivas": 313, "cajas": 349, "ena24": 318, "inat": 260,
             "ena24_pos_dia": 59, "ena24_pos_noche": 86, "ena24_neg_dia": 62, "ena24_neg_noche": 111,
             "inat_pos": 168, "inat_neg": 92},
}
COLUMNAS_CONGELADOS = {"run_id", "modelo", "umbral_B", "umbral_A", "umbral_solo_recall", "umbral_min_falsas",
                       "estado_validacion", "archivo_origen"}
NOMBRE_CONJUNTO = {"val": "validación", "test": "prueba"}

INFORME = []


def decir(texto=""):
    print(texto)
    INFORME.append(str(texto))


# ---------------------------------------------------------------------------------------------
# Regla B (sin cambios desde la versión 2)
# ---------------------------------------------------------------------------------------------
def wilson(k, n, z=1.96):
    if n == 0:
        return (float("nan"), float("nan"))
    p = k / n
    den = 1 + z * z / n
    centro = (p + z * z / (2 * n)) / den
    margen = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return (max(0.0, centro - margen), min(1.0, centro + margen))


def mascara(df, particion):
    if particion == "global":
        return pd.Series(True, index=df.index)
    if particion in ("ena24", "inat"):
        return df.fuente == particion
    if particion == "ena24_dia":
        return (df.fuente == "ena24") & ~df.nocturna
    if particion == "ena24_noche":
        return (df.fuente == "ena24") & df.nocturna
    raise ValueError(particion)


def umbral_recall_imagen(maxconf_pos, objetivo):
    """Umbral más alto con el que al menos `objetivo` de las fotos con oso tienen alguna detección."""
    n = len(maxconf_pos)
    k = math.ceil(round(objetivo * n, 9))
    v = np.sort(maxconf_pos)[::-1]
    if n == 0 or k > n or v[k - 1] <= 0:
        return float("nan")  # inalcanzable: hay fotos con oso sin ninguna detección
    return float(v[k - 1])


def umbral_min_falsas(maxconf_neg, maximo, paso=1e-4):
    """Umbral más bajo con el que las falsas alarmas quedan estrictamente por debajo de `maximo`.
    Las confianzas vienen redondeadas a 4 decimales, así que se sube un paso por encima del
    valor que habría que excluir."""
    n = len(maxconf_neg)
    if n == 0:
        return 0.0
    permitidas = math.ceil(round(maximo * n, 9)) - 1
    v = np.sort(maxconf_neg)[::-1]
    if permitidas >= n:
        return 0.0
    return float(v[permitidas]) + paso


def por_particion(img, det, rid, t, extra=False):
    """Métricas con el umbral t en las cinco particiones. Con extra=True añade los conteos de cajas y
    sus intervalos de Wilson (modo de la evaluación final); sin él, las mismas columnas de la versión 2."""
    filas = []
    col = "maxconf_" + rid
    for part in PARTICIONES:
        sub = img[mascara(img, part)]
        alarma = sub[col] >= t
        pos = sub.positiva
        k_pos, n_pos = int((alarma & pos).sum()), int(pos.sum())
        k_neg, n_neg = int((alarma & ~pos).sum()), int((~pos).sum())
        fila = {"run_id": rid, "particion": part, "umbral": t,
                "n_pos": n_pos, "pos_detectadas": k_pos,
                "recall_imagen": k_pos / n_pos if n_pos else float("nan"),
                "n_neg": n_neg, "neg_con_alarma": k_neg,
                "falsas_alarmas": k_neg / n_neg if n_neg else float("nan")}
        fila["ri_ic_inf"], fila["ri_ic_sup"] = wilson(k_pos, n_pos)
        fila["fa_ic_inf"], fila["fa_ic_sup"] = wilson(k_neg, n_neg)
        n_gt = int(sub.n_cajas.sum())
        n_tp = n_pred = None
        if det is not None and t >= 0.01:
            d = det[(det.run_id == rid) & det.archivo.isin(set(sub.archivo)) & (det.conf >= t)]
            n_tp, n_pred = int(d.tp.sum()), len(d)
            fila["P_caja"] = n_tp / n_pred if n_pred else float("nan")
            fila["R_caja"] = n_tp / n_gt if n_gt else float("nan")
        else:
            fila["P_caja"] = fila["R_caja"] = float("nan")
        if extra:
            fila["n_cajas"] = n_gt
            fila["n_detecciones"] = n_pred if n_pred is not None else float("nan")
            fila["aciertos"] = n_tp if n_tp is not None else float("nan")
            fila["P_ic_inf"], fila["P_ic_sup"] = wilson(n_tp, n_pred) if n_pred else (float("nan"),) * 2
            fila["R_ic_inf"], fila["R_ic_sup"] = wilson(n_tp, n_gt) if (n_gt and n_tp is not None) else (float("nan"),) * 2
        filas.append(fila)
    return filas


def decidir(t_a, t_img, t_fa, max_falsas=0.10, recall_imagen=0.95):
    """Umbral final y estado, según qué metas de recall se pueden alcanzar."""
    fa, ri = f"{100 * max_falsas:g} %", f"{recall_imagen:g}"
    falla_cajas, falla_imagen = math.isnan(t_a), math.isnan(t_img)
    if falla_cajas and falla_imagen:
        return t_fa, (f"inalcanzables el recall de cajas de 0.90 y el recall por imagen de {ri} en ENA24; "
                      f"se informa con el umbral mínimo que deja las falsas alarmas < {fa}")
    if falla_cajas:
        return t_fa, ("inalcanzable el recall de cajas de 0.90 en ENA24 (ni con la confianza mínima); "
                      f"se informa con el umbral mínimo que deja las falsas alarmas < {fa}")
    if falla_imagen:
        return t_fa, (f"inalcanzable el recall por imagen de {ri} en ENA24: hay fotos con oso sin ninguna "
                      f"detección; se informa con el umbral mínimo que deja las falsas alarmas < {fa}")
    t_rec = min(t_a, t_img)
    if t_rec >= t_fa:
        return t_rec, f"cumple las dos metas de recall con falsas alarmas < {fa}"
    return t_fa, f"no cumple: para bajar de {fa} de falsas alarmas hay que perder recall"


def regla_b(img, met, det, conjunto, modelos, recall_imagen=0.95, max_falsas=0.10):
    """La regla B de cada modelo sobre `img` (ya filtrado por conjunto), como la versión 2."""
    e_pos = img[(img.fuente == "ena24") & img.positiva]
    negativos = {"ena24": img[(img.fuente == "ena24") & ~img.positiva],
                 "inat": img[(img.fuente == "inat") & ~img.positiva]}
    resumen, filas = [], []
    for rid in modelos:
        col = "maxconf_" + rid
        fila_a = met[(met.run_id == rid) & (met.conjunto == conjunto) & (met.particion == "ena24")]
        t_a = float(fila_a.umbral.iloc[0])
        if not math.isnan(t_a):
            # Las confianzas de umbral_imagenes.csv y umbral_detecciones.csv.gz vienen con 4 decimales y el
            # umbral A con todos los suyos: sin esto, la detección que define el umbral (p. ej. 0.376121,
            # guardada como 0.3761) quedaría por debajo de él y se perdería una foto o una caja.
            t_a = math.floor(t_a * 1e4 + 1e-9) / 1e4
        t_img = umbral_recall_imagen(e_pos[col].values, recall_imagen)
        t_fa = max(umbral_min_falsas(g[col].values, max_falsas) for g in negativos.values())
        t_final, estado = decidir(t_a, t_img, t_fa, max_falsas, recall_imagen)
        resumen.append({"run_id": rid, "umbral_regla_A": t_a, "umbral_recall_imagen": t_img,
                        "umbral_min_falsas": t_fa, "umbral_regla_B": t_final, "estado": estado})
        filas += por_particion(img, det, rid, t_final)
    return pd.DataFrame(resumen), pd.DataFrame(filas)


# ---------------------------------------------------------------------------------------------
# Lectura de archivos
# ---------------------------------------------------------------------------------------------
def a_booleano(serie):
    return serie.astype(str).str.lower().isin(["true", "1"])


def leer_cuaderno(base):
    """Los tres archivos de la celda 7 del cuaderno, con los dos conjuntos (se filtran después)."""
    img = pd.read_csv(base / "umbral_imagenes.csv")
    for c in ("positiva", "nocturna"):
        img[c] = a_booleano(img[c])
    met = pd.read_csv(base / "umbral_metricas.csv")
    ruta_det = base / "umbral_detecciones.csv.gz"
    det = None
    if ruta_det.exists():
        det = pd.read_csv(ruta_det)
        det["tp"] = a_booleano(det["tp"])
    return img, met, det, ruta_det


def conteos(img):
    e, i = img[img.fuente == "ena24"], img[img.fuente == "inat"]
    return {"imagenes": len(img), "positivas": int(img.positiva.sum()), "cajas": int(img.n_cajas.sum()),
            "ena24": len(e), "inat": len(i),
            "ena24_pos_dia": int((e.positiva & ~e.nocturna).sum()),
            "ena24_pos_noche": int((e.positiva & e.nocturna).sum()),
            "ena24_neg_dia": int((~e.positiva & ~e.nocturna).sum()),
            "ena24_neg_noche": int((~e.positiva & e.nocturna).sum()),
            "inat_pos": int(i.positiva.sum()), "inat_neg": int((~i.positiva).sum())}


def leer_congelados(ruta):
    """umbrales_congelados.csv: un modelo por fila, con los umbrales fijados en validación (D27)."""
    tab = pd.read_csv(ruta, dtype=str, keep_default_na=False)
    faltan = COLUMNAS_CONGELADOS - set(tab.columns)
    if faltan:
        raise SystemExit(f"{ruta}: faltan las columnas {sorted(faltan)}")
    if tab.run_id.duplicated().any():
        raise SystemExit(f"{ruta}: hay modelos repetidos: {sorted(tab.run_id[tab.run_id.duplicated()])}")
    for c in ("umbral_B", "umbral_A", "umbral_solo_recall", "umbral_min_falsas"):
        tab[c] = tab[c].map(lambda s: float(s) if s.strip() else float("nan"))
    if tab.umbral_B.isna().any():
        raise SystemExit(f"{ruta}: hay modelos sin umbral B: {sorted(tab.run_id[tab.umbral_B.isna()])}")
    return tab.set_index("run_id")


def iguales(a, b):
    a, b = float(a), float(b)
    if math.isnan(a) or math.isnan(b):
        return math.isnan(a) and math.isnan(b)
    return abs(a - b) <= TOL_IGUAL


# ---------------------------------------------------------------------------------------------
# Presentación
# ---------------------------------------------------------------------------------------------
def corto(rid):
    """e1b_n_deg0_s1 -> E1b; coco_n_sinentrenar -> COCO."""
    if rid.startswith("coco"):
        return "COCO"
    p = rid.split("_")[0]
    return p[0].upper() + p[1:]


def frac(k, n, lo, hi, dec=2):
    if not n or pd.isna(k):
        return "-"
    return f"{int(k)}/{int(n)} = {k / n:.{dec}f} [{lo:.{dec}f}-{hi:.{dec}f}]"


def leer_meta(valor, lo, hi, meta, mayor, n=None, unidad=""):
    """Lectura de una meta (D27, punto 4): alcanzada si lo es la estimación puntual; si el intervalo
    cruza la meta, se dice que con esa muestra no se puede afirmar con confianza."""
    if valor is None or pd.isna(valor):
        return "sin dato"
    alcanzada = valor >= meta if mayor else valor < meta
    if lo is None or pd.isna(lo):
        return "alcanzada" if alcanzada else "NO alcanzada"
    cruza = lo < meta <= hi
    if alcanzada and not cruza:
        return "alcanzada"
    if alcanzada:
        return (f"alcanzada en la estimación puntual; el intervalo [{lo:.3f}-{hi:.3f}] cruza la meta: "
                f"con {n} {unidad} no se puede afirmar con confianza")
    if cruza:
        return f"NO alcanzada en la estimación puntual; el intervalo [{lo:.3f}-{hi:.3f}] cruza la meta"
    return "NO alcanzada"


def solapan(a_lo, a_hi, b_lo, b_hi):
    return a_lo <= b_hi and b_lo <= a_hi


def piso4(x):
    """Redondeo hacia abajo a 4 decimales, como el umbral A de la versión 2 y de umbrales_congelados.csv."""
    return x if pd.isna(x) else math.floor(float(x) * 1e4 + 1e-9) / 1e4


# ---------------------------------------------------------------------------------------------
# Modo de la versión 2
# ---------------------------------------------------------------------------------------------
def modo_v2(args, base):
    if args.conjunto != "val":
        raise SystemExit("Sin --umbrales-de solo se calcula la regla B sobre validación. Sobre prueba se aplican "
                         "los umbrales congelados (D27): añadir --umbrales-de.")
    out = Path(args.out) if args.out else base / "umbral_opcion_b.csv"
    if out.exists() and not args.sobrescribir:
        raise SystemExit(f"Ya existe {out}. Para reemplazarlo, añadir --sobrescribir.")
    img, met, det, ruta_det = leer_cuaderno(base)
    img = img[img.conjunto == args.conjunto].copy()
    if det is None:
        print(f"AVISO: no se encontró {ruta_det}; no se calcularán precisión y recall de cajas.")
    else:
        det = det[det.conjunto == args.conjunto]

    sobre = set(met.umbral_sobre.unique())
    if sobre != {"ena24"}:
        raise SystemExit(f"umbral_metricas.csv se generó con umbral_sobre={sobre}; esta regla supone 'ena24'.")

    modelos = [c[len("maxconf_"):] for c in img.columns if c.startswith("maxconf_")]
    e_pos = img[(img.fuente == "ena24") & img.positiva]
    print(f"Conjunto '{args.conjunto}': {len(img)} imágenes; ENA24 con oso {len(e_pos)}; "
          f"negativos ENA24 {int(((img.fuente == 'ena24') & ~img.positiva).sum())}, "
          f"iNaturalist {int(((img.fuente == 'inat') & ~img.positiva).sum())}")
    print(f"Regla B: recall por imagen >= {args.recall_imagen} y recall de cajas >= 0.90 en ENA24, "
          f"falsas alarmas < {args.max_falsas} por fuente\n")

    res, tabla = regla_b(img, met, det, args.conjunto, modelos, args.recall_imagen, args.max_falsas)
    print("Umbrales (regla A = recall de cajas 0.90; regla B = la de esta revisión; NaN = inalcanzable):")
    with pd.option_context("display.max_colwidth", 200, "display.width", 250):
        print(res.drop(columns="estado").round(4).to_string(index=False))
    print("\nEstado de cada modelo:")
    for r in res.itertuples():
        print(f"   {r.run_id:<22} {r.estado}")

    for part in PARTICIONES:
        sub = tabla[tabla.particion == part]
        print(f"\n=== {args.conjunto} | {TITULOS[part]} | regla B ===")
        print(pd.DataFrame({
            "modelo": sub.run_id, "umbral": sub.umbral.round(4),
            "P caja": sub.P_caja.round(3), "R caja": sub.R_caja.round(3),
            "recall por imagen": [frac(r.pos_detectadas, r.n_pos, r.ri_ic_inf, r.ri_ic_sup) for r in sub.itertuples()],
            "falsas alarmas": [frac(r.neg_con_alarma, r.n_neg, r.fa_ic_inf, r.fa_ic_sup) for r in sub.itertuples()],
        }).to_string(index=False))

    tabla.merge(res, on="run_id").to_csv(out, index=False)
    print(f"\nResultados guardados en {out}")


# ---------------------------------------------------------------------------------------------
# Modo de la evaluación final (D27)
# ---------------------------------------------------------------------------------------------
def modo_final(args, base):
    conj = args.conjunto
    if conj != "test":
        raise SystemExit("Con --umbrales-de, el conjunto que se lee es el de prueba (--conjunto test).")
    raiz = Path(args.raiz)
    salidas = {"val": base / "umbral_opcion_b_val.csv", "b": base / f"umbral_opcion_b_{conj}.csv",
               "solo": base / f"umbral_solo_recall_{conj}.csv", "txt": base / f"salida_calcular_umbral_{conj}.txt"}
    if not args.solo_control:
        for ruta in salidas.values():
            if ruta.exists() and not args.sobrescribir:
                raise SystemExit(f"Ya existe {ruta}. Para reemplazarlo, añadir --sobrescribir.")
    for ruta in (base / "umbral_imagenes.csv", base / "umbral_metricas.csv", base / "umbral_detecciones.csv.gz",
                 Path(args.umbrales_de)):
        if not ruta.exists():
            raise SystemExit(f"No existe {ruta}. Correr desde la raíz del proyecto o revisar --dir y --umbrales-de.")

    decir("== 1. Entradas ==")
    decir(f"Python {sys.version.split()[0]} | pandas {pd.__version__} | numpy {np.__version__}")
    cong = leer_congelados(Path(args.umbrales_de))
    img, met, det, _ = leer_cuaderno(base)
    if set(met.umbral_sobre.unique()) != {"ena24"}:
        raise SystemExit("umbral_metricas.csv no se generó con umbral_sobre = 'ena24'.")
    img_v, img_t = img[img.conjunto == "val"].copy(), img[img.conjunto == conj].copy()
    det_v, det_t = det[det.conjunto == "val"], det[det.conjunto == conj]
    presentes = [c[len("maxconf_"):] for c in img.columns if c.startswith("maxconf_")]
    modelos = [m for m in cong.index if m in presentes]          # en el orden de umbrales_congelados.csv
    ausentes = [m for m in cong.index if m not in presentes]
    sobrantes = [m for m in presentes if m not in cong.index]
    decir(f"Umbrales congelados: {args.umbrales_de} ({len(cong)} modelos)")
    decir(f"Corrida nueva: {base} | validación {len(img_v)} fotos, {conj} {len(img_t)} fotos | "
          f"{len(modelos)} de los {len(cong)} modelos")
    for m in ausentes:
        decir(f"   AUSENTE: {m} no está en la corrida nueva")
    for m in sobrantes:
        decir(f"   {m} está en la corrida nueva pero no tiene umbral congelado: no se lee")

    # ------------------------------------------------------------------ 2. controles
    decir()
    decir("== 2. Controles (D27, punto 7), antes de leer nada de prueba ==")
    fallos, diferencias = [], []

    decir("Control 1: fotos de validación y de prueba frente al informe de preparación")
    for nombre, sub in (("val", img_v), (conj, img_t)):
        obt = conteos(sub)
        malos = {k: (v, ESPERADO[nombre][k]) for k, v in obt.items() if v != ESPERADO[nombre][k]}
        decir(f"   {nombre:<5} {obt['imagenes']} fotos, {obt['positivas']} con oso, {obt['cajas']} cajas -> "
              f"{'coincide' if not malos else 'NO COINCIDE: ' + str(malos)}")
        if malos:
            fallos.append(f"conteos de '{nombre}'")

    decir("Control 2: la regla B recalculada sobre la validación nueva repite los umbrales congelados y su origen")
    res_v, tabla_v = regla_b(img_v, met, det_v, "val", modelos)
    res_v_idx, cache = res_v.set_index("run_id"), {}
    decir(f"   {'modelo':<20} {'umbral B':>9} {'congelado':>9}  {'conf. máx. por foto: dif. máx. (fotos)':<40} resultado")
    for rid in modelos:
        c, r, difs = cong.loc[rid], res_v_idx.loc[rid], []
        for campo_r, campo_c in (("umbral_regla_B", "umbral_B"), ("umbral_regla_A", "umbral_A"),
                                 ("umbral_recall_imagen", "umbral_solo_recall"), ("umbral_min_falsas", "umbral_min_falsas")):
            if not iguales(r[campo_r], c[campo_c]):
                difs.append(f"{campo_r} {r[campo_r]:.4f} (congelado {c[campo_c]:.4f})")
        if r.estado != c.estado_validacion:
            difs.append("estado")
        ruta_o = raiz / c.archivo_origen
        if ruta_o not in cache:
            if not ruta_o.exists() or not (ruta_o.parent / "umbral_imagenes.csv").exists():
                raise SystemExit(f"No existe {ruta_o} o su umbral_imagenes.csv: correr desde la raíz del proyecto o usar --raiz.")
            io = pd.read_csv(ruta_o.parent / "umbral_imagenes.csv")
            cache[ruta_o] = (pd.read_csv(ruta_o), io[io.conjunto == "val"])
        orig, img_o = cache[ruta_o]
        o = orig[orig.run_id == rid].set_index("particion")
        t = tabla_v[tabla_v.run_id == rid].set_index("particion")
        if len(o) != len(PARTICIONES):
            difs.append(f"el archivo de origen no tiene las cinco particiones de {rid}")
        else:
            for part in PARTICIONES:
                for campo in ("umbral", "n_pos", "pos_detectadas", "n_neg", "neg_con_alarma", "P_caja", "R_caja"):
                    if not iguales(t.loc[part, campo], o.loc[part, campo]):
                        difs.append(f"{part}.{campo} {t.loc[part, campo]} (origen {o.loc[part, campo]})")
        col = "maxconf_" + rid
        if col not in img_o.columns:
            difs.append(f"{col} no está en el umbral_imagenes.csv de origen")
            texto_conf = "sin columna en el origen"
        else:
            m = img_v[["archivo", col]].merge(img_o[["archivo", col]], on="archivo", how="outer",
                                               suffixes=("", "_ant"), indicator=True)
            if (m._merge != "both").any():
                difs.append(f"{int((m._merge != 'both').sum())} fotos de validación no coinciden con el origen")
                texto_conf = "fotos distintas"
            else:
                d = (m[col] - m[col + "_ant"]).abs()
                n_d = int((d > 0).sum())
                texto_conf = f"{d.max():.4f} ({n_d} {'foto' if n_d == 1 else 'fotos'} con alguna diferencia)"
        estado = "repite" if not difs else "NO REPITE"
        decir(f"   {rid:<20} {r.umbral_regla_B:>9.4f} {c.umbral_B:>9.4f}  {texto_conf:<40} {estado}")
        for dd in difs[:6]:
            decir(f"      {dd}")
        if len(difs) > 6:
            decir(f"      ... y {len(difs) - 6} diferencias más")
        if difs:
            diferencias.append(rid)

    decir(f"Control 3: mAP común de validación frente a {args.map_anterior} (se acepta hasta {TOL_MAP})")
    ruta_map, ruta_ant = base / "map_comun.csv", Path(args.map_anterior)
    mp = map_t = None
    if not ruta_map.exists() or not ruta_ant.exists():
        decir(f"   falta {ruta_map if not ruta_map.exists() else ruta_ant}")
        fallos.append("mAP común (faltan archivos)")
    else:
        mp, ma = pd.read_csv(ruta_map), pd.read_csv(ruta_ant)
        map_t = mp[mp.conjunto == conj]
        a = mp[mp.conjunto == "val"].set_index(["run_id", "particion"])
        b = ma[ma.conjunto == "val"].set_index(["run_id", "particion"])
        comunes = a.index.intersection(b.index)
        if len(comunes) == 0:
            decir("   ningún modelo en común con la evaluación anterior")
            fallos.append("mAP común (nada que comparar)")
        else:
            dif = pd.concat([(a.loc[comunes, c] - b.loc[comunes, c]).abs() for c in ("mAP50_95_coco", "mAP50_coco")], axis=1).max(axis=1)
            fuera = dif[dif > TOL_MAP]
            modelos_ant = sorted(set(b.index.get_level_values(0)))
            decir(f"   {len(comunes)} pares de modelo y partición ({len(modelos_ant)} modelos), dos cifras cada uno; "
                  f"mayor diferencia {dif.max():.6f} -> {'repite' if fuera.empty else 'NO REPITE'}")
            for (rid, part), v in fuera.items():
                decir(f"      {rid:<20} {part:<12} diferencia {v:.6f}")
            sin_nuevo = [m for m in modelos_ant if m not in set(a.index.get_level_values(0))]
            if sin_nuevo:
                decir(f"   la corrida nueva no tiene el mAP de {sin_nuevo}")
                inesperados = [m for m in sin_nuevo if m not in ausentes]   # los ausentes se tratan más abajo
                if inesperados:
                    fallos.append(f"mAP común (faltan {inesperados} en map_comun.csv)")
            if not fuera.empty:
                diferencias.append("mAP común")
        if map_t.empty:
            decir(f"   AVISO: map_comun.csv no tiene filas de '{conj}': la lectura de mAP quedará vacía")

    decir()
    if fallos:
        decir(f"NO PASAN LOS CONTROLES ({'; '.join(fallos)}). No se lee prueba hasta explicarlo (D27, punto 8).")
        raise SystemExit(1)
    if ausentes and not args.permitir_ausentes:
        decir(f"Faltan modelos en la corrida nueva: {ausentes}. Si falta su archivo de pesos, quedan fuera y se "
              "declara (D27, punto 8): volver a correr con --permitir-ausentes. Si fue un error de INCLUIR, "
              "corregirlo y repetir la corrida.")
        raise SystemExit(1)
    if diferencias and not args.aceptar_diferencias:
        decir(f"NO PASAN LOS CONTROLES: hay diferencias en {diferencias}. No se lee prueba hasta explicarlas. "
              "Si la causa es del entorno, no se puede evitar y es pequeña (D27, punto 8), volver a correr con "
              "--aceptar-diferencias: se usan igual los umbrales congelados y queda escrito en la salida.")
        raise SystemExit(1)
    if ausentes:
        decir(f"AVISO (D27, punto 8): quedan fuera {ausentes}, ausentes de la corrida nueva.")
    if diferencias:
        decir(f"AVISO (D27, punto 8): se sigue con diferencias aceptadas en {diferencias}; se usan los umbrales congelados.")
    decir("Los controles pasan." if not (ausentes or diferencias) else "Los controles pasan con los avisos de arriba.")
    if args.solo_control:
        decir("Se pidió solo el control: no se lee prueba ni se escriben salidas.")
        return

    # ------------------------------------------------------------------ 3. lectura de prueba
    filas_t, filas_vc, filas_s = [], [], []
    for rid in modelos:
        t = float(cong.loc[rid, "umbral_B"])
        filas_t += por_particion(img_t, det_t, rid, t, extra=True)
        filas_vc += por_particion(img_v, det_v, rid, t, extra=True)
        ts = float(cong.loc[rid, "umbral_solo_recall"])
        if rid in SOLO_RECALL and not math.isnan(ts):
            filas_s += [dict(f, conjunto=conj) for f in por_particion(img_t, det_t, rid, ts, extra=True)]
    tt = pd.DataFrame(filas_t).set_index(["run_id", "particion"])
    tv = pd.DataFrame(filas_vc).set_index(["run_id", "particion"])

    def mapa(rid, part, col="mAP50_95_coco", conjunto=conj):
        if mp is None:
            return float("nan")
        s = mp[(mp.run_id == rid) & (mp.particion == part) & (mp.conjunto == conjunto)][col]
        return float(s.iloc[0]) if len(s) else float("nan")

    nconj = NOMBRE_CONJUNTO.get(conj, conj)
    decir()
    if PRINCIPAL in modelos:
        p, v = tt.loc[(PRINCIPAL, "ena24")], tv.loc[(PRINCIPAL, "ena24")]
        pi = tt.loc[(PRINCIPAL, "inat")]
        decir(f"== 3. Resultado principal (D27): E1 en ENA24 de {nconj}, umbral {cong.loc[PRINCIPAL, 'umbral_B']:.4f} ==")
        decir(f"   Fotos con oso detectadas:  {frac(p.pos_detectadas, p.n_pos, p.ri_ic_inf, p.ri_ic_sup, 3):<32} "
              f"(validación: {int(v.pos_detectadas)}/{int(v.n_pos)})")
        decir(f"   Falsas alarmas en ENA24:   {frac(p.neg_con_alarma, p.n_neg, p.fa_ic_inf, p.fa_ic_sup, 3):<32} "
              f"(validación: {int(v.neg_con_alarma)}/{int(v.n_neg)})")
        decir(f"   Falsas alarmas en iNat.:   {frac(pi.neg_con_alarma, pi.n_neg, pi.fa_ic_inf, pi.fa_ic_sup, 3):<32} "
              f"(validación: {int(tv.loc[(PRINCIPAL, 'inat')].neg_con_alarma)}/{int(tv.loc[(PRINCIPAL, 'inat')].n_neg)})")
        decir(f"   Cajas en ENA24: precisión {frac(p.aciertos, p.n_detecciones, p.P_ic_inf, p.P_ic_sup, 3)}; "
              f"recall {frac(p.aciertos, p.n_cajas, p.R_ic_inf, p.R_ic_sup, 3)}")
        m50, m5095 = mapa(PRINCIPAL, "ena24", "mAP50_coco"), mapa(PRINCIPAL, "ena24")
        decir(f"   mAP de pycocotools en ENA24: mAP50 {m50:.4f}, mAP50-95 {m5095:.4f}")
        decir("   Metas (criterios, apartado 1.1; lectura de D27, punto 4):")
        decir(f"      recall por imagen >= {META_RECALL_IMAGEN:.2f}: "
              f"{leer_meta(p.recall_imagen, p.ri_ic_inf, p.ri_ic_sup, META_RECALL_IMAGEN, True, int(p.n_pos), 'fotos con oso')}")
        decir(f"      recall de cajas >= {META_RECALL_CAJAS:.2f}: "
              f"{leer_meta(p.R_caja, p.R_ic_inf, p.R_ic_sup, META_RECALL_CAJAS, True, int(p.n_cajas), 'cajas')}")
        decir(f"      precisión de cajas >= {META_PRECISION_CAJAS:.2f}: "
              f"{leer_meta(p.P_caja, p.P_ic_inf, p.P_ic_sup, META_PRECISION_CAJAS, True, int(p.n_detecciones), 'detecciones')}")
        decir(f"      falsas alarmas < {META_FALSAS:.0%} en ENA24: "
              f"{leer_meta(p.falsas_alarmas, p.fa_ic_inf, p.fa_ic_sup, META_FALSAS, False, int(p.n_neg), 'fotos sin oso')}")
        decir(f"      falsas alarmas < {META_FALSAS:.0%} en iNaturalist: "
              f"{leer_meta(pi.falsas_alarmas, pi.fa_ic_inf, pi.fa_ic_sup, META_FALSAS, False, int(pi.n_neg), 'fotos sin oso')}")
        decir(f"      mAP50 >= {META_MAP50:.2f}: {leer_meta(m50, None, None, META_MAP50, True)}")
        decir("   En validación el umbral se eligió para dar 0.955 de recall por imagen en ENA24; que prueba quede "
              "algo por debajo es lo esperable (D27, punto 4).")
    else:
        decir(f"== 3. Resultado principal: {PRINCIPAL} no está en la corrida ==")

    decir()
    decir(f"== 4. Regla B en {nconj}, por partición (umbrales congelados; entre paréntesis, validación) ==")
    for part in PARTICIONES:
        decir()
        decir(f"=== {nconj} | {TITULOS[part]} ===")
        filas = []
        for rid in modelos:
            r, rv = tt.loc[(rid, part)], tv.loc[(rid, part)]
            filas.append({"modelo": rid, "umbral": f"{r.umbral:.4f}",
                          "P caja": "-" if pd.isna(r.P_caja) else f"{r.P_caja:.3f}",
                          "R caja": "-" if pd.isna(r.R_caja) else f"{r.R_caja:.3f}",
                          "recall por imagen": frac(r.pos_detectadas, r.n_pos, r.ri_ic_inf, r.ri_ic_sup),
                          "(val.)": f"{int(rv.pos_detectadas)}/{int(rv.n_pos)}",
                          "falsas alarmas": frac(r.neg_con_alarma, r.n_neg, r.fa_ic_inf, r.fa_ic_sup),
                          "(val.) ": f"{int(rv.neg_con_alarma)}/{int(rv.n_neg)}"})
        decir(pd.DataFrame(filas).to_string(index=False))

    decir()
    decir(f"== 5. mAP de {nconj} (pycocotools, D26) y comparaciones de D27, punto 5 ==")
    if map_t is None or map_t.empty:
        decir("   Sin filas de mAP de prueba en map_comun.csv: no se puede leer.")
    else:
        filas = []
        for rid in modelos:
            filas.append({"modelo": rid,
                          "mAP50-95 global": mapa(rid, "global"), "mAP50 global": mapa(rid, "global", "mAP50_coco"),
                          "mAP50-95 ENA24": mapa(rid, "ena24"), "mAP50-95 iNat": mapa(rid, "inat"),
                          "(val. mAP50-95 global)": mapa(rid, "global", conjunto="val")})
        decir(pd.DataFrame(filas).round(4).to_string(index=False))

        def media(grupo, part="global", col="mAP50_95_coco"):
            vals = [mapa(r, part, col) for r in grupo]
            return float(np.mean(vals)) if all(not math.isnan(x) for x in vals) else float("nan")

        def comparar(nombre_a, ga, nombre_b, gb, part, margen, col="mAP50_95_coco"):
            ma_, mb_ = media(ga, part, col), media(gb, part, col)
            if math.isnan(ma_) or math.isnan(mb_):
                return f"falta algún modelo de {nombre_a} o {nombre_b}"
            d = ma_ - mb_
            lectura = (f"queda por encima {nombre_a if d > 0 else nombre_b}" if abs(d) > margen else "empate")
            return f"{nombre_a} {ma_:.4f} - {nombre_b} {mb_:.4f} = {d:+.4f} (margen {margen}) -> {lectura}"

        decir()
        decir("Arquitecturas (media de E6 y E6b frente a media de E4 y E4b):")
        decir(f"   mAP50-95 global: {comparar('RT-DETRv3', GRUPO_RTDETR, 'YOLO26m', GRUPO_YOLO26M, 'global', MARGEN_GLOBAL)}")
        for part, nombre in (("ena24", "ENA24"), ("inat", "iNaturalist")):
            decir(f"   mAP50-95 {nombre}: {comparar('RT-DETRv3', GRUPO_RTDETR, 'YOLO26m', GRUPO_YOLO26M, part, MARGEN_FUENTE)}")
        decir(f"   mAP50 global (informativo): {comparar('RT-DETRv3', GRUPO_RTDETR, 'YOLO26m', GRUPO_YOLO26M, 'global', MARGEN_GLOBAL, 'mAP50_coco')}")
        for rid in APARTE:
            if rid in modelos:
                decir(f"   Aparte, {corto(rid)} (200 épocas, una semilla): {mapa(rid, 'global'):.4f}; "
                      f"la media de RT-DETRv3 queda {media(GRUPO_RTDETR) - mapa(rid, 'global'):+.4f}")
        decir("Tamaños de YOLO26 (media de las dos semillas, mAP50-95 global; entre corchetes, el rango):")
        for nombre, grupo in TAMANOS.items():
            vals = [mapa(r, "global") for r in grupo]
            decir(f"   {nombre:<7} {media(grupo):.4f} [{min(vals):.4f}-{max(vals):.4f}]")
        nombres = list(TAMANOS)
        for i in range(len(nombres)):
            for j in range(i + 1, len(nombres)):
                decir(f"   {comparar(nombres[i], TAMANOS[nombres[i]], nombres[j], TAMANOS[nombres[j]], 'global', MARGEN_GLOBAL)}")

    decir()
    decir("== 6. Por imagen: pares de modelos cuyos intervalos de Wilson NO se solapan (D27, punto 5) ==")
    decir("   Solo estos pares pueden describirse como diferentes; los demás no se declaran distintos.")
    decir("   Se lee \"A > B, C\": el intervalo de A queda entero por encima de los de B y C.")
    for part in ("ena24", "inat", "global"):
        for metrica, lo, hi in (("recall por imagen", "ri_ic_inf", "ri_ic_sup"), ("falsas alarmas", "fa_ic_inf", "fa_ic_sup")):
            por_alto = {}
            for i in range(len(modelos)):
                for j in range(i + 1, len(modelos)):
                    a, b = tt.loc[(modelos[i], part)], tt.loc[(modelos[j], part)]
                    if not solapan(a[lo], a[hi], b[lo], b[hi]):
                        alto, bajo = (modelos[i], modelos[j]) if a[lo] > b[hi] else (modelos[j], modelos[i])
                        por_alto.setdefault(alto, []).append(bajo)
            decir(f"   {TITULOS[part]}, {metrica}:")
            if not por_alto:
                decir("      ninguno")
            for alto in modelos:                                   # en el orden de umbrales_congelados.csv
                if alto in por_alto:
                    bajos = [corto(m) for m in modelos if m in por_alto[alto]]
                    decir(f"      {corto(alto)} > {', '.join(bajos)}")

    decir()
    decir("== 7. Ablación con el umbral solo por recall (como en validación; D21 no se revisa) ==")
    if filas_s:
        ts_ = pd.DataFrame(filas_s)
        for part in ("ena24", "inat"):
            sub = ts_[ts_.particion == part]
            decir(f"=== {nconj} | {TITULOS[part]} | umbral solo por recall ===")
            decir(pd.DataFrame({
                "modelo": sub.run_id, "umbral": sub.umbral.map(lambda x: f"{x:.4f}"),
                "P caja": sub.P_caja.round(3), "R caja": sub.R_caja.round(3),
                "recall por imagen": [frac(r.pos_detectadas, r.n_pos, r.ri_ic_inf, r.ri_ic_sup) for r in sub.itertuples()],
                "falsas alarmas": [frac(r.neg_con_alarma, r.n_neg, r.fa_ic_inf, r.fa_ic_sup) for r in sub.itertuples()],
            }).to_string(index=False))
    else:
        decir("   Ninguno de los modelos de esta lectura está en la corrida.")

    decir()
    decir(f"== 8. Umbral A (informativo; lo calcula el cuaderno sobre validación y lo aplica a {nconj}) ==")
    filas = []
    for rid in modelos:
        fe = met[(met.run_id == rid) & (met.conjunto == conj) & (met.particion == "ena24")]
        fi = met[(met.run_id == rid) & (met.conjunto == conj) & (met.particion == "inat")]
        if fe.empty or pd.isna(fe.umbral.iloc[0]):
            filas.append({"modelo": rid, "umbral A": "inalcanzable", "ENA24 con oso": "-", "ENA24 falsas": "-",
                          "iNat con oso": "-", "iNat falsas": "-"})
            continue
        fe, fi = fe.iloc[0], fi.iloc[0]
        filas.append({"modelo": rid, "umbral A": f"{piso4(fe.umbral):.4f}",
                      "ENA24 con oso": f"{int(fe.pos_detectadas)}/{int(fe.n_pos)}",
                      "ENA24 falsas": f"{int(fe.neg_con_alarma)}/{int(fe.n_neg)}",
                      "iNat con oso": f"{int(fi.pos_detectadas)}/{int(fi.n_pos)}",
                      "iNat falsas": f"{int(fi.neg_con_alarma)}/{int(fi.n_neg)}"})
    decir(pd.DataFrame(filas).to_string(index=False))

    # ------------------------------------------------------------------ salidas
    res_v_out = tabla_v.merge(res_v, on="run_id")
    res_v_out.to_csv(salidas["val"], index=False)
    info = cong[["umbral_A", "umbral_solo_recall", "umbral_min_falsas", "umbral_B", "estado_validacion",
                 "archivo_origen"]].rename(columns={"umbral_A": "umbral_regla_A", "umbral_solo_recall": "umbral_recall_imagen",
                                                    "umbral_B": "umbral_regla_B", "estado_validacion": "estado"})
    out_b = pd.DataFrame(filas_t).merge(info, left_on="run_id", right_index=True)
    out_b.insert(0, "conjunto", conj)
    out_b.to_csv(salidas["b"], index=False)
    pd.DataFrame(filas_s).to_csv(salidas["solo"], index=False)
    decir()
    decir(f"Resultados guardados en {salidas['b']}, {salidas['solo']}, {salidas['val']} y {salidas['txt']}")
    salidas["txt"].write_text("\n".join(INFORME) + "\n", encoding="utf-8")


def main():
    ap = argparse.ArgumentParser(description="Regla B del umbral y lectura de la evaluación final (D27).")
    ap.add_argument("--dir", default="docs/modelado", help="Carpeta con los archivos de la celda 7 del cuaderno")
    ap.add_argument("--conjunto", default=None,
                    help="Sin --umbrales-de: val (el único permitido). Con --umbrales-de: test (por defecto)")
    ap.add_argument("--recall-imagen", type=float, default=0.95)
    ap.add_argument("--max-falsas", type=float, default=0.10)
    ap.add_argument("--out", default=None, help="Modo de la versión 2: CSV de salida (por defecto <dir>/umbral_opcion_b.csv)")
    ap.add_argument("--umbrales-de", default=None,
                    help="umbrales_congelados.csv: activa el modo de la evaluación final (D27)")
    ap.add_argument("--map-anterior", default="docs/modelado/eval_p33/map_comun.csv",
                    help="map_comun.csv de la evaluación anterior, que la validación nueva tiene que repetir")
    ap.add_argument("--raiz", default=".", help="Raíz del proyecto, para los archivos de origen de umbrales_congelados.csv")
    ap.add_argument("--solo-control", action="store_true", help="Detenerse después de los controles")
    ap.add_argument("--permitir-ausentes", action="store_true",
                    help="Seguir aunque falten modelos en la corrida nueva (D27, punto 8: quedan fuera y se declara)")
    ap.add_argument("--aceptar-diferencias", action="store_true",
                    help="Seguir con diferencias pequeñas del entorno en los controles (D27, punto 8); queda escrito")
    ap.add_argument("--sobrescribir", action="store_true", help="Reemplazar los archivos de salida si ya existen")
    args = ap.parse_args()
    with contextlib.suppress(Exception):           # que una consola rara no tumbe el script por un carácter
        sys.stdout.reconfigure(errors="replace")
    base = Path(args.dir)
    if args.umbrales_de:
        args.conjunto = args.conjunto or "test"
        modo_final(args, base)
    else:
        args.conjunto = args.conjunto or "val"
        modo_v2(args, base)


if __name__ == "__main__":
    main()
