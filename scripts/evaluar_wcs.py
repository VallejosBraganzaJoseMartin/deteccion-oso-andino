#!/usr/bin/env python3
"""
evaluar_wcs.py

Evaluación externa con las fotos de oso andino de WCS Camera Traps (ficha D27, puntos 2, 3, 5, 7.4, 7.5, 8 y 9.6;
actividad 3.12 de la matriz). Tres fases, que se corren por separado y en este orden, desde la raíz del proyecto:

    python scripts\\evaluar_wcs.py --fase control
    python scripts\\evaluar_wcs.py --fase detectar
    python scripts\\evaluar_wcs.py --fase lectura

1. control (D27, puntos 7.4 y 7.5). Ningún modelo pasa por WCS en esta fase.
   - La lista de fotos: revision_manual_wcs.csv unida a las fotos originales por los campos del nombre de cada copia
     (wcs_NNN_<ubicación>_sNN_fNN_<archivo>.jpg: ubicación, número de secuencia, foto y archivo original), no por la
     columna copia_revision de wcs_descarga.csv, que está corrida en 48 filas (nota del 20 de noviembre en D27).
     Tiene que dar 362 fotos con oso, 41 sin oso y 59 dudosas (7.5), 35 secuencias con oso, 13 eventos (ubicación y
     fecha del reloj de la cámara) y 8 ubicaciones.
   - Cada copia contra su original: las copias de data/revisar/wcs/<categoría>/ tienen que ser exactamente las de la
     revisión, y cada una tiene que parecerse más a su propio original que a cualquier otra foto de su ubicación. La
     comparación rehace lo que hizo descargar_wcs.py (reducir a 1600 px con LANCZOS) y mide la diferencia media de
     gris a la mitad de esa resolución, sin la banda de texto de la copia ni las cajas verdes dibujadas.
   - Los umbrales congelados (umbrales_congelados.csv, con su md5) y las detecciones de RT-DETRv3 sobre WCS que se
     exportaron en Kaggle (con su md5 registrado en experimentos.md). De estas solo se cuentan fotos y filas.
   - El control 7.4: cada modelo de Ultralytics pasa en CPU por las 598 fotos de validación y tiene que repetir, con
     0.001 o menos, la confianza máxima de cada foto del umbral_imagenes.csv de la evaluación de donde sale su
     umbral (la carpeta del archivo_origen de umbrales_congelados.csv). Mismos parámetros que el cuaderno de
     evaluación: imgsz 640, una foto por vez, confianza desde 0.001 y, en el modelo COCO, solo la clase bear (21).
   Escribe wcs_fotos.csv, wcs_control_cpu_val.csv, wcs_registro.csv y salida_wcs_control.txt. Si algo no pasa,
   termina con código 1.

2. detectar. Solo si el control pasó con los mismos pesos (se comprueba el md5 de cada uno). Pasa los modelos de
   Ultralytics por las 462 fotos originales de WCS, con los mismos parámetros, y guarda sus detecciones en
   detecciones_wcs_ultralytics.csv (sin comprimir, para que entre en git). No calcula ninguna métrica: solo cuenta
   fotos y filas. Después conviene hacer un commit, antes de la lectura, como con prueba (2f24c2c).

3. lectura (D27, punto 9.6), una sola vez. Comprueba el md5 de todas las detecciones (las de Ultralytics, contra el
   registro de la fase 2; las de RT-DETRv3, contra lo registrado) y calcula, para los 13 modelos y con el umbral B
   congelado de cada uno:
   - recall por imagen (362 fotos con oso) y falsas alarmas (41 sin oso), con intervalo de Wilson del 95 %;
   - recall por secuencia (35) y por evento (13), con su intervalo;
   - las mismas cifras por color o escala de grises, por día o noche según la hora (noche de 18:00 a 05:59) y por
     ubicación.
   Una foto tiene aviso si su confianza máxima, redondeada a 4 decimales como en umbral_imagenes.csv, es mayor o
   igual que el umbral (la misma comparación que calcular_umbral.py). Las diferencias entre modelos solo se
   describen (D27, punto 5). Escribe wcs_por_foto.csv, wcs_metricas.csv y salida_wcs_lectura.txt, y se niega a
   repetirse salvo con --sobrescribir, que deja escrito que es una repetición (D27, punto 8).

Todas las salidas van a --salida (por defecto docs/modelado/eval_final/wcs/). wcs_registro.csv guarda, fase por
fase, los md5 de las entradas y de las salidas: así cada fase comprueba que la anterior se hizo con los mismos
archivos.

Versión 1 (21 nov 2026). Probado en Linux con Python 3.14.6, Ultralytics 8.4.138, torch 2.15.0 (CPU), pandas 3.0.0,
numpy 2.4.2, Pillow 12.1.0 y OpenCV 4.13.0: con las tablas reales de WCS y los umbral_imagenes.csv reales, y con
fotos, pesos y detecciones sintéticos.
"""

import argparse
import contextlib
import hashlib
import math
import os
import platform
import re
import sys
import tempfile
import time
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

import numpy as np
import pandas as pd

VERSION = "1"

# ---------------------------------------------------------------------------------------------------------------
# Fijado en la ficha D27 (18 de noviembre de 2026) y en su nota del 20 de noviembre. No se cambia.
# ---------------------------------------------------------------------------------------------------------------
TOL_CONF = 0.001                   # 7.4: confianza máxima de cada foto de validación, CPU frente a la evaluación de origen
ESPERADO_CATEGORIAS = {"oso": 362, "sin_oso": 41, "duda": 59}       # 7.5
ESPERADO_FOTOS = 462
ESPERADO_SECUENCIAS = 40
ESPERADO_SECUENCIAS_CON_OSO = 35   # nota del 20 de noviembre en D27 (no 36)
ESPERADO_EVENTOS = 13
ESPERADO_UBICACIONES = 8
ESPERADO_VAL = 598
HORA_NOCHE_DESDE, HORA_NOCHE_HASTA = 18, 6       # noche de 18:00 a 05:59, por el reloj de la cámara (D27, punto 2)
MODELOS_D27 = ["e1_n_deg0_s0", "e1b_n_deg0_s1", "e3_s_deg0_s0", "e3b_s_deg0_s1", "e4_m_deg0_s0", "e4b_m_deg0_s1",
               "e7_m_deg0_s0", "e6_rtdetrv3r18_s0", "e6b_rtdetrv3r18_s1", "coco_n_sinentrenar",
               "a1_n_ena24_s0", "a1b_n_ena24_s1", "a2_n_inat_s0"]
EXTERNOS = ["e6_rtdetrv3r18_s0", "e6b_rtdetrv3r18_s1"]            # RT-DETRv3: detecciones exportadas en Kaggle
COCO = "coco_n_sinentrenar"
COCO_CLASE = 21                    # 'bear' en COCO, como en el cuaderno de evaluación
CONF_MIN = 0.001                   # como el cuaderno de evaluación
IMGSZ = 640
MD5_UMBRALES = "5d63222c5a786d09105445ca7d346bb5"                  # experimentos.md, tabla de md5 del 20 de noviembre
MD5_RTDETR_WCS = {"e6_rtdetrv3r18_s0": "11df7972abd6117566307b08e7041511",
                  "e6b_rtdetrv3r18_s1": "85866d7a54fa8dc59bb6b8d79964956b"}
FILAS_RTDETR_WCS = {"e6_rtdetrv3r18_s0": 125270, "e6b_rtdetrv3r18_s1": 138596}   # experimentos.md, informativo
# ---------------------------------------------------------------------------------------------------------------
LADO_COPIA = 1600                  # descargar_wcs.py: las copias de revisión se redujeron a 1600 px con LANCZOS
PATRON_COPIA = re.compile(r"^wcs_(?P<orden>\d{3})_(?P<loc>[A-Za-z0-9-]+)_s(?P<seq>\d+)_f(?P<foto>\d+)_(?P<stem>.+)\.jpg$")
EXT_IMG = {".jpg", ".jpeg", ".png"}
COLUMNAS_DET = ["archivo", "conf", "x1", "y1", "x2", "y2"]

NOMBRES = {"fotos": "wcs_fotos.csv", "control": "wcs_control_cpu_val.csv", "registro": "wcs_registro.csv",
           "salida_control": "salida_wcs_control.txt", "detecciones": "detecciones_wcs_ultralytics.csv",
           "salida_detectar": "salida_wcs_detectar.txt", "por_foto": "wcs_por_foto.csv",
           "metricas": "wcs_metricas.csv", "salida_lectura": "salida_wcs_lectura.txt"}

INFORME = []


def decir(texto=""):
    print(texto, flush=True)
    INFORME.append(str(texto))


def guardar_informe(ruta):
    ruta.write_text("\n".join(INFORME) + "\n", encoding="utf-8")


def md5(ruta):
    h = hashlib.md5()
    with open(ruta, "rb") as f:
        for bloque in iter(lambda: f.read(1 << 20), b""):
            h.update(bloque)
    return h.hexdigest()


def version_de(paquete):
    try:
        return version(paquete)
    except PackageNotFoundError:
        return "no instalado"


def corto(rid):
    """e1b_n_deg0_s1 -> E1b; coco_n_sinentrenar -> COCO (como calcular_umbral.py)."""
    if rid.startswith("coco"):
        return "COCO"
    p = rid.split("_")[0]
    return p[0].upper() + p[1:]


def wilson(k, n, z=1.96):
    """Intervalo de Wilson del 95 %, la misma fórmula que el cuaderno de evaluación y calcular_umbral.py."""
    if n == 0:
        return (float("nan"), float("nan"))
    p = k / n
    den = 1 + z * z / n
    centro = (p + z * z / (2 * n)) / den
    margen = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return (max(0.0, centro - margen), min(1.0, centro + margen))


def frac(k, n, dec=2):
    if not n:
        return "-"
    lo, hi = wilson(k, n)
    return f"{k}/{n} = {k / n:.{dec}f} [{lo:.{dec}f}-{hi:.{dec}f}]"


def a_booleano(serie):
    return serie.astype(str).str.lower().isin(["true", "1"])


def normalizar(ruta):
    """Clave de una ruta, igual en Windows y en Linux (Ultralytics devuelve la ruta absoluta de cada foto)."""
    return os.path.normcase(os.path.normpath(os.path.abspath(str(ruta))))


def escribir_csv(df, ruta, **kw):
    """Escribe entero y después renombra: si el proceso se corta, no queda un archivo a medias con el nombre final.
    El temporal no termina en .gz ni lleva otro nombre que el final dentro (el error del 20 de noviembre)."""
    temporal = ruta.with_name("tmp_" + ruta.name)
    df.to_csv(temporal, index=False, **kw)
    os.replace(temporal, ruta)


# ---------------------------------------------------------------------------------------------------------------
# Registro de las fases (md5 de entradas y salidas)
# ---------------------------------------------------------------------------------------------------------------
def leer_registro(ruta):
    if not ruta.exists():
        return pd.DataFrame(columns=["fase", "clave", "valor"])
    return pd.read_csv(ruta, dtype=str, keep_default_na=False)


def valor_registro(reg, fase, clave):
    s = reg[(reg.fase == fase) & (reg.clave == clave)].valor
    return s.iloc[-1] if len(s) else None


def guardar_registro(ruta, reg, fase, filas):
    """Reemplaza las filas de `fase` por `filas` (lista de (clave, valor)) y deja las de las otras fases."""
    nuevo = pd.DataFrame([{"fase": fase, "clave": k, "valor": str(v)} for k, v in filas])
    reg = pd.concat([reg[reg.fase != fase], nuevo], ignore_index=True)
    escribir_csv(reg, ruta)
    return reg


# ---------------------------------------------------------------------------------------------------------------
# Umbrales congelados
# ---------------------------------------------------------------------------------------------------------------
def leer_congelados(ruta, md5_esperado):
    if not ruta.exists():
        raise SystemExit(f"No existe {ruta}. Correr desde la raíz del proyecto o revisar --umbrales.")
    suma = md5(ruta)
    tab = pd.read_csv(ruta, dtype=str, keep_default_na=False)
    faltan = {"run_id", "umbral_B", "archivo_origen"} - set(tab.columns)
    if faltan:
        raise SystemExit(f"{ruta}: faltan las columnas {sorted(faltan)}")
    if sorted(tab.run_id) != sorted(MODELOS_D27):
        raise SystemExit(f"{ruta}: los modelos no son los 13 de D27: {sorted(tab.run_id)}")
    tab["umbral_B"] = tab.umbral_B.map(float)
    return tab.set_index("run_id"), suma, suma == md5_esperado


# ---------------------------------------------------------------------------------------------------------------
# 1a. Lista de fotos de WCS (D27, puntos 2 y 7.5)
# ---------------------------------------------------------------------------------------------------------------
def construir_lista(dir_wcs):
    rutas = {n: dir_wcs / n for n in ("wcs_oso_andino.csv", "wcs_descarga.csv", "revision_manual_wcs.csv")}
    for r in rutas.values():
        if not r.exists():
            raise SystemExit(f"No existe {r}. Correr desde la raíz del proyecto o revisar --wcs.")
    oso = pd.read_csv(rutas["wcs_oso_andino.csv"], dtype=str, keep_default_na=False)
    des = pd.read_csv(rutas["wcs_descarga.csv"], dtype=str, keep_default_na=False)
    rev = pd.read_csv(rutas["revision_manual_wcs.csv"], dtype=str, keep_default_na=False)
    for nombre, df, cols in (("wcs_oso_andino.csv", oso, {"image_id", "file_name", "location", "datetime", "fecha",
                                                          "seq_id", "frame_num", "estado_lila"}),
                             ("wcs_descarga.csv", des, {"image_id", "file_name", "copia_revision", "num_secuencia",
                                                        "location", "seq_id", "frame_num", "escala_grises"}),
                             ("revision_manual_wcs.csv", rev, {"archivo", "categoria_manual"})):
        faltan = cols - set(df.columns)
        if faltan:
            raise SystemExit(f"{nombre}: faltan las columnas {sorted(faltan)}")
    problemas = []
    if rev.archivo.duplicated().any():
        problemas.append(f"revision_manual_wcs.csv tiene copias repetidas: {sorted(rev.archivo[rev.archivo.duplicated()])[:3]}")
    partes = rev.archivo.str.extract(PATRON_COPIA)
    malos = rev.archivo[partes.orden.isna()]
    if len(malos):
        raise SystemExit(f"{len(malos)} copias no siguen el patrón wcs_NNN_<ubicación>_sNN_fNN_<archivo>.jpg, "
                         f"p. ej. {list(malos[:3])}")
    rev = rev.assign(loc=partes["loc"], seq=partes["seq"].astype(int), foto=partes["foto"].astype(int),
                     stem=partes["stem"])
    des = des.assign(stem=des.file_name.map(lambda s: Path(s).stem), seq=des.num_secuencia.astype(int),
                     foto=des.frame_num.astype(int))
    clave = ["location", "seq", "foto", "stem"]
    if des.duplicated(clave).any():
        raise SystemExit("wcs_descarga.csv tiene dos fotos con la misma ubicación, secuencia, foto y archivo.")
    u = rev.merge(des, left_on=["loc", "seq", "foto", "stem"], right_on=clave, how="outer", indicator=True,
                  suffixes=("_rev", ""))
    sin_original = u[u._merge == "left_only"].archivo.tolist()
    sin_revision = u[u._merge == "right_only"].file_name.tolist()
    if sin_original or sin_revision:
        raise SystemExit(f"La revisión y las fotos originales no se unen por los campos del nombre: "
                         f"{len(sin_original)} copias sin original (p. ej. {sin_original[:2]}) y {len(sin_revision)} "
                         f"originales sin copia (p. ej. {sin_revision[:2]}).")
    u = u.drop(columns="_merge")
    # Lo que habría dado la columna copia_revision (informativo: es la que está corrida)
    por_columna = dict(zip(des.copia_revision, des.file_name))
    u["copia_revision_daria"] = u.archivo.map(por_columna)
    corridas = u[u.copia_revision_daria != u.file_name]
    # Fecha, hora y secuencia de wcs_oso_andino.csv, comprobando que coincidan con wcs_descarga.csv
    u = u.merge(oso[["file_name", "image_id", "datetime", "fecha", "seq_id", "location", "frame_num", "estado_lila"]],
                on="file_name", how="left", suffixes=("", "_oso"), indicator=True)
    if (u._merge != "both").any():
        raise SystemExit(f"{int((u._merge != 'both').sum())} fotos de wcs_descarga.csv no están en wcs_oso_andino.csv")
    for c in ("image_id", "seq_id", "location", "frame_num"):
        if (u[c] != u[c + "_oso"]).any():
            problemas.append(f"la columna {c} no coincide entre wcs_descarga.csv y wcs_oso_andino.csv")
    hora = u.datetime.str.slice(11, 19)
    if not hora.str.match(r"^\d{2}:\d{2}:\d{2}$").all():
        raise SystemExit("Hay fechas sin hora en wcs_oso_andino.csv (columna datetime).")
    h = hora.str.slice(0, 2).astype(int)
    fotos = pd.DataFrame({
        "file_name": u.file_name, "image_id": u.image_id, "copia": u.archivo, "categoria": u.categoria_manual,
        "location": u.location, "seq_id": u.seq_id, "num_secuencia": u.seq.astype(int), "frame_num": u.foto.astype(int),
        "fecha": u.fecha, "hora": hora, "noche": (h >= HORA_NOCHE_DESDE) | (h < HORA_NOCHE_HASTA),
        "escala_grises": a_booleano(u.escala_grises), "evento": u.location + "_" + u.fecha,
        "estado_lila": u.estado_lila,
    })
    fotos["evaluada"] = fotos.categoria.isin(["oso", "sin_oso"])
    fotos = fotos.sort_values(["location", "fecha", "hora", "seq_id", "frame_num"]).reset_index(drop=True)
    cats = fotos.categoria.value_counts().to_dict()
    ev = fotos[fotos.evaluada]
    con_oso = ev[ev.categoria == "oso"]
    cuentas = {"fotos": len(fotos), "categorias": {c: int(cats.get(c, 0)) for c in ESPERADO_CATEGORIAS},
               "otras_categorias": {c: n for c, n in cats.items() if c not in ESPERADO_CATEGORIAS},
               "secuencias": fotos.seq_id.nunique(), "secuencias_con_oso": con_oso.seq_id.nunique(),
               "eventos": fotos.evento.nunique(), "eventos_con_oso": con_oso.evento.nunique(),
               "ubicaciones": fotos.location.nunique(), "ubicaciones_con_oso": con_oso.location.nunique(),
               "noche_evaluadas": {"oso": int(con_oso.noche.sum()), "sin_oso": int(ev[ev.categoria == "sin_oso"].noche.sum())},
               "gris_evaluadas": {"oso": int(con_oso.escala_grises.sum()),
                                  "sin_oso": int(ev[ev.categoria == "sin_oso"].escala_grises.sum())},
               "corridas": len(corridas), "secuencias_corridas": sorted(corridas.seq_id.unique())}
    if cuentas["fotos"] != ESPERADO_FOTOS:
        problemas.append(f"{cuentas['fotos']} fotos, se esperaban {ESPERADO_FOTOS}")
    if cuentas["categorias"] != ESPERADO_CATEGORIAS or cuentas["otras_categorias"]:
        problemas.append(f"categorías {cats}, se esperaban {ESPERADO_CATEGORIAS} (D27, punto 7.5)")
    for k, esp in (("secuencias", ESPERADO_SECUENCIAS), ("secuencias_con_oso", ESPERADO_SECUENCIAS_CON_OSO),
                   ("eventos", ESPERADO_EVENTOS), ("eventos_con_oso", ESPERADO_EVENTOS),
                   ("ubicaciones", ESPERADO_UBICACIONES), ("ubicaciones_con_oso", ESPERADO_UBICACIONES)):
        if cuentas[k] != esp:
            problemas.append(f"{k}: {cuentas[k]}, se esperaban {esp}")
    return fotos, cuentas, problemas, {n: md5(r) for n, r in rutas.items()}


# ---------------------------------------------------------------------------------------------------------------
# 1b. Cada copia contra su original
# ---------------------------------------------------------------------------------------------------------------
def gris_reducido(im):
    """Imagen PIL -> gris a la mitad de su tamaño (promedio por bloques), en int16 para restar sin desbordes."""
    from PIL import Image
    g = im.convert("L")
    return np.asarray(g.resize((g.width // 2, g.height // 2), Image.Resampling.BOX), dtype=np.int16)


def original_como_copia(ruta):
    """El original reducido como lo redujo descargar_wcs.py (copia_revision) antes de dibujar y guardar la copia."""
    from PIL import Image
    with Image.open(ruta) as im:
        im = im.convert("RGB")
    esc = min(1.0, LADO_COPIA / max(im.size))
    if esc < 1:
        im = im.resize((round(im.width * esc), round(im.height * esc)), Image.Resampling.LANCZOS)
    return im


def revisar_copias(fotos, dir_copias, dir_imagenes):
    """Devuelve (tabla por copia, problemas). Primero, que las carpetas tengan exactamente las copias de la revisión;
    después, que cada copia se parezca más a su original que a cualquier otra foto de su misma ubicación."""
    from PIL import Image
    problemas = []
    for cat in ESPERADO_CATEGORIAS:
        carpeta = dir_copias / cat
        if not carpeta.is_dir():
            problemas.append(f"no existe la carpeta {carpeta}")
            continue
        en_disco = {p.name for p in carpeta.iterdir() if p.is_file() and p.suffix.lower() in EXT_IMG}
        esperadas = set(fotos.loc[fotos.categoria == cat, "copia"])
        if en_disco != esperadas:
            problemas.append(f"{carpeta}: {len(esperadas - en_disco)} copias de la revisión no están "
                             f"(p. ej. {sorted(esperadas - en_disco)[:2]}) y {len(en_disco - esperadas)} archivos "
                             f"sobran (p. ej. {sorted(en_disco - esperadas)[:2]})")
    if dir_copias.is_dir():
        sueltas = [p.name for p in dir_copias.iterdir() if p.is_file() and p.suffix.lower() in EXT_IMG]
        otras = [p.name for p in dir_copias.iterdir() if p.is_dir() and p.name not in ESPERADO_CATEGORIAS
                 and any(q.suffix.lower() in EXT_IMG for q in p.iterdir() if q.is_file())]
        if sueltas:
            problemas.append(f"{len(sueltas)} copias sueltas en {dir_copias} (sin clasificar)")
        if otras:
            problemas.append(f"subcarpetas con fotos que no son de la revisión de WCS: {otras}")
    faltan_orig = [f for f in fotos.file_name if not (dir_imagenes / f).is_file()]
    if faltan_orig:
        problemas.append(f"faltan {len(faltan_orig)} fotos originales en {dir_imagenes} (p. ej. {faltan_orig[:2]})")
    if problemas:
        return None, problemas

    filas = []
    t0 = time.time()
    for loc, g in fotos.groupby("location", sort=True):
        nombres = list(g.file_name)
        orig = {}
        for f in nombres:
            red = original_como_copia(dir_imagenes / f)
            orig[f] = (red.size, gris_reducido(red))
        formas = {v[1].shape for v in orig.values()}
        pila = {forma: (np.stack([orig[f][1] for f in nombres if orig[f][1].shape == forma]),
                        [f for f in nombres if orig[f][1].shape == forma]) for forma in formas}
        for r in g.itertuples():
            with Image.open(dir_copias / r.categoria / r.copia) as im:
                copia = im.convert("RGB")
            (W, H), propio = orig[r.file_name]
            banda = copia.height - H
            banda_esperada = round(min(W, H) / 32 * 1.7)       # descargar_wcs.py, copia_revision
            fila = {"file_name": r.file_name, "copia": r.copia, "categoria": r.categoria, "location": loc,
                    "ancho_copia": copia.width, "alto_copia": copia.height, "banda": banda}
            if copia.width != W or banda != banda_esperada:
                fila.update({"d_propia": float("nan"), "d_otra_min": float("nan"), "otra_mas_cercana": "",
                             "razon": float("nan"), "coincide": False,
                             "nota": f"tamaño {copia.width}x{copia.height}; se esperaba {W}x{H + banda_esperada}"})
                filas.append(fila)
                continue
            foto = copia.crop((0, banda, W, banda + H))
            a = np.asarray(foto, dtype=np.int16)
            verde = (a[..., 1] - np.maximum(a[..., 0], a[..., 2])) > 80     # cajas de LILA dibujadas en verde
            mascara = np.asarray(Image.fromarray((verde * 255).astype(np.uint8)).resize(
                (W // 2, H // 2), Image.Resampling.BOX)) > 0
            valido = ~mascara
            gris = gris_reducido(foto)
            stack, orden = pila[propio.shape]
            d = np.abs(stack - gris)[:, valido].mean(axis=1)
            i_prop = orden.index(r.file_name)
            d_prop = float(d[i_prop])
            otros = np.delete(d, i_prop)
            j = int(np.argmin(otros)) if len(otros) else -1
            d_otra = float(otros[j]) if j >= 0 else float("nan")
            nombre_otra = [f for f in orden if f != r.file_name][j] if j >= 0 else ""
            fila.update({"d_propia": d_prop, "d_otra_min": d_otra, "otra_mas_cercana": nombre_otra,
                         "razon": d_otra / d_prop if d_prop > 0 else float("inf"),
                         "coincide": bool(j < 0 or d_prop < d_otra), "nota": ""})
            filas.append(fila)
        decir(f"   ubicación {loc}: {len(g)} copias comparadas con las {len(nombres)} fotos de la ubicación "
              f"({time.time() - t0:.0f} s)")
    tabla = pd.DataFrame(filas)
    malas = tabla[~tabla.coincide]
    for r in malas.head(10).itertuples():
        problemas.append(f"la copia {r.copia} no se parece más a su original {r.file_name} "
                         f"({'' if pd.isna(r.d_propia) else f'{r.d_propia:.2f}'}) que a {r.otra_mas_cercana} "
                         f"({'' if pd.isna(r.d_otra_min) else f'{r.d_otra_min:.2f}'}) {r.nota}".strip())
    if len(malas) > 10:
        problemas.append(f"... y {len(malas) - 10} copias más")
    return tabla, problemas


# ---------------------------------------------------------------------------------------------------------------
# Modelos de Ultralytics
# ---------------------------------------------------------------------------------------------------------------
def ubicar_pesos(args, modelos):
    """{run_id: ruta}. COCO: --coco (yolo26n.pt). Los demás: <modelos>/<RUN_ID>/<RUN_ID>_best.pt o, si no está
    ahí, el único <RUN_ID>_best.pt bajo <modelos>."""
    rutas, faltan = {}, []
    for rid in modelos:
        if rid == COCO:
            r = Path(args.coco)
            (rutas.__setitem__(rid, r) if r.is_file() else faltan.append(f"{rid}: no existe {r}"))
            continue
        r = Path(args.modelos) / rid / f"{rid}_best.pt"
        if r.is_file():
            rutas[rid] = r
            continue
        hallados = sorted(Path(args.modelos).rglob(f"{rid}_best.pt")) if Path(args.modelos).is_dir() else []
        if len(hallados) == 1:
            rutas[rid] = hallados[0]
        else:
            faltan.append(f"{rid}: {'no hay' if not hallados else f'hay {len(hallados)}'} {rid}_best.pt bajo "
                          f"{args.modelos}")
    return rutas, faltan


def cargar_modelo(ruta, rid):
    from ultralytics import YOLO
    modelo = YOLO(str(ruta))
    nombres = modelo.names
    if rid == COCO:
        if nombres.get(COCO_CLASE) != "bear":
            raise SystemExit(f"En {ruta} la clase {COCO_CLASE} es {nombres.get(COCO_CLASE)!r}, no 'bear'.")
        return modelo, [COCO_CLASE], f"{len(nombres)} clases; solo [{COCO_CLASE}] = bear"
    if len(nombres) != 1:
        raise SystemExit(f"{ruta} tiene {len(nombres)} clases; los modelos entrenados tienen una (oso).")
    return modelo, None, f"1 clase: {nombres[0]}"


def predecir(modelo, rutas, clases, device, carpeta_tmp):
    """Como predecir() del cuaderno de evaluación: lista en un .txt (una foto por vez), confianza desde CONF_MIN,
    imgsz 640 y, para el modelo COCO, solo la clase bear. Devuelve {clave normalizada: (conf, xyxyn)}."""
    claves = {normalizar(r): r for r in rutas}
    if len(claves) != len(rutas):
        raise SystemExit("Hay rutas repetidas en la lista de fotos.")
    texto = "\n".join(os.path.abspath(str(r)) for r in rutas) + "\n"     # sin resolve(): no sigue enlaces
    try:
        texto.encode("ascii")
    except UnicodeEncodeError:
        raise SystemExit("Hay rutas con caracteres fuera de ASCII: Ultralytics lee la lista con la codificación del "
                         "sistema. Mover el proyecto a una ruta sin tildes ni eñes.")
    lista = Path(carpeta_tmp) / "lista_fotos.txt"
    lista.write_text(texto)          # la misma codificación con que la lee Ultralytics (Path.read_text sin encoding)
    salida = {}
    for r in modelo.predict(source=str(lista), batch=1, conf=CONF_MIN, imgsz=IMGSZ, device=device, classes=clases,
                            stream=True, verbose=False):
        k = normalizar(r.path)
        if k not in claves:
            raise SystemExit(f"Ultralytics devolvió una foto que no está en la lista: {r.path}")
        if k in salida:
            raise SystemExit(f"Ultralytics devolvió dos veces la foto {r.path}")
        conf = r.boxes.conf.cpu().numpy().astype(np.float32)
        xy = r.boxes.xyxyn.cpu().numpy().astype(np.float32).reshape(-1, 4)
        salida[k] = (conf, xy)
    if len(salida) != len(claves):
        raise SystemExit(f"Ultralytics procesó {len(salida)} fotos de {len(claves)}.")
    return {claves[k]: v for k, v in salida.items()}


def maxconf_exacta(conf):
    """Confianza máxima de una foto con las detecciones >= CONF_MIN, o 0 si no hay (como el cuaderno)."""
    c = conf[conf >= np.float32(CONF_MIN)]
    return float(c.max()) if len(c) else 0.0


def redondear_como_cuaderno(maxconf, float32):
    """Confianza máxima redondeada a 4 decimales como la guarda umbral_imagenes.csv, que es con la que se fijaron y
    se leyeron los umbrales. El cuaderno redondea con pandas sobre los valores tal como los tiene: float32 en los
    modelos de Ultralytics y float64 en las detecciones exportadas de RT-DETRv3; y el CSV guarda el texto más corto
    de ese valor. En un empate (p. ej. 0.36285) los dos caminos pueden dar cifras distintas."""
    s = pd.Series(np.asarray(maxconf, dtype=np.float32 if float32 else np.float64))
    return s.round(4).astype(str).astype(float).to_numpy()


def referencia_val(raiz, archivo_origen, rid, cache):
    """Confianza máxima por foto de validación en la evaluación de origen del umbral de rid."""
    ruta = (Path(raiz) / archivo_origen).parent / "umbral_imagenes.csv"
    if ruta not in cache:
        if not ruta.exists():
            raise SystemExit(f"No existe {ruta}, la referencia del control 7.4. Correr desde la raíz del proyecto.")
        df = pd.read_csv(ruta)
        cache[ruta] = (df[df.conjunto == "val"].copy(), md5(ruta))
    df, suma = cache[ruta]
    col = "maxconf_" + rid
    if col not in df.columns:
        raise SystemExit(f"{ruta} no tiene la columna {col}.")
    return df.set_index("archivo")[col].astype(float), ruta, suma


# ---------------------------------------------------------------------------------------------------------------
# Detecciones de RT-DETRv3 (exportadas en Kaggle)
# ---------------------------------------------------------------------------------------------------------------
def leer_detecciones(ruta, validas):
    """Detecciones exportadas de RT-DETRv3, leídas como las leyó el cuaderno de evaluación (leer_externo)."""
    det = pd.read_csv(ruta)
    faltan = set(COLUMNAS_DET) - set(det.columns)
    if faltan:
        raise SystemExit(f"{ruta}: faltan las columnas {sorted(faltan)}")
    det = det[COLUMNAS_DET].copy()
    det["archivo"] = det["archivo"].astype(str)
    ajenos = set(det.archivo) - set(validas)
    if ajenos:
        raise SystemExit(f"{ruta}: {len(ajenos)} fotos que no son de WCS, p. ej. {sorted(ajenos)[:3]}")
    if not det.conf.between(0, 1).all():
        raise SystemExit(f"{ruta}: confianzas fuera de [0, 1]")
    xy = det[["x1", "y1", "x2", "y2"]].to_numpy(dtype=float)
    if len(det) and (((xy < -1e-6) | (xy > 1 + 1e-6)).any() or (det.x2 < det.x1).any() or (det.y2 < det.y1).any()):
        raise SystemExit(f"{ruta}: cajas con coordenadas imposibles")
    return det


def ruta_rtdetr(dir_rtdetr, rid):
    for nombre in (f"{rid}_detecciones_wcs.csv.gz", f"{rid}_detecciones_wcs.csv"):
        if (Path(dir_rtdetr) / nombre).is_file():
            return Path(dir_rtdetr) / nombre
    return None


def comprobar_rtdetr(args, fotos, md5_esperados):
    """Existencia, md5 y estructura de las detecciones de RT-DETRv3 sobre WCS. Solo cuenta fotos y filas."""
    filas, problemas = [], []
    for rid in EXTERNOS:
        r = ruta_rtdetr(args.rtdetr, rid)
        if r is None:
            problemas.append(f"no existe {Path(args.rtdetr) / (rid + '_detecciones_wcs.csv.gz')}")
            continue
        suma = md5(r)
        det = leer_detecciones(r, set(fotos.file_name))
        bien = suma == md5_esperados[rid]
        decir(f"   {rid}: {r.name}, md5 {suma} -> {'el registrado' if bien else 'DISTINTO del registrado ' + md5_esperados[rid]}; "
              f"{len(det)} filas (en Kaggle: {FILAS_RTDETR_WCS[rid]}) en {det.archivo.nunique()} de {len(fotos)} fotos")
        if not bien:
            problemas.append(f"el md5 de {r.name} no es el registrado el 20 de noviembre")
        filas += [(f"md5_rtdetr:{rid}", suma), (f"filas_rtdetr:{rid}", len(det))]
    return filas, problemas


# ---------------------------------------------------------------------------------------------------------------
# Fase 1: control
# ---------------------------------------------------------------------------------------------------------------
def entorno():
    import PIL
    try:
        import cv2
        v_cv2 = cv2.__version__
    except ImportError:
        v_cv2 = "no instalado"
    return [("python", platform.python_version()), ("pandas", pd.__version__), ("numpy", np.__version__),
            ("Pillow", PIL.__version__), ("opencv", v_cv2), ("torch", version_de("torch")),
            ("ultralytics", version_de("ultralytics"))]


def fase_control(args, salida, reg):
    rutas_out = [salida / NOMBRES[k] for k in ("fotos", "control")]
    if (salida / NOMBRES["detecciones"]).exists():
        raise SystemExit(f"Ya existe {salida / NOMBRES['detecciones']}: la fase de detección ya se hizo. El control "
                         f"no se repite después de pasar los modelos por WCS.")
    existentes = [r for r in rutas_out if r.exists()]
    if existentes and not args.sobrescribir:
        raise SystemExit(f"Ya existe {existentes[0]}. Para repetir el control, añadir --sobrescribir.")
    modelos = args.lista_modelos
    t_inicio = time.time()
    decir("=" * 110)
    decir(f"evaluar_wcs.py versión {VERSION} | fase control | {time.strftime('%Y-%m-%d %H:%M:%S')}")
    ent = entorno()
    decir(" | ".join(f"{k} {v}" for k, v in ent))
    decir("En esta fase ningún modelo pasa por las fotos de WCS.")
    problemas, filas_reg = [], [("version_script", VERSION), ("md5_script", md5(Path(__file__))),
                                ("fecha", time.strftime("%Y-%m-%d %H:%M:%S"))] + ent + [("device", args.device)]

    decir()
    decir("== 1. Lista de fotos de WCS (D27, puntos 2 y 7.5) ==")
    fotos, c, prob, md5_tablas = construir_lista(Path(args.wcs))
    problemas += prob
    filas_reg += [(f"md5:{n}", s) for n, s in md5_tablas.items()]
    decir(f"Unión de revision_manual_wcs.csv con las fotos originales por los campos del nombre de cada copia: "
          f"{c['fotos']} de {ESPERADO_FOTOS}")
    decir(f"   con oso {c['categorias']['oso']}, sin oso {c['categorias']['sin_oso']}, dudosas {c['categorias']['duda']} "
          f"(se esperan 362, 41 y 59){' | otras: ' + str(c['otras_categorias']) if c['otras_categorias'] else ''}")
    decir(f"   secuencias {c['secuencias']}, {c['secuencias_con_oso']} con alguna foto con oso (se esperan 40 y 35); "
          f"eventos {c['eventos']} (todos con oso: {c['eventos_con_oso']}); ubicaciones {c['ubicaciones']} "
          f"(con oso: {c['ubicaciones_con_oso']})")
    decir(f"   de las 403 que se evalúan: de noche por la hora {c['noche_evaluadas']['oso']} con oso y "
          f"{c['noche_evaluadas']['sin_oso']} sin oso; en escala de grises {c['gris_evaluadas']['oso']} con oso y "
          f"{c['gris_evaluadas']['sin_oso']} sin oso (informativo)")
    decir(f"   (informativo) la columna copia_revision habría dado otra foto en {c['corridas']} filas, de las "
          f"secuencias {', '.join(c['secuencias_corridas']) or 'ninguna'}")
    for p in prob:
        decir(f"   PROBLEMA: {p}")

    decir()
    decir("== 2. Cada copia contra su original ==")
    tabla_copias, prob = revisar_copias(fotos, Path(args.copias), Path(args.imagenes))
    problemas += prob
    if tabla_copias is not None:
        n_ok = int(tabla_copias.coincide.sum())
        dp, raz = tabla_copias.d_propia, tabla_copias.razon
        decir(f"Copias que se parecen más a su original que a cualquier otra foto de su ubicación: {n_ok} de "
              f"{len(tabla_copias)}")
        decir(f"   diferencia media de gris con su original (0 a 255, a 800 x 600): mediana {dp.median():.2f}, "
              f"máxima {dp.max():.2f}; razón con la siguiente más parecida: mínima {raz.min():.2f}, mediana "
              f"{raz.median():.2f}")
        cerca = tabla_copias.sort_values("razon").head(3)
        decir("   las tres copias con menos margen: " + "; ".join(
            f"{r.copia} ({r.d_propia:.2f} frente a {r.d_otra_min:.2f} de {Path(r.otra_mas_cercana).name})"
            for r in cerca.itertuples()))
        fotos = fotos.merge(tabla_copias[["file_name", "d_propia", "d_otra_min", "otra_mas_cercana", "razon",
                                          "coincide"]].rename(columns={"coincide": "copia_coincide"}),
                            on="file_name", how="left")
    for p in prob:
        decir(f"   PROBLEMA: {p}")

    decir()
    decir("== 3. Umbrales congelados y detecciones de RT-DETRv3 sobre WCS ==")
    cong, suma, bien = leer_congelados(Path(args.umbrales), args.md5_umbrales)
    decir(f"{args.umbrales}: md5 {suma} -> {'el registrado' if bien else 'DISTINTO del registrado ' + args.md5_umbrales}; "
          f"13 modelos")
    if not bien:
        problemas.append("el md5 de umbrales_congelados.csv no es el registrado")
    filas_reg.append(("md5:umbrales_congelados.csv", suma))
    f_rt, prob = comprobar_rtdetr(args, fotos, args.md5_rtdetr_dict)
    filas_reg += f_rt
    problemas += prob

    decir()
    decir(f"== 4. Control 7.4: los modelos de Ultralytics en {args.device} con las 598 fotos de validación ==")
    rutas_pesos, faltan = ubicar_pesos(args, modelos)
    for f in faltan:
        decir(f"   FALTA: {f}")
    if faltan and not args.permitir_ausentes:
        problemas.append(f"faltan los pesos de {len(faltan)} modelos (D27, punto 8: quedan fuera y se declara; "
                         f"para seguir sin ellos, --permitir-ausentes)")
    dir_val = Path(args.val)
    rutas_val = sorted(dir_val.glob("*.jpg")) if dir_val.is_dir() else []
    decir(f"Fotos de validación en {dir_val}: {len(rutas_val)} (se esperan {ESPERADO_VAL})")
    if len(rutas_val) != ESPERADO_VAL:
        problemas.append(f"hay {len(rutas_val)} fotos de validación, se esperaban {ESPERADO_VAL}")

    if problemas:
        decir()
        decir("NO PASAN LAS COMPROBACIONES PREVIAS. No se carga ningún modelo:")
        for p in problemas:
            decir(f"   - {p}")
        guardar_informe(salida / NOMBRES["salida_control"])
        return 1

    nombres_val = [p.name for p in rutas_val]
    filas_ctrl, resumen, cache = [], [], {}
    modelos_con_pesos = [m for m in modelos if m in rutas_pesos]
    if not modelos_con_pesos:
        decir("No queda ningún modelo con pesos: no hay nada que controlar.")
        guardar_informe(salida / NOMBRES["salida_control"])
        return 1
    decir(f"{'modelo':<20} {'referencia':<36} {'dif. mediana':>12} {'p99':>9} {'máxima':>9} {'>0.0001':>8} "
          f"{'>0.001':>7} {'cambian':>8}  resultado")
    with tempfile.TemporaryDirectory() as tmp:
        for rid in modelos_con_pesos:
            t0 = time.time()
            suma_pt = md5(rutas_pesos[rid])
            ref, ruta_ref, md5_ref = referencia_val(args.raiz, cong.loc[rid, "archivo_origen"], rid, cache)
            if sorted(ref.index) != sorted(nombres_val):
                raise SystemExit(f"Las fotos de {ruta_ref} no son las {ESPERADO_VAL} de {dir_val}.")
            modelo, clases, desc = cargar_modelo(rutas_pesos[rid], rid)
            pred = predecir(modelo, rutas_val, clases, args.device, tmp)
            del modelo
            t = float(cong.loc[rid, "umbral_B"])
            mx = np.array([maxconf_exacta(pred[p][0]) for p in rutas_val])
            mx_r = redondear_como_cuaderno(mx, float32=True)
            rf = ref.loc[nombres_val].to_numpy()
            dif = np.abs(mx - rf)
            cambian = int(((mx_r >= t) != (rf >= t)).sum())
            fuera = int((dif > TOL_CONF).sum())
            pasa = fuera == 0
            resumen.append((rid, pasa))
            ref_txt = str(ruta_ref.parent.name if ruta_ref.parent.name != "modelado" else "septiembre")
            decir(f"{rid:<20} {ref_txt + ' (' + md5_ref[:8] + ')':<36} {np.median(dif):>12.6f} "
                  f"{np.quantile(dif, 0.99):>9.6f} {dif.max():>9.6f} {int((dif > 0.0001).sum()):>8} {fuera:>7} "
                  f"{cambian:>8}  {'repite' if pasa else 'NO REPITE'}   ({desc}; {time.time() - t0:.0f} s)")
            for i in np.argsort(-dif)[:5] if not pasa else []:
                decir(f"      {nombres_val[i]}: referencia {rf[i]:.4f}, CPU {mx[i]:.6f}")
            filas_ctrl += [{"run_id": rid, "archivo": n, "maxconf_ref": rf[i], "maxconf_cpu": mx[i],
                            "dif": dif[i], "n_det_cpu": int((pred[p][0] >= np.float32(CONF_MIN)).sum())}
                           for i, (n, p) in enumerate(zip(nombres_val, rutas_val))]
            filas_reg += [(f"md5_pesos:{rid}", suma_pt), (f"ruta_pesos:{rid}", str(rutas_pesos[rid])),
                          (f"referencia:{rid}", f"{ruta_ref} ({md5_ref})"), (f"dif_max:{rid}", f"{dif.max():.6f}"),
                          (f"control:{rid}", "pasa" if pasa else "no pasa")]
    todos = all(p for _, p in resumen)
    escribir_csv(fotos, salida / NOMBRES["fotos"])
    escribir_csv(pd.DataFrame(filas_ctrl), salida / NOMBRES["control"], float_format="%.10g")
    filas_reg += [(f"md5:{NOMBRES['fotos']}", md5(salida / NOMBRES["fotos"])),
                  (f"md5:{NOMBRES['control']}", md5(salida / NOMBRES["control"])),
                  ("modelos_controlados", ",".join(r for r, _ in resumen)),
                  ("modelos_ausentes", ",".join(m for m in modelos if m not in rutas_pesos)),
                  ("control_pasa", "sí" if todos else "no")]
    guardar_registro(salida / NOMBRES["registro"], reg, "control", filas_reg)
    decir()
    if todos:
        decir(f"EL CONTROL PASA: los {len(resumen)} modelos repiten su validación con {TOL_CONF} o menos. "
              f"Siguiente fase: detectar.")
    else:
        malos = [r for r, p in resumen if not p]
        decir(f"NO PASA EL CONTROL en {malos}. No se pasa ningún modelo por WCS. D27, punto 8: la evaluación en WCS "
              f"de esos modelos se hace en Kaggle, con GPU y el mismo control.")
    decir(f"Salidas: {NOMBRES['fotos']}, {NOMBRES['control']}, {NOMBRES['registro']} y {NOMBRES['salida_control']} "
          f"en {salida}. Tiempo: {(time.time() - t_inicio) / 60:.1f} min")
    guardar_informe(salida / NOMBRES["salida_control"])
    return 0 if todos else 1


# ---------------------------------------------------------------------------------------------------------------
# Fase 2: detectar
# ---------------------------------------------------------------------------------------------------------------
def fase_detectar(args, salida, reg):
    destino = salida / NOMBRES["detecciones"]
    if destino.exists() and not args.sobrescribir:
        raise SystemExit(f"Ya existe {destino}. La detección ya se hizo.")
    if valor_registro(reg, "lectura", "fecha"):
        raise SystemExit("La lectura ya se hizo: no se vuelven a pasar los modelos por WCS.")
    if valor_registro(reg, "control", "control_pasa") != "sí":
        raise SystemExit(f"El control no pasó o no se hizo (ver {salida / NOMBRES['registro']}). Primero "
                         f"--fase control.")
    controlados = valor_registro(reg, "control", "modelos_controlados").split(",")
    modelos = [m for m in args.lista_modelos if m in controlados]
    no_controlados = [m for m in args.lista_modelos if m not in controlados]
    if no_controlados:
        raise SystemExit(f"Estos modelos no pasaron el control: {no_controlados}.")
    ruta_fotos = salida / NOMBRES["fotos"]
    if not ruta_fotos.exists() or md5(ruta_fotos) != valor_registro(reg, "control", f"md5:{NOMBRES['fotos']}"):
        raise SystemExit(f"{ruta_fotos} no es el que escribió el control (md5 distinto o no existe).")
    fotos = pd.read_csv(ruta_fotos, dtype={"location": str})
    t_inicio = time.time()
    decir("=" * 110)
    decir(f"evaluar_wcs.py versión {VERSION} | fase detectar | {time.strftime('%Y-%m-%d %H:%M:%S')}")
    ent = entorno()
    decir(" | ".join(f"{k} {v}" for k, v in ent))
    decir("En esta fase no se calcula ninguna métrica: solo se cuentan fotos y filas.")
    filas_reg = [("version_script", VERSION), ("md5_script", md5(Path(__file__))),
                 ("fecha", time.strftime("%Y-%m-%d %H:%M:%S"))] + ent + [("device", args.device)]

    decir()
    decir("== 1. Comprobaciones ==")
    rutas_pesos, faltan = ubicar_pesos(args, modelos)
    if faltan:
        raise SystemExit(f"Faltan pesos que el control sí usó: {faltan}")
    for rid in modelos:
        suma = md5(rutas_pesos[rid])
        if suma != valor_registro(reg, "control", f"md5_pesos:{rid}"):
            raise SystemExit(f"Los pesos de {rid} ({rutas_pesos[rid]}) no son los del control (md5 distinto).")
        filas_reg.append((f"md5_pesos:{rid}", suma))
    decir(f"Pesos: los {len(modelos)} modelos tienen el mismo md5 que en el control.")
    dir_img = Path(args.imagenes)
    rutas_wcs = [dir_img / f for f in fotos.file_name]
    faltan_f = [str(r) for r in rutas_wcs if not r.is_file()]
    if faltan_f:
        raise SystemExit(f"Faltan {len(faltan_f)} fotos originales de WCS, p. ej. {faltan_f[:2]}")
    decir(f"Fotos de WCS: las {len(rutas_wcs)} originales de {dir_img}, por su ruta de LILA")
    f_rt, prob = comprobar_rtdetr(args, fotos, args.md5_rtdetr_dict)
    if prob:
        raise SystemExit("; ".join(prob))
    filas_reg += f_rt

    decir()
    decir(f"== 2. Los modelos de Ultralytics por las fotos de WCS ({args.device}) ==")
    partes = []
    with tempfile.TemporaryDirectory() as tmp:
        for rid in modelos:
            t0 = time.time()
            modelo, clases, desc = cargar_modelo(rutas_pesos[rid], rid)
            pred = predecir(modelo, rutas_wcs, clases, args.device, tmp)
            del modelo
            n_filas, n_fotos = 0, 0
            for f, r in zip(fotos.file_name, rutas_wcs):
                conf, xy = pred[r]
                sel = conf >= np.float32(CONF_MIN)
                if not sel.any():
                    continue
                n_fotos += 1
                n_filas += int(sel.sum())
                partes.append(pd.DataFrame({"run_id": rid, "archivo": f, "conf": conf[sel].astype(np.float64),
                                            "x1": xy[sel, 0].astype(np.float64), "y1": xy[sel, 1].astype(np.float64),
                                            "x2": xy[sel, 2].astype(np.float64), "y2": xy[sel, 3].astype(np.float64)}))
            decir(f"   {rid:<20} {len(rutas_wcs)} fotos, {n_filas} filas con confianza >= {CONF_MIN} en {n_fotos} "
                  f"fotos ({desc}; {time.time() - t0:.0f} s)")
            filas_reg += [(f"filas:{rid}", n_filas), (f"fotos_con_deteccion:{rid}", n_fotos)]
    det = (pd.concat(partes, ignore_index=True) if partes
           else pd.DataFrame(columns=["run_id", "archivo", "conf", "x1", "y1", "x2", "y2"]))
    escribir_csv(det, destino, float_format="%.17g")
    vuelta = pd.read_csv(destino, float_precision="round_trip")
    identico = len(vuelta) == len(det) and all(np.array_equal(vuelta[c].to_numpy(), det[c].to_numpy())
                                               for c in ("conf", "x1", "y1", "x2", "y2"))
    if not identico:
        raise SystemExit(f"{destino} no se lee de vuelta idéntico. No se sigue.")
    suma = md5(destino)
    filas_reg += [("modelos_detectados", ",".join(modelos)), (f"md5:{NOMBRES['detecciones']}", suma),
                  ("detectar_completo", "sí")]
    guardar_registro(salida / NOMBRES["registro"], reg, "detectar", filas_reg)
    decir()
    decir(f"{destino.name}: {len(det)} filas, {destino.stat().st_size / 1e6:.2f} MB, md5 {suma}; leído de vuelta: idéntico")
    decir(f"Terminado en {(time.time() - t_inicio) / 60:.1f} min. Siguiente: commit de la carpeta {salida} (las "
          f"detecciones con fecha anterior a la lectura) y después --fase lectura.")
    guardar_informe(salida / NOMBRES["salida_detectar"])
    return 0


# ---------------------------------------------------------------------------------------------------------------
# Fase 3: lectura
# ---------------------------------------------------------------------------------------------------------------
def tasas(alerta, mascara_pos, mascara_neg):
    k_p, n_p = int((alerta & mascara_pos).sum()), int(mascara_pos.sum())
    k_n, n_n = int((alerta & mascara_neg).sum()), int(mascara_neg.sum())
    return k_p, n_p, k_n, n_n


def por_grupo(ev, alerta, columna):
    """De los grupos (secuencias, eventos) con alguna foto con oso: en cuántos avisa en al menos una de esas fotos."""
    con_oso = ev.categoria.to_numpy() == "oso"
    g = pd.DataFrame({"grupo": ev[columna].to_numpy()[con_oso], "aviso": alerta[con_oso]})
    avisos = g.groupby("grupo").aviso.any()
    return int(avisos.sum()), len(avisos), avisos


def fase_lectura(args, salida, reg):
    destinos = [salida / NOMBRES[k] for k in ("por_foto", "metricas", "salida_lectura")]
    repetida = any(r.exists() for r in destinos) or valor_registro(reg, "lectura", "fecha") is not None
    if repetida and not args.sobrescribir:
        raise SystemExit("La lectura de WCS ya se hizo (D27: una sola vez). Si se cortó a medias, repetirla con "
                         "--sobrescribir: queda escrito que es una repetición (D27, punto 8).")
    if valor_registro(reg, "detectar", "detectar_completo") != "sí":
        raise SystemExit("La fase de detección no se completó (ver wcs_registro.csv). Primero --fase detectar.")
    decir("=" * 110)
    decir(f"evaluar_wcs.py versión {VERSION} | fase lectura | {time.strftime('%Y-%m-%d %H:%M:%S')}")
    ent = entorno()
    decir(" | ".join(f"{k} {v}" for k, v in ent))
    if repetida:
        decir("ATENCIÓN: REPETICIÓN DE LA LECTURA (--sobrescribir). Se declara (D27, punto 8).")
    filas_reg = [("version_script", VERSION), ("md5_script", md5(Path(__file__))),
                 ("fecha", time.strftime("%Y-%m-%d %H:%M:%S")), ("repeticion", "sí" if repetida else "no")] + ent

    decir()
    decir("== 1. Entradas (se comprueba el md5 de cada una) ==")
    ruta_fotos = salida / NOMBRES["fotos"]
    if not ruta_fotos.exists() or md5(ruta_fotos) != valor_registro(reg, "control", f"md5:{NOMBRES['fotos']}"):
        raise SystemExit(f"{ruta_fotos} no es el que escribió el control.")
    fotos = pd.read_csv(ruta_fotos, dtype={"location": str, "fecha": str})
    for c in ("noche", "escala_grises", "evaluada"):
        fotos[c] = a_booleano(fotos[c])
    ruta_det = salida / NOMBRES["detecciones"]
    if not ruta_det.exists() or md5(ruta_det) != valor_registro(reg, "detectar", f"md5:{NOMBRES['detecciones']}"):
        raise SystemExit(f"{ruta_det} no es el que escribió la fase de detección (md5 distinto o no existe).")
    det_u = pd.read_csv(ruta_det, float_precision="round_trip")
    decir(f"{ruta_fotos.name} y {ruta_det.name}: los de las fases anteriores (md5 del registro)")
    cong, suma, bien = leer_congelados(Path(args.umbrales), args.md5_umbrales)
    if not bien:
        raise SystemExit("El md5 de umbrales_congelados.csv no es el registrado.")
    decir(f"{args.umbrales}: md5 {suma}, el registrado")
    detectados = valor_registro(reg, "detectar", "modelos_detectados").split(",")
    f_rt, prob = comprobar_rtdetr(args, fotos, args.md5_rtdetr_dict)
    if prob:
        raise SystemExit("; ".join(prob))
    for clave, v in f_rt:
        if clave.startswith("md5_rtdetr:") and v != valor_registro(reg, "detectar", clave):
            raise SystemExit(f"{clave} no coincide con el de la fase de detección.")
    filas_reg += [(f"md5:{NOMBRES['fotos']}", md5(ruta_fotos)), (f"md5:{NOMBRES['detecciones']}", md5(ruta_det))] + f_rt
    disponibles = [m for m in MODELOS_D27 if m in detectados or m in EXTERNOS]
    ausentes = [m for m in MODELOS_D27 if m not in disponibles]
    if ausentes and not args.permitir_ausentes:
        raise SystemExit(f"Faltan las detecciones de {ausentes}. Si quedan fuera (D27, punto 8), --permitir-ausentes.")
    for m in ausentes:
        decir(f"   AUSENTE (D27, punto 8): {m}")

    ev_mask = fotos.evaluada.to_numpy()
    ev = fotos[ev_mask].reset_index(drop=True)
    pos = (ev.categoria == "oso").to_numpy()
    neg = (ev.categoria == "sin_oso").to_numpy()
    if (int(pos.sum()), int(neg.sum()), int((~ev_mask).sum())) != (362, 41, 59):
        raise SystemExit("La lista de fotos no tiene 362 con oso, 41 sin oso y 59 dudosas.")
    gris, noche = ev.escala_grises.to_numpy(), ev.noche.to_numpy()

    por_foto = fotos[["file_name", "copia", "categoria", "location", "seq_id", "evento", "fecha", "hora", "noche",
                      "escala_grises"]].copy()
    filas_m, resumen, alerta_de = [], {}, {}
    for rid in disponibles:
        if rid in EXTERNOS:
            det = leer_detecciones(ruta_rtdetr(args.rtdetr, rid), set(fotos.file_name))
            float32 = False                      # el cuaderno las leyó del CSV, en float64
        else:
            det = det_u[det_u.run_id == rid][COLUMNAS_DET]
            float32 = True                       # en el cuaderno, conf es float32 (torch)
        conf = det.conf.to_numpy(dtype=np.float32 if float32 else np.float64)
        d = pd.DataFrame({"archivo": det.archivo.to_numpy(), "conf": conf})
        d = d[d.conf >= (np.float32(CONF_MIN) if float32 else CONF_MIN)]
        m = fotos.file_name.map(d.groupby("archivo").conf.max())
        mx = m.fillna(0.0).to_numpy(dtype=np.float32 if float32 else np.float64)
        mx_r = redondear_como_cuaderno(mx, float32)
        t = float(cong.loc[rid, "umbral_B"])
        alerta_todas = mx_r >= t
        por_foto["maxconf_" + rid] = mx_r
        por_foto["aviso_" + rid] = np.where(fotos.evaluada.to_numpy(), alerta_todas, None)
        a = alerta_todas[ev_mask]
        alerta_de[rid] = a
        k_p, n_p, k_n, n_n = tasas(a, pos, neg)
        k_s, n_s, av_s = por_grupo(ev, a, "seq_id")
        k_e, n_e, av_e = por_grupo(ev, a, "evento")
        if n_s != ESPERADO_SECUENCIAS_CON_OSO or n_e != ESPERADO_EVENTOS:
            raise SystemExit(f"Secuencias o eventos con oso: {n_s} y {n_e}; se esperaban 35 y 13.")
        resumen[rid] = (t, k_p, n_p, k_n, n_n, k_s, n_s, k_e, n_e)

        def fila(nivel, particion, k_p, n_p, k_n=None, n_n=None):
            lo_p, hi_p = wilson(k_p, n_p)
            f = {"run_id": rid, "umbral": t, "nivel": nivel, "particion": particion, "con_oso_detectadas": k_p,
                 "n_con_oso": n_p, "recall": k_p / n_p if n_p else float("nan"), "recall_ic_inf": lo_p,
                 "recall_ic_sup": hi_p}
            if k_n is not None:
                lo_n, hi_n = wilson(k_n, n_n)
                f.update({"sin_oso_con_aviso": k_n, "n_sin_oso": n_n,
                          "falsas_alarmas": k_n / n_n if n_n else float("nan"), "fa_ic_inf": lo_n, "fa_ic_sup": hi_n})
            return f

        filas_m.append(fila("imagen", "todas", k_p, n_p, k_n, n_n))
        filas_m.append(fila("secuencia", "todas", k_s, n_s))
        filas_m.append(fila("evento", "todas", k_e, n_e))
        for nombre, msk in (("color", ~gris), ("escala_grises", gris), ("dia", ~noche), ("noche", noche)):
            filas_m.append(fila("imagen", nombre, *tasas(a, pos & msk, neg & msk)))
        for loc in sorted(ev.location.unique()):
            msk = (ev.location == loc).to_numpy()
            filas_m.append(fila("imagen", f"ubicacion_{loc}", *tasas(a, pos & msk, neg & msk)))
            seqs = av_s[av_s.index.isin(ev.seq_id[msk & pos])]
            filas_m.append(fila("secuencia", f"ubicacion_{loc}", int(seqs.sum()), len(seqs)))
        for e_id, v in av_e.items():
            msk = (ev.evento == e_id).to_numpy()
            k1, n1, k2, n2 = tasas(a, pos & msk, neg & msk)
            filas_m.append(fila("evento_detalle", e_id, k1, n1, k2, n2))
        for s_id, v in av_s.items():
            msk = (ev.seq_id == s_id).to_numpy()
            k1, n1, k2, n2 = tasas(a, pos & msk, neg & msk)
            filas_m.append(fila("secuencia_detalle", s_id, k1, n1, k2, n2))
    met = pd.DataFrame(filas_m)
    for c in ("con_oso_detectadas", "n_con_oso", "sin_oso_con_aviso", "n_sin_oso"):
        met[c] = met[c].astype("Int64")          # enteros, aunque las filas de secuencia y evento no tengan sin oso

    decir()
    decir("== 2. Lectura de WCS (D27, punto 9.6), con el umbral B congelado de cada modelo ==")
    decir(f"Fotos: {int(pos.sum())} con oso y {int(neg.sum())} sin oso de {ev.location.nunique()} ubicaciones; "
          f"{ESPERADO_SECUENCIAS_CON_OSO} secuencias y {ESPERADO_EVENTOS} eventos (ubicación y día) con oso. "
          f"Las {int((~ev_mask).sum())} dudosas quedan fuera.")
    decir("Aviso: la confianza máxima de la foto, redondeada a 4 decimales como en umbral_imagenes.csv, mayor o igual "
          "que el umbral.")
    decir("Cómo se lee (D27, puntos 3 y 5): WCS no es criterio de éxito y se presenta aparte del proxy. Las "
          "diferencias entre modelos solo se describen. El intervalo por imagen es optimista: trata como "
          f"independientes fotos de una misma secuencia. La noche ({int(noche.sum())} fotos con oso) se reporta sin "
          "interpretar. No hay métricas de cajas.")

    decir()
    decir("=== Por imagen, secuencia y evento ===")
    filas = []
    for rid in disponibles:
        t, k_p, n_p, k_n, n_n, k_s, n_s, k_e, n_e = resumen[rid]
        filas.append({"modelo": corto(rid), "umbral": f"{t:.4f}", "fotos con oso [IC 95 %]": frac(k_p, n_p),
                      "falsas alarmas [IC 95 %]": frac(k_n, n_n), "secuencias con oso": frac(k_s, n_s),
                      "eventos con oso": frac(k_e, n_e)})
    decir(pd.DataFrame(filas).to_string(index=False))

    def tabla_particiones(titulo, pares):
        decir()
        decir(titulo)
        filas = []
        for rid in disponibles:
            f = {"modelo": corto(rid)}
            for nombre, part in pares:
                r = met[(met.run_id == rid) & (met.nivel == "imagen") & (met.particion == part)].iloc[0]
                f[f"{nombre}: con oso"] = frac(int(r.con_oso_detectadas), int(r.n_con_oso))
                f[f"{nombre}: sin oso"] = frac(int(r.sin_oso_con_aviso), int(r.n_sin_oso))
            filas.append(f)
        decir(pd.DataFrame(filas).to_string(index=False))

    tabla_particiones("=== Color y escala de grises, por imagen (en WCS, escala de grises no es noche) ===",
                      [("color", "color"), ("gris", "escala_grises")])
    tabla_particiones("=== Día y noche por la hora del reloj de la cámara, por imagen (la noche no se interpreta) ===",
                      [("día", "dia"), ("noche", "noche")])

    locs = sorted(ev.location.unique())
    for titulo, columna_k, columna_n, nivel in (
            ("=== Por ubicación: fotos con oso con aviso ===", "con_oso_detectadas", "n_con_oso", "imagen"),
            ("=== Por ubicación: secuencias con oso en las que avisa ===", "con_oso_detectadas", "n_con_oso", "secuencia"),
            ("=== Por ubicación: falsas alarmas (ubicaciones con fotos sin oso) ===", "sin_oso_con_aviso", "n_sin_oso", "imagen")):
        decir()
        decir(titulo)
        filas = []
        for rid in disponibles:
            f = {"modelo": corto(rid)}
            for loc in locs:
                r = met[(met.run_id == rid) & (met.nivel == nivel) & (met.particion == f"ubicacion_{loc}")].iloc[0]
                n = r[columna_n]
                if pd.isna(n) or int(n) == 0:
                    continue
                f[loc] = f"{int(r[columna_k])}/{int(n)}"
            filas.append(f)
        decir(pd.DataFrame(filas).to_string(index=False))

    decir()
    decir("El detalle por evento y por secuencia está en wcs_metricas.csv (niveles evento_detalle y "
          "secuencia_detalle), y el de cada foto, en wcs_por_foto.csv.")
    escribir_csv(por_foto, salida / NOMBRES["por_foto"], float_format="%.4f")
    escribir_csv(met, salida / NOMBRES["metricas"], float_format="%.6f")
    filas_reg += [(f"md5:{NOMBRES['por_foto']}", md5(salida / NOMBRES["por_foto"])),
                  (f"md5:{NOMBRES['metricas']}", md5(salida / NOMBRES["metricas"])),
                  ("modelos_leidos", ",".join(disponibles)), ("modelos_ausentes", ",".join(ausentes))]
    guardar_registro(salida / NOMBRES["registro"], reg, "lectura", filas_reg)
    decir(f"Salidas: {NOMBRES['por_foto']}, {NOMBRES['metricas']} y {NOMBRES['salida_lectura']} en {salida}")
    guardar_informe(salida / NOMBRES["salida_lectura"])
    return 0


# ---------------------------------------------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(description="Evaluación externa con WCS (D27): control, detección y lectura.")
    ap.add_argument("--fase", required=True, choices=["control", "detectar", "lectura"])
    ap.add_argument("--wcs", default="docs/wcs", help="carpeta de wcs_oso_andino.csv, wcs_descarga.csv y "
                                                       "revision_manual_wcs.csv")
    ap.add_argument("--imagenes", default="data/raw/wcs/imagenes", help="fotos originales, con la ruta de LILA")
    ap.add_argument("--copias", default="data/revisar/wcs", help="copias de revisión en oso/, sin_oso/ y duda/")
    ap.add_argument("--val", default="data/processed/images/val", help="las 598 fotos de validación (control 7.4)")
    ap.add_argument("--modelos", default="modelos", help="pesos <RUN_ID>/<RUN_ID>_best.pt")
    ap.add_argument("--coco", default="yolo26n.pt", help="pesos COCO del modelo sin entrenar")
    ap.add_argument("--umbrales", default="docs/modelado/eval_final/umbrales_congelados.csv")
    ap.add_argument("--rtdetr", default="docs/modelado/eval_final/rtdetrv3",
                    help="carpeta de <RUN_ID>_detecciones_wcs.csv.gz de RT-DETRv3")
    ap.add_argument("--raiz", default=".", help="raíz del proyecto, para los archivo_origen de umbrales_congelados.csv")
    ap.add_argument("--salida", default="docs/modelado/eval_final/wcs")
    ap.add_argument("--device", default="cpu", help="cpu en el equipo local; 0 en Kaggle (plan B de D27, punto 8)")
    ap.add_argument("--solo-modelos", default=None,
                    help="lista separada por comas de modelos de Ultralytics (por defecto, los 11 de D27)")
    ap.add_argument("--permitir-ausentes", action="store_true",
                    help="seguir sin los modelos cuyos pesos o detecciones faltan (D27, punto 8); queda escrito")
    ap.add_argument("--sobrescribir", action="store_true",
                    help="repetir una fase cuyas salidas ya existen (en la lectura, queda escrito que es una repetición)")
    ap.add_argument("--md5-umbrales", default=MD5_UMBRALES, help=argparse.SUPPRESS)        # solo para las pruebas
    ap.add_argument("--md5-rtdetr", action="append", default=[], help=argparse.SUPPRESS)   # idem: RUN_ID=md5
    args = ap.parse_args()
    with contextlib.suppress(Exception):           # que una consola rara no tumbe el script por un carácter
        sys.stdout.reconfigure(errors="replace")
    args.md5_rtdetr_dict = dict(MD5_RTDETR_WCS)
    for par in args.md5_rtdetr:
        rid, _, valor = par.partition("=")
        args.md5_rtdetr_dict[rid] = valor
    ultra = [m for m in MODELOS_D27 if m not in EXTERNOS]
    if args.solo_modelos:
        pedidos = [m.strip() for m in args.solo_modelos.split(",") if m.strip()]
        raros = [m for m in pedidos if m not in ultra]
        if raros:
            raise SystemExit(f"--solo-modelos: {raros} no son modelos de Ultralytics de D27.")
        args.lista_modelos = [m for m in ultra if m in pedidos]
    else:
        args.lista_modelos = ultra
    salida = Path(args.salida)
    salida.mkdir(parents=True, exist_ok=True)
    reg = leer_registro(salida / NOMBRES["registro"])
    fase = {"control": fase_control, "detectar": fase_detectar, "lectura": fase_lectura}[args.fase]
    sys.exit(fase(args, salida, reg))


if __name__ == "__main__":
    main()
