"""
listar_errores.py

Análisis de errores con el umbral B congelado de cada modelo, sobre validación o sobre prueba (ficha D27,
punto 9.7; actividad 3.11 de la matriz). Para cada modelo busca:
  - fotos con oso que quedan sin aviso (confianza máxima por debajo del umbral), y
  - fotos sin oso con aviso (falsas alarmas).
Usa la misma comparación que calcular_umbral.py: hay aviso si la confianza máxima de la foto (columna
maxconf_<RUN_ID> de umbral_imagenes.csv) es mayor o igual que el umbral.
No calcula ni cambia ningún umbral: los lee de umbrales_congelados.csv (D27, puntos 1 y 6).

Uso, desde la raíz del proyecto:
  Validación con los archivos de septiembre (lo que hacía la versión 1):
      python scripts\\listar_errores.py
  Prueba, con las salidas de la evaluación final (los nueve modelos principales):
      python scripts\\listar_errores.py --conjunto test --dir docs\\modelado\\eval_final --modelos E1 E1b E3 E3b E4 E4b E7 E6 E6b

Entradas:
  En --dir: umbral_imagenes.csv y umbral_detecciones.csv.gz (salidas del cuaderno de evaluación) y el
    archivo de referencia del control (--referencia). Por defecto, en prueba, umbral_opcion_b_test.csv; en
    validación, umbral_opcion_b.csv o, si no existe, umbral_opcion_b_val.csv (los escribe calcular_umbral.py).
  --umbrales: docs/modelado/eval_final/umbrales_congelados.csv.
  --modelos: los que entran, por run_id o por nombre corto (E1 E1b ...). Por defecto, todos los de
    umbral_imagenes.csv. El número de modelos que fallan en cada foto se cuenta entre estos.
  --datos: data/processed/images/<conjunto> y labels/<conjunto>.
  --ena24-json: data/raw/ena24/ena24.json (opcional: especie de los negativos de ENA24).
  --inat-negativos: data/raw/inaturalist_negativos/registro_licencias.csv (opcional: especie de los
    negativos de iNaturalist, por el número de observación del nombre).

Control, antes de escribir nada. Si no pasa, se detiene:
  - cada modelo tiene umbral congelado, y es el mismo umbral B del archivo de referencia;
  - con ese umbral, en ENA24 y en iNaturalist, las fotos con oso, las fotos sin oso, las fotos con oso sin
    aviso y las falsas alarmas de cada modelo son las del archivo de referencia.

Salidas. No sobrescribe nada salvo con --sobrescribir:
  --tabla: <dir>/errores_<conjunto>.csv, una fila por foto con error en al menos un modelo. Mismas columnas
    que la versión 1.
  salida_<tabla>.txt, junto a la tabla (por defecto salida_errores_<conjunto>.txt): todo lo que se imprime.
  --salida: data/errores_<conjunto>/, con osos_perdidos/ y falsas_alarmas/ (copias con cajas dibujadas:
    verde, caja real; naranja, detecciones del modelo que falla con mayor confianza en esa foto) y los
    mosaicos (hojas de 12 miniaturas). El número delante de cada copia es el orden de la tabla. Son .jpg y git
    no los guarda (regla *.jpg de .gitignore); data/ en sí no está en .gitignore.

Versión 2 (21 de noviembre de 2026):
  - Opciones nuevas: --conjunto (val o test), --umbrales, --referencia, --modelos, --tabla e --inat-negativos.
    Antes todo estaba fijo en validación.
  - Los umbrales salen de umbrales_congelados.csv, no de umbral_opcion_b.csv.
  - El control se detiene si algo no coincide (la versión 1 solo lo avisaba) y compara además el umbral y el
    número de fotos con oso y sin oso.
  - El resumen se guarda en un .txt, con las versiones y el md5 de cada entrada.
  - El resumen añade lo que en validación se hizo a mano: la especie de los negativos de iNaturalist, la
    tabla de falsas alarmas por tipo de negativo, las listas de fotos que pierde E1 y de sus falsas alarmas,
    las fotos en que fallan todos los modelos y la sensibilidad de E1 al umbral (informativa: el umbral no
    cambia, D27 punto 6).
  - La tabla, las copias y los mosaicos se hacen con el mismo código que la versión 1.
  - Los umbrales se leen con float() de Python, como en calcular_umbral.py.
  Probada con dos bancos sintéticos con los conteos del informe de preparación (Python 3.14.6, pandas 3.0.0,
  numpy 2.4.2, Pillow 13.0.0). Con archivos como los de septiembre repite byte a byte la tabla, las copias y
  los mosaicos de la versión 1. Con prueba y los nueve modelos, un verificador escrito aparte (sin pandas) rehace
  la tabla sin diferencias. Se probaron además 19 caminos, entre ellos los de fallo: todos se detienen antes
  de escribir nada. Con los datos reales de validación tiene que repetir errores_val.csv
  (md5 d547362b3d8665ddc819125695794c6c).
"""

import argparse
import contextlib
import hashlib
import json
import platform
import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import PIL
from PIL import Image, ImageDraw, ImageFont

ORDEN_PART = {"ena24_dia": 0, "ena24_noche": 1, "inat": 2}
NOMBRE_PART = {"ena24_dia": "ENA24 dia", "ena24_noche": "ENA24 noche", "inat": "iNaturalist"}  # sin tildes: la letra por defecto de Pillow no siempre las tiene
VERDE, NARANJA = (0, 220, 0), (255, 140, 0)
TESELA_W, TESELA_H, PIE, COLUMNAS, FILAS = 480, 360, 30, 4, 3
NOMBRE_CONJ = {"val": "validación", "test": "prueba"}
SENSIBILIDAD = [0.20, 0.10, 0.05, 0.01]   # los umbrales de la tabla de sensibilidad de E1 en validación (experimentos.md)
ESPERADO = {  # informe de preparación; aquí solo se informa
    "val": {"fotos": 598, "con oso": 326, "cajas": 351, "ENA24": 338, "iNat": 260},
    "test": {"fotos": 578, "con oso": 313, "cajas": 349, "ENA24": 318, "iNat": 260},
}

INFORME = []


def decir(texto=""):
    print(texto)
    INFORME.append(str(texto))


def corto(run_id):
    """e1b_n_deg0_s1 -> E1b; coco_n_sinentrenar -> COCO (como en calcular_umbral.py)."""
    if run_id.startswith("coco"):
        return "COCO"
    t = run_id.split("_")[0]
    return t[0].upper() + t[1:]


def md5(ruta):
    h = hashlib.md5()
    with open(ruta, "rb") as f:
        for bloque in iter(lambda: f.read(1 << 20), b""):
            h.update(bloque)
    return h.hexdigest()


def fuente_tipo(tam):
    try:
        return ImageFont.load_default(size=tam)  # Pillow 10.1 o posterior
    except TypeError:
        return ImageFont.load_default()


def leer_cajas(ruta_txt):
    if not ruta_txt.exists():
        return []
    cajas = []
    for linea in ruta_txt.read_text().splitlines():
        p = linea.split()
        if len(p) >= 5:
            cajas.append(tuple(float(v) for v in p[1:5]))  # cx, cy, w, h normalizadas
    return cajas


def tamano_cajas(cajas, W, H):
    """Área relativa (%) y lado menor en píxeles tal como lo ve la red a 640 (lado mayor de la foto = 640)."""
    escala = 640 / max(W, H)
    areas = [w * h * 100 for _, _, w, h in cajas]
    lados = [min(w * W, h * H) * escala for _, _, w, h in cajas]
    return min(areas), min(lados)


def especies_ena24(ruta_json):
    if not ruta_json.exists():
        decir(f"AVISO: no encuentro {ruta_json}; la especie de los negativos de ENA24 queda en blanco.")
        return {}
    try:
        with open(ruta_json, encoding="utf-8") as f:
            data = json.load(f)
        cats = {c["id"]: c["name"] for c in data["categories"]}
        nombres = {im["id"]: Path(im["file_name"]).name for im in data["images"]}
        esp = {}
        for a in data["annotations"]:
            n = nombres.get(a["image_id"])
            if n is not None:
                esp.setdefault(n, set()).add(cats.get(a["category_id"], "?"))
        return {k: ", ".join(sorted(v)) for k, v in esp.items()}
    except Exception as e:  # el resto del análisis no depende de esto
        decir(f"AVISO: no pude leer las especies de {ruta_json}: {e}")
        return {}


def taxones_inat(ruta):
    """Número de observación -> taxón, del registro de licencias de los negativos de iNaturalist."""
    if not ruta.exists():
        decir(f"AVISO: no encuentro {ruta}; los negativos de otras especies de iNaturalist quedan sin especie.")
        return {}
    try:
        reg = pd.read_csv(ruta, dtype=str, keep_default_na=False)
        tax = {}
        for o, t in zip(reg["observacion_id"], reg["taxon"]):
            tax.setdefault(o.strip(), set()).add(t.strip())
        return {k: ", ".join(sorted(v)) for k, v in tax.items()}
    except Exception as e:  # el resto del análisis no depende de esto
        decir(f"AVISO: no pude leer las especies de {ruta}: {e}")
        return {}


def dibujar(ruta, cajas, dets, titulo, destino):
    with Image.open(ruta) as im:
        im = im.convert("RGB")
    W, H = im.size
    d = ImageDraw.Draw(im)
    g = max(2, round(min(W, H) / 250))
    letra = fuente_tipo(max(14, round(min(W, H) / 28)))
    for cx, cy, w, h in cajas:
        d.rectangle([(cx - w / 2) * W, (cy - h / 2) * H, (cx + w / 2) * W, (cy + h / 2) * H], outline=VERDE, width=g)
    for x1, y1, x2, y2, rotulo in dets:
        d.rectangle([x1 * W, y1 * H, x2 * W, y2 * H], outline=NARANJA, width=g)
        pos = (x1 * W + 2 * g, y1 * H + g)
        d.rectangle(d.textbbox(pos, rotulo, font=letra), fill=(0, 0, 0))  # fondo para que el rótulo se lea
        d.text(pos, rotulo, fill=NARANJA, font=letra)
    alto_banda = round(min(W, H) / 28 * 1.6)
    lienzo = Image.new("RGB", (W, H + alto_banda), (0, 0, 0))
    lienzo.paste(im, (0, alto_banda))
    ImageDraw.Draw(lienzo).text((g * 2, alto_banda * 0.15), titulo, fill=(255, 255, 255), font=letra)
    lienzo.save(destino, quality=90)
    return lienzo


def mosaicos(teselas, prefijo, carpeta):
    letra = fuente_tipo(18)
    por_hoja = COLUMNAS * FILAS
    hojas = []
    for i in range(0, len(teselas), por_hoja):
        grupo = teselas[i:i + por_hoja]
        hoja = Image.new("RGB", (COLUMNAS * TESELA_W, FILAS * (TESELA_H + PIE)), (40, 40, 40))
        d = ImageDraw.Draw(hoja)
        for j, (im, pie) in enumerate(grupo):
            x, y = (j % COLUMNAS) * TESELA_W, (j // COLUMNAS) * (TESELA_H + PIE)
            mini = im.copy()
            mini.thumbnail((TESELA_W - 4, TESELA_H - 4))
            hoja.paste(mini, (x + (TESELA_W - mini.width) // 2, y + (TESELA_H - mini.height) // 2))
            d.text((x + 6, y + TESELA_H + 5), pie, fill=(255, 255, 255), font=letra)
        destino = carpeta / f"mosaico_{prefijo}_{i // por_hoja + 1:02d}.jpg"
        hoja.save(destino, quality=85)
        hojas.append(destino)
    return hojas


def sangrar(texto, n=4):
    return " " * n + texto.replace("\n", "\n" + " " * n)


def main():
    ap = argparse.ArgumentParser(description="Errores de cada modelo con su umbral B congelado (D27), en validación o en prueba.")
    ap.add_argument("--conjunto", choices=["val", "test"], default="val")
    ap.add_argument("--dir", type=Path, default=Path("docs") / "modelado",
                    help="Carpeta con umbral_imagenes.csv y umbral_detecciones.csv.gz (por defecto docs/modelado)")
    ap.add_argument("--umbrales", type=Path, default=Path("docs") / "modelado" / "eval_final" / "umbrales_congelados.csv")
    ap.add_argument("--referencia", type=Path, default=None,
                    help="Archivo de calcular_umbral.py con los conteos del control (por defecto, según --conjunto)")
    ap.add_argument("--modelos", nargs="+", default=None,
                    help="Modelos que entran: run_id o nombre corto (E1 E1b ...), separados por espacios o comas")
    ap.add_argument("--datos", type=Path, default=Path("data") / "processed")
    ap.add_argument("--ena24-json", type=Path, default=Path("data") / "raw" / "ena24" / "ena24.json")
    ap.add_argument("--inat-negativos", type=Path,
                    default=Path("data") / "raw" / "inaturalist_negativos" / "registro_licencias.csv")
    ap.add_argument("--tabla", type=Path, default=None, help="CSV de salida (por defecto <dir>/errores_<conjunto>.csv)")
    ap.add_argument("--salida", type=Path, default=None, help="Carpeta de las copias (por defecto data/errores_<conjunto>)")
    ap.add_argument("--sobrescribir", action="store_true")
    args = ap.parse_args()
    with contextlib.suppress(Exception):           # que una consola rara no tumbe el script por un carácter
        sys.stdout.reconfigure(errors="replace")

    conj = args.conjunto
    csv_salida = args.tabla or args.dir / f"errores_{conj}.csv"
    txt_salida = csv_salida.parent / f"salida_{csv_salida.stem}.txt"     # el resumen lleva el nombre de su tabla
    salida = args.salida or Path("data") / f"errores_{conj}"
    if args.referencia:
        referencia = args.referencia
    elif conj == "test":
        referencia = args.dir / "umbral_opcion_b_test.csv"
    else:
        referencia = args.dir / "umbral_opcion_b.csv"
        if not referencia.exists() and (args.dir / "umbral_opcion_b_val.csv").exists():
            referencia = args.dir / "umbral_opcion_b_val.csv"

    if not args.sobrescribir:
        ya = [str(p) for p in (csv_salida, txt_salida) if p.exists()]
        if salida.exists() and any(salida.iterdir()):
            ya.append(str(salida))
        if ya:
            sys.exit(f"ERROR: ya existen {', '.join(ya)}. Usa --sobrescribir para rehacerlos.")
    entradas = [args.dir / "umbral_imagenes.csv", args.dir / "umbral_detecciones.csv.gz", referencia, args.umbrales]
    for p in entradas:
        if not p.exists():
            sys.exit(f"ERROR: no encuentro {p}. Ejecuta el script desde la raíz del proyecto o revisa --dir, "
                     "--umbrales y --referencia.")

    nconj = NOMBRE_CONJ[conj]
    decir(f"== listar_errores.py versión 2: {nconj} ('{conj}') ==")
    decir(f"Python {platform.python_version()} | pandas {pd.__version__} | numpy {np.__version__} | Pillow {PIL.__version__}")
    decir("Entradas y su md5:")
    for p in entradas:
        decir(f"   {md5(p)}  {p}")

    # Umbrales con float() de Python, como calcular_umbral.py: pandas lee 0.16879999999999998 (COCO) como
    # 0.1687999999999999. Las cifras de 4 decimales las leen igual (comprobado de 0.0000 a 0.9999).
    cong = pd.read_csv(args.umbrales, dtype=str, keep_default_na=False)
    if not {"run_id", "umbral_B"} <= set(cong.columns):
        sys.exit(f"ERROR: {args.umbrales} no tiene las columnas run_id y umbral_B.")
    if cong.run_id.duplicated().any():
        sys.exit(f"ERROR: {args.umbrales} tiene modelos repetidos.")
    umbral_cong = {r.strip(): (float(u) if u.strip() else float("nan")) for r, u in zip(cong.run_id, cong.umbral_B)}

    img = pd.read_csv(args.dir / "umbral_imagenes.csv")
    img = img[img.conjunto == conj].copy()
    if img.empty:
        sys.exit(f"ERROR: {args.dir / 'umbral_imagenes.csv'} no tiene fotos de '{conj}'. Revisa --dir y --conjunto.")
    for c in ("positiva", "nocturna"):
        img[c] = img[c].astype(str).str.lower().isin(["true", "1"])
    presentes = [c[len("maxconf_"):] for c in img.columns if c.startswith("maxconf_")]
    if not presentes:
        sys.exit("ERROR: umbral_imagenes.csv no tiene columnas maxconf_<RUN_ID>.")
    if args.modelos:
        elegidos = set()
        for t in (t.strip() for a in args.modelos for t in a.split(",")):
            if not t:
                continue
            hay = [m for m in presentes if t.lower() in (m.lower(), corto(m).lower())]
            if not hay:
                sys.exit(f"ERROR: el modelo '{t}' no está en umbral_imagenes.csv. Están: "
                         f"{', '.join(corto(m) for m in presentes)}")
            elegidos.update(hay)
        modelos = [m for m in presentes if m in elegidos]   # en el orden de umbral_imagenes.csv
    else:
        modelos = presentes
    sin_umbral = [m for m in modelos if m not in umbral_cong or np.isnan(umbral_cong[m])]
    if sin_umbral:
        sys.exit(f"ERROR: estos modelos no tienen umbral en {args.umbrales}: {sin_umbral}")
    umbral = {m: umbral_cong[m] for m in modelos}
    det = pd.read_csv(args.dir / "umbral_detecciones.csv.gz")
    det = det[det.conjunto == conj]

    app = next((m for m in modelos if corto(m) == "E1"), modelos[0])  # modelo de la aplicación (D19)
    decir(f"Modelos ({len(modelos)}) y umbral B congelado: " + ", ".join(f"{corto(m)} {umbral[m]}" for m in modelos))
    if corto(app) != "E1":
        decir(f"AVISO: E1 no está entre los modelos; las listas y la sensibilidad se hacen con {corto(app)}.")
    ena, ina = img[img.fuente == "ena24"], img[img.fuente == "inat"]
    obt = {"fotos": len(img), "con oso": int(img.positiva.sum()), "cajas": int(img.n_cajas.sum()),
           "ENA24": len(ena), "iNat": len(ina)}
    decir(f"Fotos de {nconj}: {obt['fotos']} ({obt['con oso']} con oso y {obt['cajas']} cajas; ENA24 {obt['ENA24']}, "
          f"iNaturalist {obt['iNat']}) -> "
          + ("coinciden con el informe de preparación" if obt == ESPERADO[conj] else
             f"NO coinciden con el informe de preparación {ESPERADO[conj]}"))

    img["particion"] = np.where(img.fuente == "inat", "inat", np.where(img.nocturna, "ena24_noche", "ena24_dia"))
    for m in modelos:
        mc = img["maxconf_" + m]
        img["falla_" + m] = np.where(img.positiva, mc < umbral[m], mc >= umbral[m])
    img["n_modelos"] = img[["falla_" + m for m in modelos]].sum(axis=1)

    # Control: el umbral y los conteos deben ser los mismos del archivo de referencia (calcular_umbral.py)
    tabla_ref = pd.read_csv(referencia, dtype={"umbral_regla_B": str, "umbral": str})   # umbrales con float(), como arriba
    faltan = {"run_id", "particion", "n_pos", "pos_detectadas", "n_neg", "neg_con_alarma"} - set(tabla_ref.columns)
    if faltan:
        sys.exit(f"ERROR: {referencia} no tiene las columnas {sorted(faltan)}.")
    if "conjunto" in tabla_ref.columns and set(tabla_ref.conjunto.astype(str)) != {conj}:
        sys.exit(f"ERROR: {referencia} es de {sorted(set(tabla_ref.conjunto.astype(str)))}, no de '{conj}'.")
    col_u = "umbral_regla_B" if "umbral_regla_B" in tabla_ref.columns else "umbral"
    distintos = []
    for m in modelos:
        filas_m = tabla_ref[tabla_ref.run_id == m]
        if filas_m.empty:
            distintos.append(f"{m}: no está en el archivo de referencia")
            continue
        u_ref = sorted(set(float(u) for u in filas_m[col_u]))
        if u_ref != [umbral[m]]:
            distintos.append(f"{m}: umbral congelado {umbral[m]}, en la referencia {u_ref}")
        for part in ("ena24", "inat"):
            sub = img[img.fuente == part]
            r = filas_m[filas_m.particion == part]
            if len(r) != 1:
                distintos.append(f"{m} {part}: {len(r)} filas en la referencia")
                continue
            r = r.iloc[0]
            esperado = (int(r.n_pos), int(r.n_neg), int(r.n_pos - r.pos_detectadas), int(r.neg_con_alarma))
            obtenido = (int(sub.positiva.sum()), int((~sub.positiva).sum()),
                        int((sub.positiva & sub["falla_" + m]).sum()), int((~sub.positiva & sub["falla_" + m]).sum()))
            if obtenido != esperado:
                distintos.append(f"{m} {part}: con oso, sin oso, con oso sin aviso y falsas alarmas {obtenido}; "
                                 f"en la referencia {esperado}")
    if distintos:
        decir(f"Control contra {referencia.name}: NO PASA")
        for d in distintos:
            decir(f"   {d}")
        sys.exit("ERROR: el control no pasa; no se escribe nada. Revisa --dir, --conjunto, --referencia y --umbrales.")
    decir(f"Control contra {referencia.name}: umbrales y conteos idénticos ({len(modelos)} modelos, ENA24 e iNaturalist)")
    for m in modelos:
        if not (det.run_id == m).any():
            decir(f"AVISO: {m} no tiene detecciones de '{conj}' en umbral_detecciones.csv.gz; sus copias saldrán sin cajas naranjas.")

    # Tamaño de las cajas reales de todas las fotos con oso (para comparar perdidas frente a todas)
    imgs_dir, lbl_dir = args.datos / "images" / conj, args.datos / "labels" / conj
    tam_cuaderno = img[["archivo", "ancho", "alto"]].copy() if {"ancho", "alto"} <= set(img.columns) else None
    area, lado, ancho, alto = {}, {}, {}, {}
    for r in img.itertuples():
        ruta = imgs_dir / r.archivo
        if not ruta.exists():
            sys.exit(f"ERROR: no encuentro {ruta}")
        with Image.open(ruta) as im:
            ancho[r.archivo], alto[r.archivo] = im.size
        if r.positiva:
            cajas = leer_cajas(lbl_dir / (Path(r.archivo).stem + ".txt"))
            if cajas:
                area[r.archivo], lado[r.archivo] = tamano_cajas(cajas, ancho[r.archivo], alto[r.archivo])
    img["ancho"], img["alto"] = img.archivo.map(ancho), img.archivo.map(alto)
    img["area_min_pct"], img["lado_min_px640"] = img.archivo.map(area), img.archivo.map(lado)
    if tam_cuaderno is not None:
        n_dist = int(((tam_cuaderno.ancho.values != img.ancho.values) | (tam_cuaderno.alto.values != img.alto.values)).sum())
        decir("Tamaño de las fotos frente a umbral_imagenes.csv: "
              + ("igual en todas" if n_dist == 0 else f"AVISO, distinto en {n_dist} fotos (¿orientación EXIF?)"))

    especies = especies_ena24(args.ena24_json)
    taxones = taxones_inat(args.inat_negativos)

    def tipo_negativo(nombre):
        if nombre.startswith("ena24_"):
            return especies.get(nombre[len("ena24_"):], "")
        return "otra especie (iNat)" if nombre.startswith("inatneg_") else "rastro o paisaje (iNat)"

    def tipo_detallado(nombre):
        """Para el resumen: la especie también en los negativos de iNaturalist (en la tabla no cambia)."""
        if nombre.startswith("ena24_"):
            return f"{especies.get(nombre[len('ena24_'):], '') or '(sin dato)'} (ENA24)"
        if nombre.startswith("inatneg_"):
            t = taxones.get(nombre.split("_")[1], "")
            return f"{t} (iNat)" if t else "otra especie (iNat)"
        return "rastro o paisaje (iNat)"

    err = img[img.n_modelos > 0].copy()
    err["tipo"] = np.where(err.positiva, "oso_perdido", "falsa_alarma")
    err["modelos_que_fallan"] = [" ".join(corto(m) for m in modelos if fila["falla_" + m]) for _, fila in err.iterrows()]
    err["negativo"] = [tipo_negativo(a) if not p else "" for a, p in zip(err.archivo, err.positiva)]
    err["_orden"] = err.particion.map(ORDEN_PART)
    err = err.sort_values(["tipo", "_orden", "n_modelos", "archivo"], ascending=[False, True, False, True])
    err["_n"] = range(1, len(err) + 1)          # número de la copia; no va a la tabla
    if especies:
        en_json = sum(1 for a in img.archivo if a.startswith("ena24_") and a[len("ena24_"):] in especies)
        n_ena = int((img.fuente == "ena24").sum())
        decir(f"Fotos de ENA24 de {nconj} encontradas en el JSON: {en_json} de {n_ena}")
    if taxones:
        inatneg = [a for a in img.archivo if a.startswith("inatneg_")]
        con_taxon = sum(1 for a in inatneg if a.split("_")[1] in taxones)
        decir(f"Negativos de otras especies de iNaturalist encontrados en el registro: {con_taxon} de {len(inatneg)}")

    # Copias dibujadas y mosaicos
    if salida.exists() and args.sobrescribir:
        shutil.rmtree(salida)
    carpetas = {"oso_perdido": salida / "osos_perdidos", "falsa_alarma": salida / "falsas_alarmas"}
    for c in carpetas.values():
        c.mkdir(parents=True, exist_ok=True)
    teselas = {"oso_perdido": [], "falsa_alarma": []}
    ref_modelo, ref_conf = [], []
    for i, (_, r) in enumerate(err.iterrows(), start=1):
        fallan = [m for m in modelos if r["falla_" + m]]
        ref = max(fallan, key=lambda m: r["maxconf_" + m])  # el que falla con mayor confianza
        d = det[(det.run_id == ref) & (det.archivo == r.archivo)].sort_values("conf", ascending=False)
        d = d[d.conf >= (0.05 if r.positiva else umbral[ref])].head(3)
        dets = [(q.x1, q.y1, q.x2, q.y2, f"{corto(ref)} {q.conf:.2f}") for q in d.itertuples()]
        cajas = leer_cajas(lbl_dir / (Path(r.archivo).stem + ".txt")) if r.positiva else []
        ref_modelo.append(corto(ref))
        ref_conf.append(round(r["maxconf_" + ref], 4))
        titulo = (f"{r.archivo} | {NOMBRE_PART[r.particion]} | falla en {r.n_modelos}/{len(modelos)}: "
                  f"{r.modelos_que_fallan}" + ("" if dets or not r.positiva else " | sin detecciones >= 0.05"))
        nombre = f"{i:03d}_{r.n_modelos}de{len(modelos)}_{r.particion}_{r.archivo}"  # el número conserva el orden
        lienzo = dibujar(imgs_dir / r.archivo, cajas, dets, titulo, carpetas[r.tipo] / nombre)
        extra = r.negativo[:18] if not r.positiva else f"{corto(app)} {r['maxconf_' + app]:.2f}"
        teselas[r.tipo].append((lienzo, f"{Path(r.archivo).stem[:26]} | {r.n_modelos}/{len(modelos)} | {extra}"))
    err["modelo_dibujado"], err["conf_dibujada"] = ref_modelo, ref_conf
    hojas = mosaicos(teselas["oso_perdido"], "osos_perdidos", salida)
    hojas += mosaicos(teselas["falsa_alarma"], "falsas_alarmas", salida)

    columnas = (["archivo", "tipo", "particion", "n_modelos", "modelos_que_fallan", "n_cajas", "area_min_pct",
                 "lado_min_px640", "ancho", "alto", "negativo", "modelo_dibujado", "conf_dibujada"]
                + ["maxconf_" + m for m in modelos])
    csv_salida.parent.mkdir(parents=True, exist_ok=True)
    err[columnas].round(4).to_csv(csv_salida, index=False)

    # Resumen (lo mismo que la versión 1)
    pd.set_option("display.width", 200)
    pos, neg = img[img.positiva], img[~img.positiva]
    decir("\nFotos con oso sin aviso, por modelo:")
    decir(pd.DataFrame({corto(m): pos[pos["falla_" + m]].groupby("particion").size() for m in modelos})
          .reindex(list(ORDEN_PART)).fillna(0).astype(int).to_string())
    decir("\nFalsas alarmas, por modelo:")
    decir(pd.DataFrame({corto(m): neg[neg["falla_" + m]].groupby("particion").size() for m in modelos})
          .reindex(list(ORDEN_PART)).fillna(0).astype(int).to_string())
    for tipo, sub in (("Fotos con oso", pos), ("Fotos sin oso", neg)):
        s = sub[sub.n_modelos > 0]
        decir(f"\n{tipo} con error en al menos un modelo, según en cuántos de los {len(modelos)} modelos falla:")
        decir(pd.crosstab(s.particion, s.n_modelos, margins=True, margins_name="total").to_string()
              if len(s) else "   ninguna")

    decir("\nTamaño del oso tal como lo ve la red (lado menor de la caja más pequeña, en px a 640):")
    tramos = [0, 16, 32, 64, 10000]
    etiquetas = ["< 16", "16-32", "32-64", ">= 64"]
    for fuente in ("ena24", "inat"):
        p = pos[pos.fuente == fuente]
        tabla = pd.DataFrame({
            "todas": pd.cut(p.lado_min_px640, tramos, labels=etiquetas, right=False).value_counts(),
            "perdidas por >= 1 modelo": pd.cut(p[p.n_modelos > 0].lado_min_px640, tramos, labels=etiquetas,
                                               right=False).value_counts(),
            f"perdidas por {corto(app)}": pd.cut(p[p["falla_" + app]].lado_min_px640, tramos, labels=etiquetas,
                                              right=False).value_counts(),
        }).reindex(etiquetas).fillna(0).astype(int)
        decir(f"  {'ENA24' if fuente == 'ena24' else 'iNaturalist'}:")
        decir(sangrar(tabla.to_string()))

    s = err[(err.tipo == "falsa_alarma")]
    decir("\nFalsas alarmas por tipo de negativo, como en la columna 'negativo' de la tabla (fotos distintas):")
    decir(sangrar(s.negativo.replace("", "(sin dato)").value_counts().to_string()) if len(s) else "    ninguna")

    # Resumen (nuevo en la versión 2: lo que en validación se hizo a mano)
    n_m = len(modelos)
    decir(f"\nFotos con oso que pierde {corto(app)} (modelo de la aplicación), en el orden de la tabla y de las copias:")
    pa = err[err.positiva & err["falla_" + app]]
    if pa.empty:
        decir("   ninguna")
    else:
        decir(pd.DataFrame({
            "copia": [f"{n:03d}" for n in pa._n], "archivo": pa.archivo, "partición": pa.particion,
            f"conf. {corto(app)}": [f"{v:.4f}" for v in pa["maxconf_" + app]],
            "lado px640": ["-" if pd.isna(v) else f"{v:.0f}" for v in pa.lado_min_px640],
            "fallan": [f"{n}/{n_m}" for n in pa.n_modelos], "modelos que fallan": pa.modelos_que_fallan,
        }).to_string(index=False))
    decir(f"\nFalsas alarmas de {corto(app)}:")
    fa = err[~err.positiva & err["falla_" + app]]
    if fa.empty:
        decir("   ninguna")
    else:
        decir(pd.DataFrame({
            "copia": [f"{n:03d}" for n in fa._n], "archivo": fa.archivo, "partición": fa.particion,
            "negativo": [tipo_detallado(a) for a in fa.archivo],
            f"conf. {corto(app)}": [f"{v:.4f}" for v in fa["maxconf_" + app]],
            "fallan": [f"{n}/{n_m}" for n in fa.n_modelos], "modelos que fallan": fa.modelos_que_fallan,
        }).to_string(index=False))
    if n_m > 1:
        for tipo, texto in (("oso_perdido", "Fotos con oso sin aviso"), ("falsa_alarma", "Falsas alarmas")):
            t = err[(err.tipo == tipo) & (err.n_modelos == n_m)]
            decir(f"\n{texto} en los {n_m} modelos: " + ("ninguna" if t.empty else
                  ", ".join(f"{n:03d} {a} ({NOMBRE_PART[p]})" for n, a, p in zip(t._n, t.archivo, t.particion))))

    decir(f"\nFalsas alarmas por tipo de negativo, con la especie de iNaturalist (fotos sin oso de {nconj}):")
    tn = neg.assign(tipo_neg=neg.archivo.map(tipo_detallado))
    tabla = tn.groupby("tipo_neg").agg(fotos=("archivo", "size"),
                                       con_alarma_en_algun_modelo=("n_modelos", lambda v: int((v > 0).sum())),
                                       con_alarma_en_app=("falla_" + app, "sum"))
    tabla = tabla.rename(columns={"con_alarma_en_algun_modelo": "con alarma en algún modelo",
                                  "con_alarma_en_app": f"con alarma en {corto(app)}"})
    tabla.index.name = "negativo"
    tabla = tabla.sort_values(["con alarma en algún modelo", "fotos"], ascending=False)
    decir(sangrar(tabla.astype(int).to_string()))

    decir(f"\nSensibilidad de {corto(app)} al umbral (informativa, como en validación: el umbral no cambia, D27 punto 6).")
    decir("Fotos con alguna caja por encima del umbral, aunque la caja no caiga sobre el oso:")
    mc = img["maxconf_" + app]
    filas = []
    for t in [umbral[app]] + [u for u in SENSIBILIDAD if u < umbral[app]]:
        a = mc >= t
        fila = {"umbral": f"{t:.4f}" + (" (B)" if t == umbral[app] else "")}
        for nombre_f, f in (("ENA24", img.fuente == "ena24"), ("iNat", img.fuente == "inat"), ("total", img.fuente.notna())):
            fila[f"con oso, {nombre_f}"] = f"{int((a & f & img.positiva).sum())}/{int((f & img.positiva).sum())}"
        for nombre_f, f in (("ENA24", img.fuente == "ena24"), ("iNat", img.fuente == "inat")):
            fila[f"falsas alarmas, {nombre_f}"] = f"{int((a & f & ~img.positiva).sum())}/{int((f & ~img.positiva).sum())}"
        filas.append(fila)
    decir(pd.DataFrame(filas).to_string(index=False))

    decir(f"\nTabla: {csv_salida} ({len(err)} fotos)")
    decir(f"Copias dibujadas: {carpetas['oso_perdido']} y {carpetas['falsa_alarma']}")
    decir("Mosaicos:")
    for h in hojas:
        decir(f"   {h}")
    decir(f"Este resumen: {txt_salida}")
    txt_salida.write_text("\n".join(INFORME) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
