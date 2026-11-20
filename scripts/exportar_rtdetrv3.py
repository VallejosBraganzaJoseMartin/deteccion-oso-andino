#!/usr/bin/env python3
"""
exportar_rtdetrv3.py

Exporta en el equipo local las detecciones de un modelo de RT-DETRv3 (implementación oficial, PaddlePaddle 3.3.0
en CPU) sobre validación, prueba y las fotos de oso andino de WCS, para la evaluación final de la iteración 1
(ficha D27, puntos 7.3, 8, 9.2 y 10). Está hecho a partir de medir_velocidad_cpu_rtdetrv3.py: la misma red, la
misma carga de pesos, el mismo preproceso y los mismos hilos.

Se corre con el Python de venv_paddle, desde la raíz del proyecto, un modelo por ejecución:

    $PY = "C:\\Users\\Martin\\venv_paddle\\Scripts\\python.exe"
    & $PY scripts\\exportar_rtdetrv3.py --repo C:\\Users\\Martin\\RT-DETRv3 `
        --pesos modelos\\e6_rtdetrv3r18_s0\\e6_rtdetrv3r18_s0_best.pdparams

Orden (D27, punto 9.2):
  0. Comprobaciones previas, antes de cargar la red: que estén todas las fotos (598 de validación, 578 de prueba
     y 462 de WCS), las etiquetas de validación, la exportación de validación hecha en GPU y el mAP de eval_p33,
     y que el mAP de esa exportación de GPU, calculado aquí, repita eval_p33/map_comun.csv. Así se sabe que las
     cajas reales se arman como en el cuaderno antes de gastar 14 minutos. De prueba y de WCS solo se comprueba
     que los archivos existan: no se abre ninguno hasta que pase el control de validación.
  1. Validación y control (D27, punto 7.3). La exportación en CPU tiene que repetir la hecha en GPU:
       - la confianza máxima de cada una de las 598 fotos, con 0.001 o menos;
       - el mAP50-95 y el mAP50 globales de pycocotools, con 0.002 o menos frente a eval_p33/map_comun.csv.
     Si no los repite, se detiene sin abrir prueba (D27, punto 8: la exportación pasa a Kaggle).
     Informa además, sin que detenga nada, cuántas fotos cambiarían de decisión con el umbral congelado.
  2. Prueba: escribe <RUN_ID>_detecciones_test.csv.gz. No lee etiquetas de prueba ni calcula ni muestra ninguna
     métrica: solo cuenta fotos y filas.
  3. WCS: escribe <RUN_ID>_detecciones_wcs.csv.gz con las 462 fotos originales de data/raw/wcs/imagenes (no con
     las copias de revisión, que están reducidas y llevan cajas y una banda dibujadas). La clave de cada foto es
     su ruta en LILA (file_name, por ejemplo animals/0472/1927.jpg). Qué fotos se evalúan y con qué categoría lo
     decide el script de WCS: este no usa la columna copia_revision de wcs_descarga.csv, que está corrida en 48
     filas (descargar_wcs.py la asigna por posición a una tabla ordenada de otra forma; las copias en sí están
     bien nombradas).

Conversión: la de la sección 7 de rtdetrv3_entrenar.ipynb, que exportó validación en GPU a partir del bbox.json
de la evaluación de PaddleDetection. Verificado en el código (commit 349e7d9):
  - el posproceso (DETRPostProcess) da 300 cajas por foto en píxeles de la foto original, sin recortarlas;
  - get_det_res (ppdet/metrics/json_results.py) las pasa a [x, y, ancho, alto] con bias = 0 (ninguna
    configuración define bias) y sin umbral (save_threshold = 0);
  - el cuaderno las recorta al borde, las normaliza con el ancho y el alto de la foto con la orientación EXIF
    aplicada (como cv2.imdecode, que también la aplica: comprobado con OpenCV 4.5.5), se queda con las de
    confianza >= 0.001 y redondea a 6 decimales;
  - orden: fotos por nombre y, dentro de cada foto, el del posproceso. La exportación de GPU tiene primero las
    fotos con oso y después las vacías, porque COCODataSet junta así los registros (ppdet/data/source/coco.py,
    líneas 248 a 250). No cambia ninguna cifra: el cuaderno lee por nombre de archivo y pycocotools agrupa las
    detecciones por foto;
  - EvalReader y TestReader de la configuración oficial tienen las mismas operaciones (Decode, Resize a
    640 x 640 sin conservar la proporción con interpolación cúbica, NormalizeImage y Permute). Se comprueba.

Salidas, en --salida (por defecto docs/modelado/eval_final/rtdetrv3/):
  <RUN_ID>_detecciones_val_cpu.csv.gz   validación exportada en CPU. No se sube a Kaggle: el cuaderno usa la de GPU
  <RUN_ID>_control_val.csv              por foto de validación: confianza máxima en GPU y en CPU, y la diferencia
  <RUN_ID>_detecciones_test.csv.gz      prueba: es lo que se sube a rtdetrv3deteccionoso, en una versión nueva
  <RUN_ID>_detecciones_wcs.csv.gz       WCS: lo lee el script de WCS
  <RUN_ID>_exportacion.txt              lo mismo que se imprime; cada ejecución se añade al final

Cada archivo de detecciones se escribe entero al terminar su fase (primero con otro nombre, y después se
renombra), así que nunca queda uno a medias. Si una ejecución se corta, la siguiente reutiliza las fases ya
terminadas: la validación se vuelve a controlar a partir de su archivo (unos segundos) y prueba y WCS se saltan
si ya están. Con --sobrescribir se rehace todo. Con --solo-control se detiene después del control de validación.

Versión 1 (20 nov 2026). Probado en Linux con Python 3.12.13, PaddlePaddle 3.3.0 para CPU y las 67 versiones de
requisitos_rtdetrv3.txt, con fotos sintéticas (una con orientación EXIF 6) y pesos aleatorios; la "exportación de
GPU" de la prueba salió de tools/eval.py y de la conversión del cuaderno, copiada tal cual. Caminos probados: la
corrida completa; otra corrida que reutiliza las fases hechas; --solo-control; --sobrescribir; un corte a mitad de
prueba y su reanudación; los que se detienen sin abrir prueba (control 1 o control 2 que no pasan, una foto de
validación o de WCS que falta, --clases equivocado); y una foto de prueba con otro tamaño, que detiene la fase sin
escribir el archivo. Las funciones que leen las entradas se probaron también con los archivos reales (exportaciones
de GPU de E6 y E6b, eval_p33, docs/wcs y umbrales_congelados.csv). No probado en Windows.
"""

import argparse
import contextlib
import csv
import io
import os
import platform
import statistics
import subprocess
import sys
import time
from pathlib import Path

os.environ.setdefault("MPLBACKEND", "Agg")  # ppdet importa matplotlib; sin ventana

# ---------------------------------------------------------------------------------------------------------------
# Fijado en la ficha D27 (18 nov 2026), antes de tocar prueba. No se cambia.
# ---------------------------------------------------------------------------------------------------------------
TOL_CONF = 0.001     # punto 7.3: confianza máxima de cada foto de validación, CPU frente a la exportación de GPU
TOL_MAP = 0.002      # punto 7.3: mAP50-95 y mAP50 globales de validación, CPU frente a eval_p33/map_comun.csv
# ---------------------------------------------------------------------------------------------------------------
TOL_PREVIO = 0.0005  # control previo: el mAP de la exportación de GPU, calculado aquí, repite map_comun.csv
CONF_MIN = 0.001     # como la exportación de validación (rtdetrv3_entrenar.ipynb, sección 7)
DECIMALES = 6
COMMIT = "349e7d99a5065e7b684118912e6a74178d4f4625"
CONFIG_OFICIAL = Path("configs") / "rtdetrv3" / "rtdetrv3_r18vd_6x_coco.yml"
TRANSFORMS_ESPERADAS = ["Decode", "Resize", "NormalizeImage", "Permute"]
GIRA = {5, 6, 7, 8}  # orientaciones EXIF con las que OpenCV gira la foto e intercambia ancho y alto
ESPERADO = {         # informe de preparación (validación y prueba) y revisión de WCS (2 oct)
    "val": {"imagenes": 598, "positivas": 326, "cajas": 351, "ena24": 338, "inat": 260},
    "test": {"imagenes": 578, "ena24": 318, "inat": 260},
    "wcs": {"imagenes": 462},
}
COLUMNAS = ["archivo", "conf", "x1", "y1", "x2", "y2"]
CADA = 50            # cada cuántas fotos se informa el avance

REGISTRO = None      # <RUN_ID>_exportacion.txt: cada línea se añade en cuanto se imprime (si el proceso se corta,
                     # lo impreso hasta ahí queda guardado)


def decir(texto=""):
    print(texto, flush=True)
    if REGISTRO is not None:
        with open(REGISTRO, "a", encoding="utf-8") as f:
            f.write(f"{texto}\n")


def silencio():
    """pycocotools imprime mucho; se descarta lo que escribe en pantalla."""
    return contextlib.redirect_stdout(io.StringIO())


# ---------------------------------------------------------------------------------------------------------------
# Fotos, etiquetas y mAP (mismas funciones que evaluar_umbral_yolo26.ipynb y comprobar_cajas_por_foto.py)
# ---------------------------------------------------------------------------------------------------------------
def tamano_visto(ruta):
    """Ancho, alto y orientación EXIF, como la leen PaddleDetection y Ultralytics (con el giro aplicado)."""
    from PIL import Image
    with Image.open(ruta) as im:
        W, H = im.size
        orient = im.getexif().get(0x0112, 1)
    return (H, W, orient) if orient in GIRA else (W, H, orient)


def fuente_de(nombre):
    if nombre.startswith("ena24_"):
        return "ena24"
    if nombre.startswith(("inat_", "inatneg_")):
        return "inat"
    return "otra"


def leer_cajas(ruta_txt):
    """Cajas YOLO (cx, cy, w, h normalizadas) -> esquinas (x1, y1, x2, y2). Como el cuaderno."""
    import numpy as np
    if not ruta_txt.exists():
        return np.zeros((0, 4))
    filas = [l.split() for l in ruta_txt.read_text(encoding="utf-8").splitlines() if l.strip()]
    if not filas:
        return np.zeros((0, 4))
    a = np.array([[float(v) for v in f[1:5]] for f in filas])
    return np.stack([a[:, 0] - a[:, 2] / 2, a[:, 1] - a[:, 3] / 2,
                     a[:, 0] + a[:, 2] / 2, a[:, 1] + a[:, 3] / 2], axis=1)


def gt_coco(fotos, cajas):
    """Cajas reales en formato COCO (píxeles), recortadas al borde. Copia de gt_coco del cuaderno."""
    from pycocotools.coco import COCO
    imagenes, anotaciones, recortadas, descartadas = [], [], 0, 0
    for img_id, f in enumerate(fotos, start=1):
        W, H = f["ancho"], f["alto"]
        imagenes.append({"id": img_id, "file_name": f["archivo"], "width": W, "height": H})
        for x1, y1, x2, y2 in cajas[f["archivo"]]:
            c = (float(x1 * W), float(y1 * H), float(x2 * W), float(y2 * H))
            rc = (max(0.0, c[0]), max(0.0, c[1]), min(float(W), c[2]), min(float(H), c[3]))
            recortadas += rc != c
            if rc[2] - rc[0] <= 0 or rc[3] - rc[1] <= 0:
                descartadas += 1
                continue
            anotaciones.append({"id": len(anotaciones) + 1, "image_id": img_id, "category_id": 1, "iscrowd": 0,
                                "bbox": [rc[0], rc[1], rc[2] - rc[0], rc[3] - rc[1]],
                                "area": (rc[2] - rc[0]) * (rc[3] - rc[1])})
    gt = COCO()
    gt.dataset = {"images": imagenes, "annotations": anotaciones, "categories": [{"id": 1, "name": "oso"}]}
    with silencio():
        gt.createIndex()
    return gt, recortadas, descartadas


def map_coco(gt, det, fotos, nombres):
    """mAP50-95 y mAP50 de pycocotools (parámetros estándar) sobre las fotos `nombres`. Como el cuaderno: las
    detecciones normalizadas se pasan a píxeles con el ancho y el alto de cada foto."""
    from pycocotools.cocoeval import COCOeval
    tam = {f["archivo"]: (float(f["ancho"]), float(f["alto"])) for f in fotos}
    ids = {f["archivo"]: i for i, f in enumerate(fotos, start=1)}
    lista = [{"image_id": ids[a], "category_id": 1, "score": float(s),
              "bbox": [float(x1 * tam[a][0]), float(y1 * tam[a][1]),
                       float((x2 - x1) * tam[a][0]), float((y2 - y1) * tam[a][1])]}
             for a, s, x1, y1, x2, y2 in det[COLUMNAS].itertuples(index=False, name=None)]
    if not lista:
        return float("nan"), float("nan")
    with silencio():
        dt = gt.loadRes(lista)
        ev = COCOeval(gt, dt, "bbox")
        ev.params.imgIds = [ids[a] for a in nombres]
        ev.evaluate()
        ev.accumulate()
        ev.summarize()
    return float(ev.stats[0]), float(ev.stats[1])


def a_filas(clave, cajas, W, H):
    """Salida del posproceso -> filas (archivo, conf, x1, y1, x2, y2), con la conversión exacta de la exportación de
    validación: get_det_res (bias = 0) y después la sección 7 de rtdetrv3_entrenar.ipynb."""
    filas = []
    for num_id, score, xmin, ymin, xmax, ymax in cajas.tolist():   # .tolist(), como get_det_res: floats de float32
        if int(num_id) < 0:
            continue
        x, y, w, h = xmin, ymin, xmax - xmin, ymax - ymin
        filas.append((clave, score, max(0.0, x) / W, max(0.0, y) / H, min(W, x + w) / W, min(H, y + h) / H))
    return filas


def a_tabla(filas):
    import pandas as pd
    det = pd.DataFrame(filas, columns=COLUMNAS)
    det = det[det.conf >= CONF_MIN]
    return det.round(DECIMALES).reset_index(drop=True)


def leer_detecciones(ruta, validas=None):
    """Un archivo de detecciones (archivo, conf, x1, y1, x2, y2), con las comprobaciones de leer_externo del cuaderno."""
    import pandas as pd
    det = pd.read_csv(ruta)
    faltan = set(COLUMNAS) - set(det.columns)
    if faltan:
        raise SystemExit(f"{ruta}: faltan las columnas {sorted(faltan)}")
    det = det[COLUMNAS].copy()
    det["archivo"] = det["archivo"].astype(str)
    if validas is not None:
        ajenos = set(det.archivo) - set(validas)
        if ajenos:
            raise SystemExit(f"{ruta}: {len(ajenos)} archivos que no son de este conjunto, p. ej. {sorted(ajenos)[:3]}")
    if not det.conf.between(0, 1).all():
        raise SystemExit(f"{ruta}: confianzas fuera de [0, 1]")
    det = det[det.conf >= CONF_MIN].reset_index(drop=True)
    xy = det[["x1", "y1", "x2", "y2"]].to_numpy(dtype=float)
    if len(det) and (((xy < -1e-6) | (xy > 1 + 1e-6)).any() or (det.x2 < det.x1).any() or (det.y2 < det.y1).any()):
        raise SystemExit(f"{ruta}: cajas con coordenadas imposibles")
    return det


def escribir(det, ruta):
    """Escribe entero y después renombra: si el proceso se corta, no queda un archivo a medias con el nombre final."""
    temporal = ruta.with_name(ruta.name + ".tmp")
    det.to_csv(temporal, index=False, compression="gzip" if ruta.suffix == ".gz" else None)
    os.replace(temporal, ruta)


def buscar_gpu(carpeta, run_id):
    """<RUN_ID>_detecciones_val.csv.gz (o .csv): directamente en la carpeta o en sus subcarpetas."""
    nombres = (f"{run_id}_detecciones_val.csv.gz", f"{run_id}_detecciones_val.csv")
    directos = [carpeta / n for n in nombres if (carpeta / n).is_file()]
    if directos:
        return directos
    return sorted(p for n in nombres for p in carpeta.rglob(n) if p.is_file())


def leer_map_ref(ruta, run_id):
    """{particion: (mAP50-95, mAP50)} de validación para run_id, de un map_comun.csv del cuaderno."""
    ref = {}
    with open(ruta, newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if r["run_id"] == run_id and r["conjunto"] == "val":
                ref[r["particion"]] = (float(r["mAP50_95_coco"]), float(r["mAP50_coco"]))
    return ref


def umbral_congelado(ruta, run_id):
    if not ruta.is_file():
        return None
    with open(ruta, newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if r["run_id"] == run_id and r.get("umbral_B", "").strip():
                return float(r["umbral_B"])
    return None


def max_por_foto(det, nombres):
    m = det.groupby("archivo").conf.max()
    return {a: float(m.get(a, 0.0)) for a in nombres}


def estad(valores):
    v = sorted(valores)
    if not v:
        return float("nan"), float("nan"), float("nan")
    p99 = statistics.quantiles(v, n=100, method="inclusive")[98] if len(v) > 1 else v[0]
    return statistics.median(v), p99, v[-1]


def nombre_cpu():
    if platform.system() == "Windows":
        try:
            import winreg
            with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, r"HARDWARE\DESCRIPTION\System\CentralProcessor\0") as k:
                return winreg.QueryValueEx(k, "ProcessorNameString")[0].strip()
        except OSError:
            pass
    try:
        for linea in Path("/proc/cpuinfo").read_text().splitlines():
            if linea.startswith("model name"):
                return linea.split(":", 1)[1].strip()
    except OSError:
        pass
    return platform.processor() or "desconocida"


def commit_del_repo(repo):
    try:
        r = subprocess.run(["git", "-C", str(repo), "rev-parse", "HEAD"], capture_output=True, text=True, timeout=30)
        if r.returncode == 0:
            return r.stdout.strip()
    except (OSError, subprocess.SubprocessError):
        pass
    return "no determinado (¿git en el PATH?)"


def minutos(s):
    return f"{s / 60:.1f} min"


# ---------------------------------------------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(description="Exporta las detecciones de RT-DETRv3 en CPU: validación (control), "
                                             "prueba y WCS (D27).")
    ap.add_argument("--repo", required=True, type=Path, help="carpeta del repositorio clxia12/RT-DETRv3")
    ap.add_argument("--pesos", required=True, type=Path, help="archivo <RUN_ID>_best.pdparams")
    ap.add_argument("--clases", type=int, default=1, help="num_classes con que se entrenó (1: oso)")
    ap.add_argument("--hilos", type=int, default=8, help="hilos de CPU de Paddle (8, como en la medición de velocidad)")
    ap.add_argument("--datos", type=Path, default=Path("data") / "processed", help="dataset (images/ y labels/)")
    ap.add_argument("--rtdetr", type=Path, default=Path("docs") / "modelado" / "rtdetrv3",
                    help="carpeta con <RUN_ID>_detecciones_val.csv.gz de la GPU (se busca también en subcarpetas)")
    ap.add_argument("--map-ref", type=Path, default=Path("docs") / "modelado" / "eval_p33" / "map_comun.csv")
    ap.add_argument("--umbrales", type=Path,
                    default=Path("docs") / "modelado" / "eval_final" / "umbrales_congelados.csv",
                    help="solo para informar cuántas fotos cambiarían de decisión con el umbral congelado")
    ap.add_argument("--wcs-tabla", type=Path, default=Path("docs") / "wcs" / "wcs_descarga.csv")
    ap.add_argument("--wcs-imagenes", type=Path, default=Path("data") / "raw" / "wcs" / "imagenes")
    ap.add_argument("--salida", type=Path, default=Path("docs") / "modelado" / "eval_final" / "rtdetrv3")
    ap.add_argument("--solo-control", action="store_true", help="detenerse después del control de validación")
    ap.add_argument("--sobrescribir", action="store_true", help="rehacer las fases aunque sus archivos ya existan")
    args = ap.parse_args()
    with contextlib.suppress(Exception):           # que una consola rara no tumbe el script por un carácter
        sys.stdout.reconfigure(errors="replace")

    run_id = args.pesos.stem.removesuffix("_best")
    args.salida.mkdir(parents=True, exist_ok=True)
    salidas = {"val": args.salida / f"{run_id}_detecciones_val_cpu.csv.gz",
               "control": args.salida / f"{run_id}_control_val.csv",
               "test": args.salida / f"{run_id}_detecciones_test.csv.gz",
               "wcs": args.salida / f"{run_id}_detecciones_wcs.csv.gz",
               "txt": args.salida / f"{run_id}_exportacion.txt"}
    global REGISTRO
    REGISTRO = salidas["txt"]
    try:
        codigo = ejecutar(args, run_id, salidas)
    except SystemExit as e:               # los errores con mensaje también quedan en el registro
        if e.code not in (None, 0, 1):
            decir(f"ERROR: {e.code}")
            codigo = 1
        else:
            codigo = e.code or 0
    decir()
    sys.exit(codigo)


def ejecutar(args, run_id, salidas):
    t_inicio = time.time()
    decir("=" * 100)
    decir(f"exportar_rtdetrv3.py versión 1 | {run_id} | {time.strftime('%Y-%m-%d %H:%M:%S')}")

    # ------------------------------------------------------------------------------------------- 0. comprobaciones
    decir("== 0. Comprobaciones previas ==")
    config = args.repo / CONFIG_OFICIAL
    if not config.is_file():
        raise SystemExit(f"No encuentro {config}. ¿--repo apunta a la carpeta del repositorio?")
    if not args.pesos.is_file() or args.pesos.suffix != ".pdparams":
        raise SystemExit(f"No encuentro el archivo de pesos .pdparams {args.pesos}")

    def jpgs(conj):
        carpeta = args.datos / "images" / conj
        if not carpeta.is_dir():
            raise SystemExit(f"No existe {carpeta}. Correr desde la raíz del proyecto o indicar --datos.")
        return sorted(carpeta.glob("*.jpg"))

    rutas_val, rutas_test = jpgs("val"), jpgs("test")

    # Validación: se abre todo (tamaño, orientación EXIF y etiquetas), como la sección 3 del cuaderno
    fotos_val, cajas_val, sin_etiqueta = [], {}, 0
    for ruta in rutas_val:
        W, H, orient = tamano_visto(ruta)
        txt = args.datos / "labels" / "val" / (ruta.stem + ".txt")
        sin_etiqueta += not txt.exists()
        cajas_val[ruta.name] = leer_cajas(txt)
        fotos_val.append({"archivo": ruta.name, "ruta": ruta, "fuente": fuente_de(ruta.name), "ancho": W, "alto": H,
                          "orientacion": orient, "n_cajas": len(cajas_val[ruta.name])})
    obtenido = {"imagenes": len(fotos_val), "positivas": sum(f["n_cajas"] > 0 for f in fotos_val),
                "cajas": sum(f["n_cajas"] for f in fotos_val),
                "ena24": sum(f["fuente"] == "ena24" for f in fotos_val),
                "inat": sum(f["fuente"] == "inat" for f in fotos_val)}
    bien_val = obtenido == ESPERADO["val"]
    decir(f"Validación: {obtenido['imagenes']} fotos (ENA24 {obtenido['ena24']}, iNaturalist {obtenido['inat']}), "
          f"{obtenido['positivas']} con oso, {obtenido['cajas']} cajas; {sin_etiqueta} sin archivo de etiquetas; "
          f"{sum(f['orientacion'] != 1 for f in fotos_val)} con orientación EXIF -> "
          f"{'coincide con el informe de preparación' if bien_val else 'NO COINCIDE: se esperaba ' + str(ESPERADO['val'])}")

    # Prueba: solo que existan y cuántas son, por el nombre; no se abre ninguna antes del control
    obt_test = {"imagenes": len(rutas_test), "ena24": sum(fuente_de(p.name) == "ena24" for p in rutas_test),
                "inat": sum(fuente_de(p.name) == "inat" for p in rutas_test)}
    bien_test = obt_test == ESPERADO["test"]
    decir(f"Prueba: {obt_test['imagenes']} fotos (ENA24 {obt_test['ena24']}, iNaturalist {obt_test['inat']}), solo "
          f"por el nombre; no se abre ninguna hasta que pase el control -> "
          f"{'coincide' if bien_test else 'NO COINCIDE: se esperaba ' + str(ESPERADO['test'])}")

    # WCS: las fotos originales de la tabla de descarga, por su file_name; tampoco se abren todavía
    if not args.wcs_tabla.is_file():
        raise SystemExit(f"No encuentro {args.wcs_tabla}.")
    with open(args.wcs_tabla, newline="", encoding="utf-8") as f:
        nombres_wcs = sorted({r["file_name"] for r in csv.DictReader(f)})
    rutas_wcs = [(n, args.wcs_imagenes / n) for n in nombres_wcs]
    faltan_wcs = [str(p) for _, p in rutas_wcs if not p.is_file()]
    bien_wcs = len(nombres_wcs) == ESPERADO["wcs"]["imagenes"] and not faltan_wcs
    decir(f"WCS: {len(nombres_wcs)} fotos en {args.wcs_tabla}; faltan en {args.wcs_imagenes}: {len(faltan_wcs)}"
          f"{' (p. ej. ' + faltan_wcs[0] + ')' if faltan_wcs else ''} -> "
          f"{'bien' if bien_wcs else 'NO COINCIDE: se esperaban ' + str(ESPERADO['wcs']['imagenes']) + ', todas en disco'}")

    # Exportación de validación hecha en GPU y mAP de referencia
    copias = buscar_gpu(args.rtdetr, run_id)
    if not copias:
        raise SystemExit(f"No encuentro {run_id}_detecciones_val.csv.gz (ni .csv) en {args.rtdetr} ni en sus "
                         f"subcarpetas. Es el archivo de la exportación en GPU (rtdetrv3_entrenar.ipynb).")
    ruta_gpu = copias[0]
    decir(f"Exportación de validación en GPU: {ruta_gpu}"
          f"{f' (hay {len(copias)} copias; se usa esta)' if len(copias) > 1 else ''}")
    if not args.map_ref.is_file():
        raise SystemExit(f"No encuentro {args.map_ref}.")
    ref = leer_map_ref(args.map_ref, run_id)
    if "global" not in ref:
        raise SystemExit(f"{args.map_ref} no tiene la fila de validación global de {run_id}.")
    nombres_val = [f["archivo"] for f in fotos_val]
    det_gpu = leer_detecciones(ruta_gpu, nombres_val)
    gt, recortadas, descartadas = gt_coco(fotos_val, cajas_val)
    m_gpu = map_coco(gt, det_gpu, fotos_val, nombres_val)
    d_prev = max(abs(m_gpu[0] - ref["global"][0]), abs(m_gpu[1] - ref["global"][1]))
    bien_previo = d_prev <= TOL_PREVIO and descartadas == 0
    decir(f"Cajas reales para pycocotools: {len(gt.dataset['annotations'])} ({recortadas} recortadas al borde, "
          f"{descartadas} descartadas)")
    decir(f"Control previo: el mAP de la exportación de GPU, calculado aquí, frente a {args.map_ref}: mAP50-95 "
          f"{m_gpu[0]:.6f} ({ref['global'][0]:.6f}), mAP50 {m_gpu[1]:.6f} ({ref['global'][1]:.6f}); "
          f"diferencia máxima {d_prev:.6f} (se acepta hasta {TOL_PREVIO}) -> {'repite' if bien_previo else 'NO REPITE'}")
    if not (bien_val and bien_test and bien_wcs and bien_previo):
        decir("NO PASAN LAS COMPROBACIONES PREVIAS. No se carga la red ni se abre ninguna foto de prueba ni de WCS.")
        return 1
    t_umbral = umbral_congelado(args.umbrales, run_id)

    # ------------------------------------------------------------------------------------------- red
    sys.path.insert(0, str(args.repo.resolve()))
    import numpy as np
    import cv2
    import paddle
    import pandas as pd
    from importlib.metadata import version
    from ppdet.core.workspace import create, load_config, merge_config
    from ppdet.data import transform as T
    from ppdet.utils.checkpoint import load_pretrain_weight, match_state_dict

    paddle.set_device("cpu")
    paddle.base.core.set_num_threads(args.hilos)
    t0 = time.time()
    cfg = load_config(str(config))
    merge_config({"num_classes": args.clases})
    if cfg.architecture != "RTDETRV3":
        raise SystemExit(f"La configuración arma {cfg.architecture}, no RTDETRV3")
    modelo = create(cfg.architecture)
    modelo.eval()
    sd_modelo, sd_archivo = modelo.state_dict(), paddle.load(str(args.pesos))
    emparejados = match_state_dict(sd_modelo, sd_archivo)
    sin_cargar = [k for k in sd_modelo if k not in emparejados]
    sobran = len(sd_archivo) - len(emparejados)
    if sin_cargar or sobran:
        raise SystemExit(f"Los pesos no corresponden a esta red: {len(sin_cargar)} pesos del modelo sin cargar "
                         f"(p. ej. {sin_cargar[:3]}) y {sobran} del archivo sin usar. ¿Otra configuración u otro --clases?")
    load_pretrain_weight(modelo, str(args.pesos.with_suffix("")))
    del sd_archivo, emparejados
    n_param = sum(int(np.prod(p.shape)) for p in modelo.parameters() if not p.stop_gradient)

    def ops_de(lector):
        return [(k, v) for t in cfg[lector]["sample_transforms"] for k, v in t.items()]

    if [k for k, _ in ops_de("TestReader")] != TRANSFORMS_ESPERADAS:
        raise SystemExit(f"El TestReader tiene {[k for k, _ in ops_de('TestReader')]}; se esperaba {TRANSFORMS_ESPERADAS}")
    if ops_de("TestReader") != ops_de("EvalReader"):
        raise SystemExit("EvalReader y TestReader no tienen las mismas operaciones: la exportación de validación salió "
                         "del EvalReader. Revisar antes de seguir.")
    ops = [getattr(T, k)(**v) for k, v in ops_de("TestReader")]
    decodificar, resto_ops = ops[0], ops[1:]

    commit = commit_del_repo(args.repo)
    parche = (args.repo / "ppdet/modeling/transformers/rtdetr_transformerv3.py").read_text(encoding="utf-8",
                                                                                           errors="replace")
    decir(f"CPU: {nombre_cpu()} | hilos de Paddle: {args.hilos}")
    decir(f"Python {platform.python_version()} | paddle {paddle.__version__} | numpy {np.__version__} | "
          f"opencv {cv2.__version__} | pandas {pd.__version__} | pycocotools {version('pycocotools')}")
    decir(f"Repositorio: {args.repo} | commit {commit}"
          f"{'' if commit == COMMIT else '  <-- ATENCIÓN: no es el commit fijado ' + COMMIT[:7]} | parche D24: "
          f"{'aplicado' if 'Parche del proyecto oso andino v2' in parche else 'no aplicado'} (no actúa al detectar)")
    decir(f"Red: RTDETRV3, {args.clases} clase(s), {n_param / 1e6:.3f} M parámetros entrenables; pesos {args.pesos} "
          f"completos, sin sobrantes ({time.time() - t0:.1f} s)")
    decir(f"Preproceso: {' > '.join(k for k, _ in ops_de('TestReader'))}, el mismo del EvalReader")

    def predecir(ruta):
        muestra = decodificar({"im_file": str(ruta)})
        h_dec, w_dec = int(muestra["h"]), int(muestra["w"])
        for op in resto_ops:
            muestra = op(muestra)
        entrada = {"image": paddle.to_tensor(muestra["image"][None]),
                   "im_shape": paddle.to_tensor(muestra["im_shape"][None]),
                   "scale_factor": paddle.to_tensor(muestra["scale_factor"][None])}
        with paddle.no_grad():
            salida = modelo(entrada)
        return salida["bbox"].numpy(), (w_dec, h_dec)

    def exportar(fotos, etiqueta, exige_tamano):
        """fotos: lista de (clave, ruta). Devuelve la tabla de detecciones y un resumen."""
        filas, tiempos, distintos, no300 = [], [], [], 0
        t_fase = time.time()
        decir(f"Exportando {etiqueta}: {len(fotos)} fotos...")
        for i, (clave, ruta) in enumerate(fotos, start=1):
            t = time.perf_counter()
            W, H, _ = tamano_visto(ruta)
            cajas, dec = predecir(ruta)
            if dec != (W, H):
                distintos.append(f"{clave}: {dec} decodificada, {(W, H)} con PIL y EXIF")
            no300 += len(cajas) != 300
            filas += a_filas(clave, cajas, W, H)
            tiempos.append(time.perf_counter() - t)
            if i % CADA == 0 or i == len(fotos):
                hecho = time.time() - t_fase
                decir(f"   {etiqueta} {i}/{len(fotos)} ({minutos(hecho)}; faltan unos {minutos(hecho / i * (len(fotos) - i))})")
        if distintos and exige_tamano:
            raise SystemExit(f"{len(distintos)} fotos de {etiqueta} con otro tamaño al decodificarlas que con PIL y la "
                             f"orientación EXIF (p. ej. {distintos[0]}). No se guarda nada: revisar antes de seguir.")
        det = a_tabla(filas)
        resumen = (f"{len(fotos)} fotos en {minutos(time.time() - t_fase)} (mediana {statistics.median(tiempos):.2f} s "
                   f"por foto); {len(det)} filas con confianza >= {CONF_MIN} en {det.archivo.nunique()} fotos; fotos "
                   f"sin 300 cajas: {no300}; con otro tamaño al decodificar: {len(distintos)}")
        return det, resumen, distintos

    # ------------------------------------------------------------------------------------------- 1. validación
    decir()
    decir("== 1. Validación y control (D27, punto 7.3) ==")
    if salidas["val"].exists() and not args.sobrescribir:
        det_cpu = leer_detecciones(salidas["val"], nombres_val)
        decir(f"Ya existe {salidas['val']}: se reutiliza y se vuelve a controlar (para rehacerla: --sobrescribir).")
    else:
        det_cpu, resumen, _ = exportar([(f["archivo"], f["ruta"]) for f in fotos_val], "validación", True)
        escribir(det_cpu, salidas["val"])
        decir(f"Validación: {resumen} -> {salidas['val']}")

    mx_gpu, mx_cpu = max_por_foto(det_gpu, nombres_val), max_por_foto(det_cpu, nombres_val)
    n_gpu, n_cpu = det_gpu.groupby("archivo").size(), det_cpu.groupby("archivo").size()
    difs = {a: abs(mx_cpu[a] - mx_gpu[a]) for a in nombres_val}
    pd.DataFrame([{"archivo": a, "fuente": fuente_de(a), "maxconf_gpu": mx_gpu[a], "maxconf_cpu": mx_cpu[a],
                   "dif": round(mx_cpu[a] - mx_gpu[a], DECIMALES), "n_gpu": int(n_gpu.get(a, 0)),
                   "n_cpu": int(n_cpu.get(a, 0))}
                  for a in nombres_val]).to_csv(salidas["control"], index=False)
    med, p99, mx = estad(list(difs.values()))
    fuera = [a for a in nombres_val if difs[a] > TOL_CONF]
    decir(f"Control 1: confianza máxima por foto, CPU frente a GPU ({len(nombres_val)} fotos): diferencia mediana "
          f"{med:.6f}, percentil 99 {p99:.6f}, máxima {mx:.6f}; por encima de 0.0001: "
          f"{sum(d > 0.0001 for d in difs.values())}; por encima de {TOL_CONF}: {len(fuera)} -> "
          f"{'repite' if not fuera else 'NO REPITE'}")
    for a in sorted(fuera, key=lambda a: -difs[a])[:10]:
        decir(f"      {a}: GPU {mx_gpu[a]:.6f}, CPU {mx_cpu[a]:.6f}")
    m_cpu = map_coco(gt, det_cpu, fotos_val, nombres_val)
    d1, d2 = m_cpu[0] - ref["global"][0], m_cpu[1] - ref["global"][1]
    bien_map = abs(d1) <= TOL_MAP and abs(d2) <= TOL_MAP
    decir(f"Control 2: mAP global de pycocotools, CPU frente a {args.map_ref}: mAP50-95 {m_cpu[0]:.4f} "
          f"({ref['global'][0]:.4f}, {d1:+.5f}), mAP50 {m_cpu[1]:.4f} ({ref['global'][1]:.4f}, {d2:+.5f}); se acepta "
          f"hasta {TOL_MAP} -> {'repite' if bien_map else 'NO REPITE'}")
    for part in ("ena24", "inat"):
        if part in ref:
            nom = [f["archivo"] for f in fotos_val if f["fuente"] == part]
            m = map_coco(gt, det_cpu, fotos_val, nom)
            decir(f"   (informativo) {part}: mAP50-95 {m[0]:.4f} ({ref[part][0]:.4f}), mAP50 {m[1]:.4f} ({ref[part][1]:.4f})")
    decir(f"   (informativo) filas con confianza >= {CONF_MIN}: GPU {len(det_gpu)}, CPU {len(det_cpu)}")
    if t_umbral is not None:
        # Como umbral_imagenes.csv: redondeo de pandas y numpy a 4 decimales. En un empate (por ejemplo 0.82875)
        # da otra cifra que el round de Python: comprobado con 4 fotos de E6b.
        cambian = [a for a in nombres_val
                   if (np.round(mx_gpu[a], 4) >= t_umbral) != (np.round(mx_cpu[a], 4) >= t_umbral)]
        cerca = min(abs(mx_cpu[a] - t_umbral) for a in nombres_val)
        decir(f"   (informativo) con el umbral congelado {t_umbral:.4f}: fotos de validación que cambiarían de decisión "
              f"entre GPU y CPU: {len(cambian)}{' ' + str(cambian[:5]) if cambian else ''}; la confianza máxima más "
              f"cercana al umbral queda a {cerca:.4f}")
    decir(f"Detalle por foto: {salidas['control']}")
    if fuera or not bien_map:
        decir("NO PASA EL CONTROL DE VALIDACIÓN. No se abre prueba ni WCS (D27, punto 8: exportar este modelo en Kaggle "
              "con el mismo camino que validación).")
        return 1
    decir("El control pasa.")
    if args.solo_control:
        decir("Se pidió solo el control: no se abre prueba ni WCS.")
        return 0

    # ------------------------------------------------------------------------------------------- 2. prueba
    decir()
    decir("== 2. Prueba (solo se escriben las detecciones; ninguna métrica) ==")
    nombres_test = [p.name for p in rutas_test]
    if salidas["test"].exists() and not args.sobrescribir:
        det = leer_detecciones(salidas["test"], nombres_test)
        decir(f"Ya existe {salidas['test']} ({len(det)} filas, {det.archivo.nunique()} fotos): se reutiliza "
              f"(para rehacerla: --sobrescribir).")
    else:
        det, resumen, _ = exportar([(p.name, p) for p in rutas_test], "prueba", True)
        escribir(det, salidas["test"])
        decir(f"Prueba: {resumen} -> {salidas['test']}")

    # ------------------------------------------------------------------------------------------- 3. WCS
    decir()
    decir("== 3. WCS (solo se escriben las detecciones; las 462 fotos originales, por su file_name) ==")
    if salidas["wcs"].exists() and not args.sobrescribir:
        det = leer_detecciones(salidas["wcs"], nombres_wcs)
        decir(f"Ya existe {salidas['wcs']} ({len(det)} filas, {det.archivo.nunique()} fotos): se reutiliza "
              f"(para rehacerla: --sobrescribir).")
    else:
        det, resumen, distintos = exportar(rutas_wcs, "WCS", False)
        escribir(det, salidas["wcs"])
        decir(f"WCS: {resumen} -> {salidas['wcs']}")
        for d in distintos[:5]:
            decir(f"   AVISO, otro tamaño al decodificar (las cajas se normalizaron con el de PIL y EXIF): {d}")

    decir()
    decir(f"Terminado en {minutos(time.time() - t_inicio)}. Archivo para subir a Kaggle (rtdetrv3deteccionoso, versión "
          f"nueva): {salidas['test']}")
    return 0


if __name__ == "__main__":
    main()
