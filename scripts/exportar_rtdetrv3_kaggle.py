#!/usr/bin/env python3
"""
exportar_rtdetrv3_kaggle.py

Plan B de la ficha D27 (punto 8): exporta en Kaggle, con GPU, las detecciones de un modelo de RT-DETRv3 sobre
validación (control), prueba y las fotos de oso andino de WCS, por el mismo camino que la exportación de validación
de rtdetrv3_entrenar.ipynb (sección 7): tools/eval.py de PaddleDetection con el .pdparams del mejor modelo, una sola
GPU, el EvalReader de la configuración oficial (lotes de 16, 640 x 640 sin conservar la proporción) y la misma
conversión de bbox.json. Se decidió el 20 de noviembre, cuando la exportación en el equipo local no pasó el control
7.3 de D27 (nota del 20 de noviembre en D27).

Lo escribe y lo corre el cuaderno rtdetrv3_exportar.ipynb, con el Python del entorno de Paddle, un modelo por
ejecución: primero E6 y, solo si E6 pasa, E6b (D27, punto 9.2).

    /tmp/venv_paddle/bin/python exportar_rtdetrv3_kaggle.py --modelo e6_rtdetrv3r18_s0 --repo /tmp/RT-DETRv3

Orden:
  0. Comprobaciones previas, sin abrir ninguna foto de prueba ni de WCS. Busca bajo --entrada, por su nombre: el
     dataset (images/val, labels/val, images/test), la exportación de validación hecha en GPU
     (<RUN_ID>_detecciones_val.csv[.gz], de rtdetrv3deteccionoso), <RUN_ID>_best.pdparams, map_comun.csv
     (eval_p33), wcs_descarga.csv y las 462 fotos de WCS, sueltas o dentro de un zip (las del zip se extraen a
     --temporal). Comprueba los conteos de validación, de prueba (solo por el nombre) y de WCS; que el mAP de la
     exportación de GPU, calculado aquí, repita map_comun.csv (0.0005); y que el .pdparams encaje exacto en la red
     (ni falta ni sobra ningún peso).
  1. Validación y control (D27, punto 7.3). JSON COCO con las etiquetas (la función yolo_a_coco del cuaderno de
     entrenamiento, que da el mismo archivo y el mismo orden de fotos que entonces), tools/eval.py y la conversión
     de la sección 7. Tiene que repetir la exportación de GPU:
       - la confianza máxima de cada una de las 598 fotos, con 0.001 o menos;
       - el mAP50-95 y el mAP50 globales de pycocotools, con 0.002 o menos frente a map_comun.csv.
     Si no los repite, termina con código 1 sin abrir prueba ni WCS.
  2. Prueba: JSON solo de imágenes (sin la clave "annotations", así que PaddleDetection no lee ninguna etiqueta:
     ppdet/data/source/coco.py, líneas 110 a 113 y 142) y tools/eval.py con --save_prediction_only (la métrica COCO
     guarda bbox.json y no calcula el mAP: ppdet/metrics/metrics.py, COCOMetric.accumulate). Comprueba en el registro
     que no se calculó ninguna métrica. Escribe <RUN_ID>_detecciones_test.csv.gz y solo cuenta fotos y filas.
  3. WCS: lo mismo con las 462 fotos originales. La clave de cada foto es su ruta en LILA (file_name, por ejemplo
     animals/0472/1927.jpg), como en exportar_rtdetrv3.py. Escribe <RUN_ID>_detecciones_wcs.csv.gz.

Salidas en --salida (/kaggle/working):
  <RUN_ID>_detecciones_val_kaggle.csv.gz   validación exportada aquí; solo sirve para el control
  <RUN_ID>_control_val_kaggle.csv          por foto de validación: confianza máxima de la exportación original y de
                                           esta, y la diferencia
  <RUN_ID>_detecciones_test.csv.gz         prueba: se sube a rtdetrv3deteccionoso, en una versión nueva (D27, 9.3)
  <RUN_ID>_detecciones_wcs.csv.gz          WCS: lo lee el script de WCS en el equipo local
  <RUN_ID>_eval_val.log, _eval_test.log, _eval_wcs.log   la salida completa de tools/eval.py
  <RUN_ID>_exportacion_kaggle.txt          lo mismo que se imprime

Versión 1 (20 nov 2026). Probado en Linux con Python 3.12.13, PaddlePaddle 3.3.0 para CPU y las 67 versiones de
requisitos_rtdetrv3.txt, con fotos sintéticas (una con orientación EXIF 6), pesos aleatorios y una "exportación de
GPU" hecha con la sección 7 del cuaderno de entrenamiento; en CPU, con --cpu. No probado en GPU.
"""

import argparse
import contextlib
import csv
import hashlib
import io
import json
import os
import platform
import re
import statistics
import subprocess
import sys
import time
import zipfile
from pathlib import Path

os.environ["MPLBACKEND"] = "Agg"  # ppdet importa matplotlib, y el MPLBACKEND que fija Kaggle no lo reconoce

# ---------------------------------------------------------------------------------------------------------------
# Fijado en la ficha D27 (18 nov 2026), antes de tocar prueba. No se cambia.
# ---------------------------------------------------------------------------------------------------------------
TOL_CONF = 0.001     # punto 7.3: confianza máxima de cada foto de validación, frente a la exportación de GPU original
TOL_MAP = 0.002      # punto 7.3: mAP50-95 y mAP50 globales de validación, frente a eval_p33/map_comun.csv
# ---------------------------------------------------------------------------------------------------------------
TOL_PREVIO = 0.0005  # control previo: el mAP de la exportación original, calculado aquí, repite map_comun.csv
CONF_MIN = 0.001     # como la exportación de validación (rtdetrv3_entrenar.ipynb, sección 7)
DECIMALES = 6
COMMIT = "349e7d99a5065e7b684118912e6a74178d4f4625"
CONFIG_OFICIAL = "rtdetrv3_r18vd_6x_coco.yml"
GIRA = {5, 6, 7, 8}  # orientaciones EXIF con las que OpenCV gira la foto e intercambia ancho y alto
ESPERADO = {         # informe de preparación (validación y prueba) y revisión de WCS (2 oct)
    "val": {"imagenes": 598, "positivas": 326, "cajas": 351, "ena24": 338, "inat": 260},
    "test": {"imagenes": 578, "ena24": 318, "inat": 260},
    "wcs": {"imagenes": 462},
}
COLUMNAS = ["archivo", "conf", "x1", "y1", "x2", "y2"]
PATRON_LILA = re.compile(r"^animals/\d+/[^/]+\.jpg$")

REGISTRO = None      # <RUN_ID>_exportacion_kaggle.txt: cada línea se añade en cuanto se imprime


def decir(texto=""):
    print(texto, flush=True)
    if REGISTRO is not None:
        with open(REGISTRO, "a", encoding="utf-8") as f:
            f.write(f"{texto}\n")


def silencio():
    """pycocotools imprime mucho; se descarta lo que escribe en pantalla."""
    return contextlib.redirect_stdout(io.StringIO())


def minutos(s):
    return f"{s / 60:.1f} min"


def md5(ruta):
    h = hashlib.md5()
    with open(ruta, "rb") as f:
        for bloque in iter(lambda: f.read(1 << 20), b""):
            h.update(bloque)
    return h.hexdigest()


# ---------------------------------------------------------------------------------------------------------------
# Fotos, etiquetas y JSON COCO
# ---------------------------------------------------------------------------------------------------------------
def tamano_visto(ruta):
    """Ancho, alto y orientación EXIF, como la leen PaddleDetection (cv2.imdecode) y Ultralytics (giro aplicado)."""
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
    """Cajas YOLO (cx, cy, w, h normalizadas) -> esquinas (x1, y1, x2, y2). Como el cuaderno de evaluación."""
    import numpy as np
    if not ruta_txt.exists():
        return np.zeros((0, 4))
    filas = [l.split() for l in ruta_txt.read_text(encoding="utf-8").splitlines() if l.strip()]
    if not filas:
        return np.zeros((0, 4))
    a = np.array([[float(v) for v in f[1:5]] for f in filas])
    return np.stack([a[:, 0] - a[:, 2] / 2, a[:, 1] - a[:, 3] / 2,
                     a[:, 0] + a[:, 2] / 2, a[:, 1] + a[:, 3] / 2], axis=1)


def yolo_a_coco(dir_imagenes, dir_etiquetas, salida_json, nombre_clase="oso"):
    """Etiquetas YOLO de una clase -> JSON COCO. Entran todas las imágenes; las negativas, sin anotaciones.
    Copia de la función de rtdetrv3_entrenar.ipynb (sección 3), con la que se hizo la exportación de validación."""
    from PIL import Image
    imagenes, anotaciones = [], []
    n_pos = n_neg = n_recortadas = n_descartadas = n_exif = 0
    for img_id, ruta in enumerate(sorted(Path(dir_imagenes).glob("*.jpg")), start=1):
        with Image.open(ruta) as im:
            W, H = im.size                      # solo lee la cabecera
            orient = im.getexif().get(0x0112, 1)
        if orient in GIRA:                      # PaddleDetection (cv2.imdecode) y Ultralytics (cv2.imread) aplican el giro
            W, H = H, W
        n_exif += orient != 1
        imagenes.append({"id": img_id, "file_name": ruta.name, "width": W, "height": H})
        txt = Path(dir_etiquetas) / (ruta.stem + ".txt")
        filas = [l.split() for l in txt.read_text().splitlines() if l.strip()] if txt.exists() else []
        cajas_img = 0
        for f in filas:
            cx, cy, w, h = (float(v) for v in f[1:5])
            x1, y1, x2, y2 = (cx - w / 2) * W, (cy - h / 2) * H, (cx + w / 2) * W, (cy + h / 2) * H
            r = (max(0.0, x1), max(0.0, y1), min(float(W), x2), min(float(H), y2))
            n_recortadas += r != (x1, y1, x2, y2)
            x1, y1, x2, y2 = r
            if x2 - x1 <= 0 or y2 - y1 <= 0:
                n_descartadas += 1
                continue
            anotaciones.append({"id": len(anotaciones) + 1, "image_id": img_id, "category_id": 1,
                                "bbox": [x1, y1, x2 - x1, y2 - y1], "area": (x2 - x1) * (y2 - y1), "iscrowd": 0})
            cajas_img += 1
        n_pos += cajas_img > 0
        n_neg += cajas_img == 0
    Path(salida_json).parent.mkdir(parents=True, exist_ok=True)
    Path(salida_json).write_text(json.dumps({"images": imagenes, "annotations": anotaciones,
                                             "categories": [{"id": 1, "name": nombre_clase}]}))
    return {"imagenes": len(imagenes), "con_oso": n_pos, "sin_oso": n_neg, "cajas": len(anotaciones),
            "cajas_recortadas_al_borde": n_recortadas, "cajas_descartadas": n_descartadas,
            "con_orientacion_exif": n_exif}


def json_solo_imagenes(fotos, salida_json, nombre_clase="oso"):
    """fotos: lista de (file_name relativo a image_dir, ruta). JSON COCO sin la clave "annotations": PaddleDetection
    carga solo las imágenes (load_image_only) y no hay ninguna etiqueta que leer. Mismo ancho y alto que yolo_a_coco."""
    imagenes, n_exif = [], 0
    for img_id, (nombre, ruta) in enumerate(fotos, start=1):
        W, H, orient = tamano_visto(ruta)
        n_exif += orient != 1
        imagenes.append({"id": img_id, "file_name": nombre, "width": W, "height": H})
    Path(salida_json).parent.mkdir(parents=True, exist_ok=True)
    Path(salida_json).write_text(json.dumps({"images": imagenes, "categories": [{"id": 1, "name": nombre_clase}]}))
    return len(imagenes), n_exif


def escribir_config(repo, nombre, dataset_dir, image_dir, anno_path):
    """Configuración de evaluación: la oficial de RT-DETRv3-R18 con una clase y el EvalDataset del conjunto. Del
    archivo del cuaderno de entrenamiento solo cambia el EvalDataset y faltan las claves que tools/eval.py no usa
    (TrainDataset, TrainReader, LearningRate, epoch, pretrain_weights y TestDataset)."""
    cfg = Path(repo) / "configs" / "rtdetrv3" / nombre
    cfg.write_text(f"""# RT-DETRv3-R18 para la detección de oso: exportación de la evaluación final (D27). Hereda la receta oficial.
_BASE_: [
  '{CONFIG_OFICIAL}',
]

num_classes: 1
metric: COCO

EvalDataset:
  name: COCODataSet
  dataset_dir: {dataset_dir}
  image_dir: {image_dir}
  anno_path: {anno_path}
  allow_empty: true
""")
    return cfg


# ---------------------------------------------------------------------------------------------------------------
# PaddleDetection y conversión
# ---------------------------------------------------------------------------------------------------------------
def evaluar(args, cfg, pesos, dir_salida, log, solo_predicciones):
    """tools/eval.py, como la sección 7 del cuaderno de entrenamiento. Devuelve el texto de su registro."""
    cmd = [sys.executable, str(args.repo / "tools" / "eval.py"), "-c", str(cfg), "--output_eval", str(dir_salida)]
    if solo_predicciones:
        cmd.append("--save_prediction_only")
    cmd += ["-o", f"weights={pesos.with_suffix('')}"]
    if args.cpu:
        cmd.append("use_gpu=false")
    env = {**os.environ, "MPLBACKEND": "Agg"}
    if not args.cpu:
        env["CUDA_VISIBLE_DEVICES"] = args.gpu
    dir_salida.parent.mkdir(parents=True, exist_ok=True)
    t = time.time()
    with open(log, "w", encoding="utf-8", errors="replace") as f:
        r = subprocess.run(cmd, stdout=f, stderr=subprocess.STDOUT, env=env)
    texto = Path(log).read_text(encoding="utf-8", errors="replace")
    if r.returncode != 0:
        cola = "\n".join(texto.splitlines()[-25:])
        raise SystemExit(f"tools/eval.py terminó con código {r.returncode}. Final de {log}:\n{cola}")
    if not (dir_salida / "bbox.json").is_file():
        raise SystemExit(f"tools/eval.py no dejó {dir_salida / 'bbox.json'}. Revisar {log}.")
    pesos_mal = [l for l in texto.splitlines() if "is not used in the model" in l or "is unmatched with" in l]
    if pesos_mal:
        raise SystemExit(f"PaddleDetection avisa de pesos que no cargó: {pesos_mal[0][:300]}")
    if solo_predicciones:
        if "do not evaluate the mAP" not in texto:
            raise SystemExit(f"El registro no dice que se saltó el mAP ({log}). No se sigue.")
        if "Average Precision" in texto or "Average Recall" in texto:
            raise SystemExit(f"El registro tiene métricas COCO, y no debería ({log}). No se sigue.")
    return texto, time.time() - t


def avisos_de_tamano(texto):
    """Avisos de Decode (ppdet/data/transform/operators.py) de fotos que OpenCV decodificó con otro tamaño que el del
    JSON, sin repetir: PaddleDetection puede decodificar la misma foto más de una vez y repetir el aviso."""
    vistos = []
    for l in texto.splitlines():
        if "The actual image height" in l or "The actual image width" in l:
            aviso = l[l.find("The actual image"):].strip()
            if aviso not in vistos:
                vistos.append(aviso)
    return vistos


def convertir(ruta_bbox, ruta_json):
    """bbox.json de la evaluación -> filas (archivo, conf, x1, y1, x2, y2). Es la sección 7 de rtdetrv3_entrenar.ipynb:
    cajas recortadas al borde, normalizadas con el ancho y el alto del JSON, confianza >= 0.001 y 6 decimales."""
    import pandas as pd
    g = json.loads(Path(ruta_json).read_text())
    info = {im["id"]: (im["file_name"], im["width"], im["height"]) for im in g["images"]}
    filas, por_foto = [], {}
    for d in json.loads(Path(ruta_bbox).read_text()):
        nombre, W, H = info[d["image_id"]]
        x, y, w, h = d["bbox"]
        filas.append((nombre, d["score"], max(0.0, x) / W, max(0.0, y) / H, min(W, x + w) / W, min(H, y + h) / H))
        por_foto[nombre] = por_foto.get(nombre, 0) + 1
    det = pd.DataFrame(filas, columns=COLUMNAS)
    det = det[det.conf >= CONF_MIN]
    det = det.round(DECIMALES).reset_index(drop=True)
    no300 = sum(n != 300 for n in por_foto.values()) + (len(info) - len(por_foto))
    return det, len(por_foto), len(info), no300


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


# ---------------------------------------------------------------------------------------------------------------
# mAP (mismas funciones que evaluar_umbral_yolo26.ipynb, comprobar_cajas_por_foto.py y exportar_rtdetrv3.py)
# ---------------------------------------------------------------------------------------------------------------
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


def max_por_foto(det, nombres):
    m = det.groupby("archivo").conf.max()
    return {a: float(m.get(a, 0.0)) for a in nombres}


def estad(valores):
    v = sorted(valores)
    if not v:
        return float("nan"), float("nan"), float("nan")
    p99 = statistics.quantiles(v, n=100, method="inclusive")[98] if len(v) > 1 else v[0]
    return statistics.median(v), p99, v[-1]


# ---------------------------------------------------------------------------------------------------------------
# Entradas de Kaggle, buscadas por su nombre
# ---------------------------------------------------------------------------------------------------------------
def buscar(entrada, nombre):
    return sorted(p for p in entrada.rglob(nombre) if p.is_file())


def buscar_dataset(entrada):
    """La carpeta del dataset: la que tiene images/val, images/test y labels/val."""
    hallados = sorted({p.parent for p in entrada.rglob("images")
                       if p.is_dir() and (p / "val").is_dir() and (p / "test").is_dir()
                       and (p.parent / "labels" / "val").is_dir()})
    if len(hallados) != 1:
        raise SystemExit(f"Se esperaba un solo dataset con images/val, images/test y labels/val bajo {entrada}; "
                         f"hay {len(hallados)}: {[str(h) for h in hallados]}. ¿Está adjunto deteccionoso?")
    return hallados[0]


def unico_por_contenido(rutas, que):
    """Si hay varias copias de un archivo, tienen que ser idénticas; se usa la primera."""
    if not rutas:
        return None
    sumas = {md5(r) for r in rutas}
    if len(sumas) > 1:
        raise SystemExit(f"Hay {len(rutas)} copias distintas de {que}: {[str(r) for r in rutas]}. Adjuntar solo una.")
    return rutas[0]


def leer_map_ref(ruta, run_id):
    """{particion: (mAP50-95, mAP50)} de validación para run_id, de un map_comun.csv del cuaderno."""
    ref = {}
    with open(ruta, newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if r["run_id"] == run_id and r["conjunto"] == "val":
                ref[r["particion"]] = (float(r["mAP50_95_coco"]), float(r["mAP50_coco"]))
    return ref


def umbral_congelado(rutas, run_id):
    valores = set()
    for ruta in rutas:
        with open(ruta, newline="", encoding="utf-8") as f:
            for r in csv.DictReader(f):
                if r["run_id"] == run_id and r.get("umbral_B", "").strip():
                    valores.add(float(r["umbral_B"]))
    if len(valores) > 1:
        raise SystemExit(f"Las copias de umbrales_congelados.csv no coinciden para {run_id}: {sorted(valores)}")
    return valores.pop() if valores else None


def ubicar_wcs(entrada, nombres, destino_zip):
    """Ruta de cada foto de WCS (clave: file_name de LILA). Primero, fotos sueltas cuya ruta termine en el file_name;
    las que falten, de los zip con carpetas animals/ (se extraen a destino_zip). No se abre ninguna imagen."""
    buscados = set(nombres)
    hallados = {}
    for p in entrada.rglob("*.jpg"):
        clave = "/".join(p.parts[-3:])
        if clave in buscados:
            hallados.setdefault(clave, []).append(p)
    distintos = [k for k, v in hallados.items() if len({q.stat().st_size for q in v}) > 1]
    if distintos:
        raise SystemExit(f"Hay copias de distinto tamaño de {len(distintos)} fotos de WCS, p. ej. {distintos[0]}.")
    ubic = {k: v[0] for k, v in hallados.items()}
    origen = {k: "suelta" for k in ubic}
    faltan = buscados - set(ubic)
    if faltan:
        for z in sorted(entrada.rglob("*.zip")):
            with zipfile.ZipFile(z) as zf:
                for miembro in zf.namelist():
                    clave = "/".join(miembro.replace("\\", "/").split("/")[-3:])
                    if clave in faltan:
                        salida = destino_zip / clave
                        salida.parent.mkdir(parents=True, exist_ok=True)
                        with zf.open(miembro) as fuente, open(salida, "wb") as f:
                            f.write(fuente.read())
                        ubic[clave], origen[clave] = salida, z.name
                        faltan.discard(clave)
    return ubic, origen


def comprobar_pesos(repo, pesos):
    """Que el .pdparams encaje exacto en la red de una clase, como exportar_rtdetrv3.py antes de cargarla."""
    sys.path.insert(0, str(repo.resolve()))
    import numpy as np
    import paddle
    from ppdet.core.workspace import create, load_config, merge_config
    from ppdet.utils.checkpoint import match_state_dict
    paddle.set_device("cpu")
    cfg = load_config(str(repo / "configs" / "rtdetrv3" / CONFIG_OFICIAL))
    merge_config({"num_classes": 1})
    if cfg.architecture != "RTDETRV3":
        raise SystemExit(f"La configuración arma {cfg.architecture}, no RTDETRV3")
    modelo = create(cfg.architecture)
    sd_modelo, sd_archivo = modelo.state_dict(), paddle.load(str(pesos))
    emparejados = match_state_dict(sd_modelo, sd_archivo)
    sin_cargar = [k for k in sd_modelo if k not in emparejados]
    sobran = len(sd_archivo) - len(emparejados)
    n_param = sum(int(np.prod(p.shape)) for p in modelo.parameters() if not p.stop_gradient)
    return sin_cargar, sobran, n_param, paddle.__version__


def commit_del_repo(repo):
    try:
        r = subprocess.run(["git", "-C", str(repo), "rev-parse", "HEAD"], capture_output=True, text=True, timeout=30)
        if r.returncode == 0:
            return r.stdout.strip()
    except (OSError, subprocess.SubprocessError):
        pass
    return "no determinado"


def gpu_visible(args):
    if args.cpu:
        return "CPU (--cpu: solo para probar el script)"
    try:
        r = subprocess.run(["nvidia-smi", "--query-gpu=index,name,driver_version", "--format=csv,noheader"],
                           capture_output=True, text=True, timeout=60)
        lineas = [l.strip() for l in r.stdout.splitlines() if l.strip()]
        return f"GPU {args.gpu} de: " + " | ".join(lineas) if lineas else "nvidia-smi no devolvió nada"
    except (OSError, subprocess.SubprocessError):
        return "sin nvidia-smi"


# ---------------------------------------------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(description="Exporta las detecciones de RT-DETRv3 en Kaggle: validación (control), "
                                             "prueba y WCS (plan B de D27).")
    ap.add_argument("--modelo", required=True, help="RUN_ID, por ejemplo e6_rtdetrv3r18_s0")
    ap.add_argument("--repo", required=True, type=Path, help="carpeta del repositorio clxia12/RT-DETRv3 (con el parche)")
    ap.add_argument("--entrada", type=Path, default=Path("/kaggle/input"))
    ap.add_argument("--salida", type=Path, default=Path("/kaggle/working"))
    ap.add_argument("--temporal", type=Path, default=Path("/tmp/exportar_rtdetrv3"))
    ap.add_argument("--gpu", default="0", help="GPU que usa tools/eval.py (CUDA_VISIBLE_DEVICES); una sola, como la "
                                               "exportación de validación")
    ap.add_argument("--cpu", action="store_true", help="solo para probar el script en una CPU (pasa use_gpu=false a "
                                                       "tools/eval.py). En Kaggle no se usa")
    args = ap.parse_args()
    with contextlib.suppress(Exception):
        sys.stdout.reconfigure(errors="replace")
    args.salida.mkdir(parents=True, exist_ok=True)
    global REGISTRO
    REGISTRO = args.salida / f"{args.modelo}_exportacion_kaggle.txt"
    try:
        codigo = ejecutar(args, args.modelo)
    except SystemExit as e:               # los errores con mensaje también quedan en el registro
        if e.code not in (None, 0, 1):
            decir(f"ERROR: {e.code}")
            codigo = 1
        else:
            codigo = e.code or 0
    decir()
    sys.exit(codigo)


def ejecutar(args, run_id):
    import numpy as np
    import pandas as pd
    t_inicio = time.time()
    tmp = args.temporal / run_id
    salidas = {"val": args.salida / f"{run_id}_detecciones_val_kaggle.csv.gz",
               "control": args.salida / f"{run_id}_control_val_kaggle.csv",
               "test": args.salida / f"{run_id}_detecciones_test.csv.gz",
               "wcs": args.salida / f"{run_id}_detecciones_wcs.csv.gz"}
    for p in salidas.values():            # una ejecución por sesión: no se reutiliza nada de otra
        if p.exists():
            raise SystemExit(f"Ya existe {p}. Este script se corre una vez por sesión de Kaggle; no se sobrescribe.")
    decir("=" * 100)
    decir(f"exportar_rtdetrv3_kaggle.py versión 1 | {run_id} | {time.strftime('%Y-%m-%d %H:%M:%S')}")
    decir(f"Dispositivo de tools/eval.py: {gpu_visible(args)}")

    # ------------------------------------------------------------------------------------------- 0. comprobaciones
    decir("== 0. Comprobaciones previas (no se abre ninguna foto de prueba ni de WCS) ==")
    if not (args.repo / "configs" / "rtdetrv3" / CONFIG_OFICIAL).is_file():
        raise SystemExit(f"No encuentro la configuración oficial en {args.repo}. ¿--repo apunta al repositorio?")
    dataset = buscar_dataset(args.entrada)
    decir(f"Dataset: {dataset}")

    # Validación: se abre todo (tamaño, orientación EXIF y etiquetas), como la sección 3 del cuaderno de evaluación
    rutas_val = sorted((dataset / "images" / "val").glob("*.jpg"))
    fotos_val, cajas_val = [], {}
    for ruta in rutas_val:
        W, H, orient = tamano_visto(ruta)
        cajas_val[ruta.name] = leer_cajas(dataset / "labels" / "val" / (ruta.stem + ".txt"))
        fotos_val.append({"archivo": ruta.name, "fuente": fuente_de(ruta.name), "ancho": W, "alto": H,
                          "orientacion": orient, "n_cajas": len(cajas_val[ruta.name])})
    obtenido = {"imagenes": len(fotos_val), "positivas": sum(f["n_cajas"] > 0 for f in fotos_val),
                "cajas": sum(f["n_cajas"] for f in fotos_val),
                "ena24": sum(f["fuente"] == "ena24" for f in fotos_val),
                "inat": sum(f["fuente"] == "inat" for f in fotos_val)}
    bien_val = obtenido == ESPERADO["val"]
    decir(f"Validación: {obtenido['imagenes']} fotos (ENA24 {obtenido['ena24']}, iNaturalist {obtenido['inat']}), "
          f"{obtenido['positivas']} con oso, {obtenido['cajas']} cajas; "
          f"{sum(f['orientacion'] != 1 for f in fotos_val)} con orientación EXIF -> "
          f"{'coincide con el informe de preparación' if bien_val else 'NO COINCIDE: se esperaba ' + str(ESPERADO['val'])}")

    # Prueba: solo los nombres; no se abre ninguna foto hasta que pase el control, y nunca se miran sus etiquetas
    rutas_test = sorted((dataset / "images" / "test").glob("*.jpg"))
    obt_test = {"imagenes": len(rutas_test), "ena24": sum(fuente_de(p.name) == "ena24" for p in rutas_test),
                "inat": sum(fuente_de(p.name) == "inat" for p in rutas_test)}
    bien_test = obt_test == ESPERADO["test"]
    decir(f"Prueba: {obt_test['imagenes']} fotos (ENA24 {obt_test['ena24']}, iNaturalist {obt_test['inat']}), solo por "
          f"el nombre -> {'coincide' if bien_test else 'NO COINCIDE: se esperaba ' + str(ESPERADO['test'])}")

    # WCS: los file_name de wcs_descarga.csv y dónde está cada foto (sueltas o en un zip); tampoco se abre ninguna
    tablas = buscar(args.entrada, "wcs_descarga.csv")
    if not tablas:
        raise SystemExit(f"No encuentro wcs_descarga.csv bajo {args.entrada}. ¿Está adjunto el dataset rtdetrv3exportar?")
    conjuntos = []
    for t in tablas:
        with open(t, newline="", encoding="utf-8") as f:
            conjuntos.append(sorted({r["file_name"] for r in csv.DictReader(f)}))
    if any(c != conjuntos[0] for c in conjuntos):
        raise SystemExit(f"Las copias de wcs_descarga.csv no tienen las mismas fotos: {[str(t) for t in tablas]}")
    nombres_wcs = conjuntos[0]
    raros = [n for n in nombres_wcs if not PATRON_LILA.match(n)]
    ubic_wcs, origen_wcs = ubicar_wcs(args.entrada, nombres_wcs, tmp / "wcs_zip")
    faltan_wcs = [n for n in nombres_wcs if n not in ubic_wcs]
    de_zip = sum(o != "suelta" for o in origen_wcs.values())
    bien_wcs = len(nombres_wcs) == ESPERADO["wcs"]["imagenes"] and not faltan_wcs and not raros
    decir(f"WCS: {len(nombres_wcs)} fotos en {tablas[0]}; encontradas {len(ubic_wcs)} ({len(ubic_wcs) - de_zip} "
          f"sueltas, {de_zip} extraídas de {sorted({o for o in origen_wcs.values() if o != 'suelta'})}); faltan "
          f"{len(faltan_wcs)}{' (p. ej. ' + faltan_wcs[0] + ')' if faltan_wcs else ''}"
          f"{'; nombres con otro formato: ' + str(raros[:3]) if raros else ''} -> "
          f"{'bien' if bien_wcs else 'NO COINCIDE: se esperaban ' + str(ESPERADO['wcs']['imagenes']) + ', todas'}")

    # Exportación de validación original (GPU), pesos, mAP de referencia y umbral congelado
    copias = buscar(args.entrada, f"{run_id}_detecciones_val.csv.gz") + buscar(args.entrada, f"{run_id}_detecciones_val.csv")
    if not copias:
        raise SystemExit(f"No encuentro {run_id}_detecciones_val.csv(.gz) bajo {args.entrada}. ¿Está adjunto "
                         f"rtdetrv3deteccionoso?")
    nombres_val = [f["archivo"] for f in fotos_val]
    dets = [leer_detecciones(c, nombres_val) for c in copias]
    if any(not d.equals(dets[0]) for d in dets[1:]):
        raise SystemExit(f"Hay copias distintas de la exportación de validación: {[str(c) for c in copias]}")
    det_gpu = dets[0]
    decir(f"Exportación de validación original (GPU): {copias[0]}"
          f"{f' (y {len(copias) - 1} copia(s) idéntica(s))' if len(copias) > 1 else ''}")
    pesos = unico_por_contenido(buscar(args.entrada, f"{run_id}_best.pdparams"), f"{run_id}_best.pdparams")
    if pesos is None:
        raise SystemExit(f"No encuentro {run_id}_best.pdparams bajo {args.entrada}. ¿Está adjunto rtdetrv3exportar?")
    decir(f"Pesos: {pesos} ({pesos.stat().st_size / 1e6:.1f} MB, md5 {md5(pesos)})")
    refs = {}
    for r in buscar(args.entrada, "map_comun.csv"):
        ref = leer_map_ref(r, run_id)
        if "global" in ref:
            refs[str(r)] = ref
    if not refs:
        raise SystemExit(f"No encuentro un map_comun.csv con la validación global de {run_id} bajo {args.entrada}.")
    ref = next(iter(refs.values()))
    if any(v != ref for v in refs.values()):
        raise SystemExit(f"Los map_comun.csv adjuntos no dan el mismo mAP de validación para {run_id}: {list(refs)}")
    decir(f"mAP de referencia: {next(iter(refs))}{f' (y {len(refs) - 1} copia(s) iguales)' if len(refs) > 1 else ''}")
    t_umbral = umbral_congelado(buscar(args.entrada, "umbrales_congelados.csv"), run_id)
    mejor = buscar(args.entrada, f"{run_id}_best.json")
    map_paddle = json.loads(mejor[0].read_text()).get("mAP50_95_paddle") if mejor else None

    gt, recortadas, descartadas = gt_coco(fotos_val, cajas_val)
    m_gpu = map_coco(gt, det_gpu, fotos_val, nombres_val)
    d_prev = max(abs(m_gpu[0] - ref["global"][0]), abs(m_gpu[1] - ref["global"][1]))
    bien_previo = d_prev <= TOL_PREVIO and descartadas == 0
    decir(f"Cajas reales para pycocotools: {len(gt.dataset['annotations'])} ({recortadas} recortadas al borde, "
          f"{descartadas} descartadas)")
    decir(f"Control previo: el mAP de la exportación original, calculado aquí, frente a map_comun.csv: mAP50-95 "
          f"{m_gpu[0]:.6f} ({ref['global'][0]:.6f}), mAP50 {m_gpu[1]:.6f} ({ref['global'][1]:.6f}); diferencia "
          f"máxima {d_prev:.6f} (se acepta hasta {TOL_PREVIO}) -> {'repite' if bien_previo else 'NO REPITE'}")
    if not (bien_val and bien_test and bien_wcs and bien_previo):
        decir("NO PASAN LAS COMPROBACIONES PREVIAS. No se evalúa nada y no se abre ninguna foto de prueba ni de WCS.")
        return 1

    sin_cargar, sobran, n_param, version_paddle = comprobar_pesos(args.repo, pesos)
    if sin_cargar or sobran:
        decir(f"Los pesos no corresponden a la red de una clase: {len(sin_cargar)} pesos del modelo sin cargar (p. ej. "
              f"{sin_cargar[:3]}) y {sobran} del archivo sin usar. No se evalúa nada.")
        return 1
    commit = commit_del_repo(args.repo)
    parche = (args.repo / "ppdet/modeling/transformers/rtdetr_transformerv3.py").read_text(encoding="utf-8",
                                                                                           errors="replace")
    decir(f"Red: RTDETRV3, 1 clase, {n_param / 1e6:.3f} M parámetros entrenables; el archivo de pesos encaja exacto")
    decir(f"Python {platform.python_version()} | paddle {version_paddle} | numpy {np.__version__} | pandas "
          f"{pd.__version__} | repositorio {args.repo}, commit {commit}"
          f"{'' if commit == COMMIT else '  <-- ATENCIÓN: no es el commit fijado ' + COMMIT[:7]} | parche D24: "
          f"{'aplicado' if 'Parche del proyecto oso andino v2' in parche else 'no aplicado'} (no actúa al detectar)")

    # ------------------------------------------------------------------------------------------- 1. validación
    decir()
    decir("== 1. Validación y control (D27, punto 7.3) ==")
    json_val = tmp / "coco" / "val.json"
    res = yolo_a_coco(dataset / "images" / "val", dataset / "labels" / "val", json_val)
    decir(f"JSON de validación (yolo_a_coco del cuaderno de entrenamiento): {res}")
    cfg_val = escribir_config(args.repo, "rtdetrv3_r18vd_oso_export_val.yml", dataset, "images/val", json_val)
    texto, seg = evaluar(args, cfg_val, pesos, tmp / "eval_val", args.salida / f"{run_id}_eval_val.log", False)
    ap_paddle = re.findall(r"Average Precision\s+\(AP\) @\[ IoU=0\.50:0\.95 \| area=\s*all \| maxDets=100 \] = "
                           r"([-\d.]+)", texto)
    det_val, n_fotos, n_json, no300 = convertir(tmp / "eval_val" / "bbox.json", json_val)
    escribir(det_val, salidas["val"])
    decir(f"tools/eval.py sobre validación: {seg:.0f} s; {n_fotos} de {n_json} fotos en bbox.json; fotos sin 300 "
          f"cajas: {no300}; {len(det_val)} filas con confianza >= {CONF_MIN} -> {salidas['val'].name}")
    decir(f"   (informativo) mAP50-95 que imprime PaddleDetection: {ap_paddle[-1] if ap_paddle else 'no encontrado'}"
          f"{'' if map_paddle is None else f' (en el entrenamiento, {map_paddle:.4f})'}")
    tam = avisos_de_tamano(texto)
    if tam:
        decir(f"{len(tam)} aviso(s) distinto(s) de fotos de validación con otro tamaño al decodificar que en el JSON "
              f"(p. ej. {tam[0][:160]}). No se sigue.")
        return 1

    mx_gpu, mx_val = max_por_foto(det_gpu, nombres_val), max_por_foto(det_val, nombres_val)
    n_gpu, n_val = det_gpu.groupby("archivo").size(), det_val.groupby("archivo").size()
    difs = {a: abs(mx_val[a] - mx_gpu[a]) for a in nombres_val}
    pd.DataFrame([{"archivo": a, "fuente": fuente_de(a), "maxconf_original": mx_gpu[a], "maxconf_kaggle": mx_val[a],
                   "dif": round(mx_val[a] - mx_gpu[a], DECIMALES), "n_original": int(n_gpu.get(a, 0)),
                   "n_kaggle": int(n_val.get(a, 0))}
                  for a in nombres_val]).to_csv(salidas["control"], index=False)
    med, p99, mx = estad(list(difs.values()))
    fuera = [a for a in nombres_val if difs[a] > TOL_CONF]
    decir(f"Control 1: confianza máxima por foto, esta exportación frente a la original ({len(nombres_val)} fotos): "
          f"diferencia mediana {med:.6f}, percentil 99 {p99:.6f}, máxima {mx:.6f}; por encima de 0.0001: "
          f"{sum(d > 0.0001 for d in difs.values())}; por encima de {TOL_CONF}: {len(fuera)} -> "
          f"{'repite' if not fuera else 'NO REPITE'}")
    for a in sorted(fuera, key=lambda a: -difs[a])[:10]:
        decir(f"      {a}: original {mx_gpu[a]:.6f}, Kaggle {mx_val[a]:.6f}")
    m_val = map_coco(gt, det_val, fotos_val, nombres_val)
    d1, d2 = m_val[0] - ref["global"][0], m_val[1] - ref["global"][1]
    bien_map = abs(d1) <= TOL_MAP and abs(d2) <= TOL_MAP
    decir(f"Control 2: mAP global de pycocotools frente a map_comun.csv: mAP50-95 {m_val[0]:.4f} "
          f"({ref['global'][0]:.4f}, {d1:+.5f}), mAP50 {m_val[1]:.4f} ({ref['global'][1]:.4f}, {d2:+.5f}); se acepta "
          f"hasta {TOL_MAP} -> {'repite' if bien_map else 'NO REPITE'}")
    for part in ("ena24", "inat"):
        if part in ref:
            nom = [f["archivo"] for f in fotos_val if f["fuente"] == part]
            m = map_coco(gt, det_val, fotos_val, nom)
            decir(f"   (informativo) {part}: mAP50-95 {m[0]:.4f} ({ref[part][0]:.4f}), mAP50 {m[1]:.4f} ({ref[part][1]:.4f})")
    decir(f"   (informativo) filas con confianza >= {CONF_MIN}: original {len(det_gpu)}, Kaggle {len(det_val)}")
    if t_umbral is not None:
        # Como umbral_imagenes.csv: redondeo de pandas y numpy a 4 decimales (en un empate, como 0.82875, el round de
        # Python da otra cifra)
        cambian = [a for a in nombres_val
                   if (np.round(mx_gpu[a], 4) >= t_umbral) != (np.round(mx_val[a], 4) >= t_umbral)]
        cerca = min(abs(mx_val[a] - t_umbral) for a in nombres_val)
        decir(f"   (informativo) con el umbral congelado {t_umbral:.4f}: fotos de validación que cambiarían de decisión: "
              f"{len(cambian)}{' ' + str(cambian[:5]) if cambian else ''}; la confianza máxima más cercana al umbral "
              f"queda a {cerca:.4f}")
    decir(f"Detalle por foto: {salidas['control'].name}")
    if fuera or not bien_map:
        decir("NO PASA EL CONTROL DE VALIDACIÓN. No se abre prueba ni WCS (D27, punto 8: no se lee prueba hasta "
              "explicarlo).")
        return 1
    decir("El control pasa.")

    # ------------------------------------------------------------------------------------------- 2. prueba
    decir()
    decir("== 2. Prueba (solo se escriben las detecciones; ninguna métrica) ==")
    json_test = tmp / "coco" / "test_solo_imagenes.json"
    n, n_exif = json_solo_imagenes([(p.name, p) for p in rutas_test], json_test)
    cfg_test = escribir_config(args.repo, "rtdetrv3_r18vd_oso_export_test.yml", dataset, "images/test", json_test)
    texto, seg = evaluar(args, cfg_test, pesos, tmp / "eval_test", args.salida / f"{run_id}_eval_test.log", True)
    tam = avisos_de_tamano(texto)
    if tam:
        raise SystemExit(f"{len(tam)} aviso(s) distinto(s) de fotos de prueba con otro tamaño al decodificar que en "
                         f"el JSON (p. ej. {tam[0][:160]}). No se guarda nada: revisar antes de seguir.")
    det, n_fotos, n_json, no300 = convertir(tmp / "eval_test" / "bbox.json", json_test)
    if n_fotos != n_json or n_json != len(rutas_test):
        raise SystemExit(f"bbox.json de prueba tiene {n_fotos} fotos de {n_json} del JSON ({len(rutas_test)} en disco). "
                         f"No se guarda nada.")
    escribir(det, salidas["test"])
    decir(f"Prueba: {n_json} fotos ({n_exif} con orientación EXIF) en {seg:.0f} s; fotos sin 300 cajas: {no300}; "
          f"{len(det)} filas con confianza >= {CONF_MIN} en {det.archivo.nunique()} fotos -> {salidas['test'].name}")

    # ------------------------------------------------------------------------------------------- 3. WCS
    decir()
    decir("== 3. WCS (solo se escriben las detecciones; las 462 fotos originales, por su file_name) ==")
    raiz_wcs = tmp / "wcs"
    for nombre in nombres_wcs:                     # un solo árbol animals/<carpeta>/<foto>.jpg, con enlaces
        enlace = raiz_wcs / nombre
        enlace.parent.mkdir(parents=True, exist_ok=True)
        if enlace.is_symlink() or enlace.exists():
            enlace.unlink()
        enlace.symlink_to(Path(ubic_wcs[nombre]).resolve())
    json_wcs = tmp / "coco" / "wcs_solo_imagenes.json"
    n, n_exif = json_solo_imagenes([(nm, raiz_wcs / nm) for nm in nombres_wcs], json_wcs)
    cfg_wcs = escribir_config(args.repo, "rtdetrv3_r18vd_oso_export_wcs.yml", tmp, "wcs", json_wcs)
    texto, seg = evaluar(args, cfg_wcs, pesos, tmp / "eval_wcs", args.salida / f"{run_id}_eval_wcs.log", True)
    det, n_fotos, n_json, no300 = convertir(tmp / "eval_wcs" / "bbox.json", json_wcs)
    if n_fotos != n_json or n_json != len(nombres_wcs):
        raise SystemExit(f"bbox.json de WCS tiene {n_fotos} fotos de {n_json} del JSON. No se guarda nada.")
    escribir(det, salidas["wcs"])
    decir(f"WCS: {n_json} fotos ({n_exif} con orientación EXIF) en {seg:.0f} s; fotos sin 300 cajas: {no300}; "
          f"{len(det)} filas con confianza >= {CONF_MIN} en {det.archivo.nunique()} fotos -> {salidas['wcs'].name}")
    for aviso in avisos_de_tamano(texto)[:5]:      # como exportar_rtdetrv3.py: en WCS solo se avisa
        decir(f"   AVISO, otro tamaño al decodificar (las cajas se normalizaron con el del JSON): {aviso[:160]}")

    decir()
    decir(f"Terminado en {minutos(time.time() - t_inicio)}. Para subir a rtdetrv3deteccionoso (versión nueva): "
          f"{salidas['test'].name}. Para el equipo local: {salidas['wcs'].name}, {salidas['control'].name} y "
          f"{REGISTRO.name}.")
    return 0


if __name__ == "__main__":
    main()
