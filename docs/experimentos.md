# Registro de experimentos. Fase de modelado, iteración 1 (dataset proxy)

Este documento tiene dos partes. La primera es el diseño de pruebas, escrito el 16 de septiembre de 2026 antes de entrenar nada, y no se modifica después salvo para añadir bloques de revisión con fecha. La segunda es el registro de corridas, una entrada por entrenamiento, que se va llenando.

---

## Parte 1. Diseño de pruebas

### 1.1 Datos

- Dataset proxy v1: 3832 imágenes, 2207 cajas, una clase (`oso`). División registrada imagen por imagen en `docs/preparacion_datos/division.csv` (semilla 42, agrupamiento por Hamming con umbral 12, decisión D13).
- Reparto: entrenamiento 2656, validación 598 (338 ENA24 + 260 iNaturalist), prueba 578 (318 ENA24 + 260 iNaturalist).
- Particiones por fuente para la evaluación separada (D15): listas de rutas en la raíz de `data/processed` (`val_inat.txt`, `val_ena24.txt`, `test_inat.txt`, `test_ena24.txt`) y un yaml por lista en `data/processed/particiones/`. Generadas con `scripts/particiones_por_fuente.py`. Verificado el 15 de septiembre que Ultralytics 8.4.138 lee las listas y encuentra las etiquetas (validación de prueba sobre `test_inat`: 260 imágenes, 190 cajas, cero descartes).
- El 15 de septiembre se reescribieron como JPEG 35 imágenes de iNaturalist que tenían extensión `.jpg` pero estaban codificadas como GIF animado (14) o PNG (21). Ultralytics descarta los GIF al escanear el dataset, sin detener el entrenamiento, así que sin la corrección habría entrenado con 14 imágenes menos de las declaradas. Inventario en `docs/preparacion_datos/formatos_no_jpeg.txt`. Las cifras del dataset no cambian.
- Archivo comprimido para Kaggle: `data/dataset_proxy_v1.zip`, 1.59 GB, 7682 entradas, con `images/`, `labels/`, `dataset.yaml`, `particiones/` y las cuatro listas en la raíz.

### 1.2 Entorno

- Entrenamiento: Kaggle, GPU del plan gratuito. GPU concreta, versión de Python y de PyTorch: anotar en la primera corrida.
- Ultralytics fijado en **8.4.138**, la versión instalada en el equipo local (`pip install ultralytics==8.4.138` en el cuaderno). Motivo: los valores por defecto de los argumentos cambian entre versiones y todo lo que sigue se apoya en ellos.
- Latencia en CPU: se mide en el equipo local (AMD Ryzen 5 3600, sin GPU, Python 3.14.2, torch 2.12.1+cpu), no en Kaggle, porque el escenario de uso es un computador sin GPU.

> **Revisión 2026-09-16, tras E0.** Entorno real de Kaggle: Tesla T4 (el cuaderno ofrece dos, se usa una con `device=0`), Python 3.12.13, torch 2.10.0+cu128, Ultralytics 8.4.138. La ruta del dataset en el cuaderno es `/kaggle/input/datasets/josemartinvallejos/deteccionoso`. `/kaggle/input` es de solo lectura, así que Ultralytics no puede guardar la caché de etiquetas y lo avisa en cada corrida; no afecta. Kaggle trae instalado el paquete `albumentations`, ver revisión de 1.4.

> **Revisión 2026-10-02.** Se añade como línea base el modelo COCO sin entrenar (`coco_n_sinentrenar`, pesos `yolo26n.pt`, solo la clase `bear` con `classes=[21]`). No se entrena: se evalúa con el mismo cuaderno y la misma regla de umbral que los demás modelos.

> **Revisión 2026-10-05.** Desde el 3 de octubre la imagen de Kaggle es otra: Python 3.13.15, torch 2.11.0+cu128, numpy 2.1.3 y controlador con CUDA 13.0. Todo lo que se corra con Ultralytics desde ahora usará esa imagen, y todavía no se ha comprobado que Ultralytics 8.4.138 dé lo mismo en ella: E1 y E1b como control en cada evaluación lo dirán. RT-DETRv3 corre con PaddlePaddle 3.3.0 en un entorno virtual aparte, con Python 3.12.13 (sección de RT-DETRv3 en la parte 2). Para medir RT-DETRv3 en CPU hará falta otro Python en el equipo local, porque PaddlePaddle no tiene versión para Python 3.14.

> **Revisión 2026-10-07.** La evaluación de E7 corrió en la imagen nueva de Kaggle (Python 3.13.15, torch 2.11.0+cu128, numpy 2.1.3, pandas 2.3.3 y pycocotools 2.0.11) y repitió al cuarto decimal las cifras de septiembre (E1, E1b, E4 y E4b) y del 6 de octubre (también E6 y E6b): la imagen nueva no cambia la evaluación. Para el entrenamiento no hay comparación, porque E7 corrió en la imagen de septiembre. RT-DETRv3 se midió en la CPU local con Python 3.12.9, PaddlePaddle 3.3.0 para CPU y las mismas 67 versiones que en Kaggle (parte 2, "Velocidad de RT-DETRv3 en CPU").

> **Revisión 2026-11-15.** El cuaderno de evaluación versión 4 se corrió en Kaggle el 15 de noviembre con los siete modelos de la evaluación de E7 y repitió exactamente su mAP común (35 cifras) y los controles de septiembre y de PaddleDetection. El entorno de esa corrida no se anotó (está en la celda 1 de la versión de Kaggle). La comprobación de la pregunta 33 corrió en el equipo local con el Python de `venv_paddle` (3.12.9), numpy 1.26.4 y pycocotools 2.0.11.

### 1.3 Protocolo común a todas las corridas de YOLO26

Valores tomados de `ultralytics/cfg/default.yaml` de la versión 8.4.138, comprobados el 16 de septiembre. Solo se listan los que condicionan la comparación. Todo lo que no aparece aquí queda en su valor por defecto.

| Argumento | Valor | Comentario |
|---|---|---|
| `epochs` | 100 | Mismo número para todos los modelos, como pide el protocolo de comparación justa |
| `patience` | 100 | Igual a `epochs`, así no hay parada temprana y todas las corridas entrenan lo mismo |
| `imgsz` | 640 | Resolución base del protocolo. El experimento a 800 o 960 px es opcional y se registra aparte |
| `batch` | 16 | Por defecto. Si la GPU de Kaggle no lo soporta con el modelo m, se anota el valor usado |
| `seed` / `deterministic` | 0 / True | Reproducibilidad |
| `pretrained` | pesos COCO (`yolo26n.pt`, `yolo26s.pt`, `yolo26m.pt`) | Transfer learning desde COCO y no desde ImageNet como dice el anteproyecto |
| `optimizer` / `lr0` / `lrf` | auto / 0.01 / 0.01 | Por defecto. Con `auto`, Ultralytics elige el optimizador según el número de iteraciones. Anotar cuál eligió en cada corrida, lo imprime al inicio |
| `warmup_epochs` | 3.0 | Por defecto |
| `close_mosaic` | 10 | Mosaic se apaga en las últimas 10 épocas |
| `amp` | True | Precisión mixta |

> **Revisión 2026-09-16, tras E0.** Con `optimizer=auto` Ultralytics ignora `lr0` y `momentum` y elige el optimizador según las iteraciones nominales, `ceil(n_train / nbs) × epochs` con `nbs=64` (regla en `ultralytics/engine/trainer.py`, versión 8.4.138): AdamW con `lr=0.002 × 5 / (4 + nc)` si son 10000 o menos, MuSGD con lr 0.01 si son más. Para este dataset son 42 × 100 = 4200, así que **todas las corridas de 100 épocas usan AdamW con lr 0.002 y momentum 0.9**, lo mismo que E0. Se añade `cache="ram"` al protocolo: guarda las imágenes reescaladas en memoria (2.2 GB para train) y no altera el resultado, aunque Ultralytics avisa de que puede hacer el entrenamiento no determinista. En lugar de perseguir un determinismo que en GPU no está garantizado ni con `deterministic=True`, se mide el ruido entre corridas con una repetición de la línea base con otra semilla (E1b). Ultralytics usa 2 procesos de carga de datos en la configuración T4 x2 de Kaggle (4 CPU repartidas entre 2 GPU), lo que probablemente limita la velocidad del modelo nano; queda anotado por si conviene probar la configuración P100 (1 GPU, 4 procesos) para los tamaños mayores.

> **Revisión 2026-10-05.** Tres datos de Ultralytics 8.4.138, verificados en el código, que importan para comparar con RT-DETRv3:
> - Con `batch=16`, Ultralytics acumula los gradientes de 4 lotes y actualiza los pesos cada 64 fotos (`nbs=64`; `engine/trainer.py`, línea 302).
> - La mejor época (`best.pt`) se elige solo por mAP50-95: `fitness` le da peso 1 y 0 a las demás métricas (`utils/metrics.py`). Es el mismo criterio con que PaddleDetection elige `best_model`.
> - Con 200 épocas, `optimizer=auto` seguiría eligiendo AdamW con lr 0.002 (42 × 200 = 8400 iteraciones nominales, por debajo de 10 000). Con 239 épocas o más pasaría a MuSGD.


> **Revisión 2026-10-06.** Para E7 (200 épocas, regla de D25) se añade `patience=EPOCHS` (versión 3 de `entrenar_yolo26.ipynb`). Hasta ahora `patience=100` era igual a `epochs`. Con 200 épocas, Ultralytics 8.4.138 cortaría el entrenamiento tras 100 épocas sin mejora (`utils/torch_utils.py`, `EarlyStopping`). Con 100 épocas el cambio no altera nada.


### 1.4 Aumento de datos

El anteproyecto compromete rotaciones, ajustes de brillo y saturación y Mosaic. Correspondencia con los argumentos de Ultralytics 8.4.138 y valores usados:

| Técnica | Argumento | Por defecto | En este trabajo | Comentario |
|---|---|---|---|---|
| Brillo | `hsv_v` | 0.4 | 0.4 | Variación de hasta ±40 % en el canal de valor |
| Saturación | `hsv_s` | 0.7 | 0.7 | Hasta ±70 % |
| Tono | `hsv_h` | 0.015 | 0.015 | No lo nombra el anteproyecto, viene activo |
| Mosaic | `mosaic` | 1.0 | 1.0 | Cuatro imágenes en una, apagado en las últimas 10 épocas |
| Rotación | `degrees` | 0.0 | **0 frente a 10, ablación** | Ver abajo |
| Volteo horizontal | `fliplr` | 0.5 | 0.5 | No lo nombra el anteproyecto, viene activo |
| Escala | `scale` | 0.5 | 0.5 | De 0.5× a 1.5× |
| Traslación | `translate` | 0.1 | 0.1 | |
| Volteo vertical, cizalla, perspectiva, MixUp, CutMix | `flipud`, `shear`, `perspective`, `mixup`, `cutmix` | 0 | 0 | Un oso no aparece boca abajo. MixUp y CutMix no están prometidos y con una sola clase aportan poco |

Sobre la rotación. Ultralytics implementa la rotación en `RandomPerspective.apply_bboxes` (`ultralytics/data/augment.py`): rota las cuatro esquinas de cada caja y toma como nueva etiqueta la envolvente alineada a los ejes, que es siempre más grande que el animal. Para una caja apaisada 3:2 el área crece ×1.19 a 5°, ×1.37 a 10° y ×1.54 a 15°. Es ruido de etiqueta sistemático y penaliza justamente mAP50-95, el criterio principal del trabajo. Por eso la librería la trae en cero. A favor de una rotación pequeña está que las cámaras trampa se sujetan a troncos y no siempre quedan niveladas, aunque no tengo una fuente que cuantifique esa inclinación. La decisión (registro de decisiones, 16 de septiembre) es no fijarla a ciegas: se entrena YOLO26n dos veces, con `degrees=0` y con `degrees=10`, todo lo demás igual, y se compara sobre validación global y por fuente. Si 10° mejora, se adopta para s y m. Si no, se descarta y queda como resultado reportado.

El sobremuestreo de la clase rara que menciona el marco teórico (1.3.3) no se aplica: hay una sola clase y el 53 % de las imágenes son positivas.

> **Revisión 2026-09-16, tras E0.** En Kaggle está instalado `albumentations`, y cuando Ultralytics lo detecta añade cuatro transformaciones al pipeline de entrenamiento: `Blur`, `MedianBlur`, `ToGray` y `CLAHE`, cada una con probabilidad 0.01 (lo imprime al inicio como `albumentations: ...`). En el equipo local no ocurre porque el paquete no está instalado. Se conservan, porque su efecto es marginal y quitarlas exigiría desinstalar el paquete en cada sesión, pero forman parte del protocolo y se declaran. Versión de `albumentations` en Kaggle: 2.0.8.

> **Revisión 2026-10-05.** RT-DETRv3 usa el aumento de datos de su receta oficial (`configs/rtdetrv3/_base_/rtdetr_reader.yml`), no el de Ultralytics: cambios de color con probabilidad 0.8, expansión del lienzo, recorte aleatorio con probabilidad 0.8, volteo horizontal y una escala por lote elegida al azar entre 480 y 800 px, sin conservar la proporción. No usa Mosaic ni rotación. Se deja como viene, porque cambiarlo sería modificar el método (D23), y la diferencia se declara.

### 1.5 Corridas planificadas

| ID | Modelo | `degrees` | Épocas | Propósito | Estado |
|---|---|---|---|---|---|
| E0 | YOLO26n | 0 | 10 a 20 | Verificar el pipeline de punta a punta en Kaggle: lectura de etiquetas, entrenamiento, validación, guardado de pesos. Las métricas no cuentan. Da el tiempo real por época para planificar la cuota | Hecho |
| E1 | YOLO26n | 0 | 100 | Línea base, candidato de despliegue en CPU | Hecho |
| E1b | YOLO26n | 0 | 100 | Repetición de E1 con `seed=1` para medir el ruido entre corridas; da la escala contra la que se lee la ablación | Hecho |
| E2 | YOLO26n | 10 | 100 | Ablación de rotación contra E1 | Hecho |
| E3 | YOLO26s | según E1/E2 | 100 | Punto intermedio velocidad/precisión | Hecho |
| E4 | YOLO26m | según E1/E2 | 100 | Emparejado en parámetros con RT-DETRv3-R18 (~20 M) para la comparación justa | Hecho |
| E3b | YOLO26s | 0 | 100 | Repetición de E3 con `seed=1` | Hecho |
| E4b | YOLO26m | 0 | 100 | Repetición de E4 con `seed=1` | Hecho |
| E5 | mejor de E1..E4 | según E1/E2 | 100 | Opcional: `imgsz` 800 o 960 por los osos pequeños de ENA24 | Solo si sobran horas |

Orden de ejecución: E0, E1, E2, E3, E4, E5. Estimación previa de GPU (sin fuente, se corrige con E0): n alrededor de 1 a 1.5 h por corrida, s de 2 a 3 h, m de 4 a 6 h.

RT-DETRv3 tiene su propio apartado en el plan (2.3, límite de dos días, D9) y se registra aquí como E6 en adelante cuando llegue.

> **Revisión 2026-09-16, tras E0.** Tiempo medido: YOLO26n tarda 31.7 s por época en T4 con validación incluida, unos 55 minutos por corrida de 100 épocas. Para s y m sigue sin haber medida; estimación corregida, 1.5 y 3 horas. Orden de ejecución: E1, E2 y E1b pueden correr en paralelo; E3 y E4 después, con el `degrees` que resulte.

> **Revisión 2026-10-01.** E5 (resolución de 800 o 960 px) se descarta sin correrse (D20): el análisis de errores sobre validación mostró que casi ningún oso perdido es pequeño (ver "Análisis de errores sobre validación" en la parte 2). Se añaden tres corridas que no estaban en el plan, para la ablación por fuente (pregunta 22), con el protocolo 1.3 sin más cambio que los datos de entrenamiento: A1 y A1b (nano solo con ENA24, semillas 0 y 1) y A2 (nano solo con iNaturalist, semilla 0). Nombres: `a<N>[b]_<tamaño>_<fuente>_s<semilla>`.

> **Revisión 2026-10-05.** RT-DETRv3-R18 se registra como E6 (semilla 0) y E6b (semilla 1), con una corrida corta de verificación, E6v. No sigue el protocolo 1.3: usa la receta oficial de RT-DETRv3 con los cambios de D23. Lo común con YOLO26 son los datos y la división, los pesos de partida COCO, las 100 épocas, la mejor época por mAP50-95 de validación y la evaluación. Su apartado en el plan es el 2.2, no el 2.3 que dice el párrafo de esta sección que empieza "RT-DETRv3 tiene su propio apartado". Detalle en la parte 2.

> **Revisión 2026-10-06.** Se añade E7 (`e7_m_deg0_s0`): YOLO26m con 200 épocas y semilla 0, como corrida adicional, porque se cumplió la regla de D25. El protocolo principal sigue siendo de 100 épocas. Una segunda semilla (E7b) solo se entrena si E7 queda a menos de 0.03 de la media de RT-DETRv3 (ficha D25).

> **Revisión 2026-10-07.** E7 se evaluó y queda 0.081 por debajo de RT-DETRv3 en mAP50-95 global de pycocotools, más del límite de 0.03, así que E7b no se entrena (ficha D25). E7 queda con una sola semilla.

### 1.6 Evaluación

- Selección de modelo y de umbrales: solo sobre validación. El conjunto de prueba se usa una vez por modelo final, al terminar. Ninguna decisión de configuración se toma mirando prueba.
- Cada modelo se valida tres veces sobre prueba (global con `dataset.yaml`, ENA24 con `dataset_test_ena24.yaml`, iNaturalist con `dataset_test_inat.yaml`) y las mismas tres sobre validación. Métricas de Ultralytics con los umbrales por defecto de `val`, confirmados en la salida de E0: `conf=0.001` implícito para el cálculo de mAP e `iou=0.7`.
- Recall a nivel de imagen (D15): proporción de imágenes con oso en las que el modelo pone al menos una detección por encima del umbral de operación, y proporción de negativos con alguna detección (falsas alarmas). El umbral de operación se elige sobre validación. Requiere un script propio a partir de las predicciones, pendiente de escribir.
- Además: número de parámetros, tiempo de inferencia por imagen en CPU local, y ruta de los pesos.
- Las métricas de la iteración 1 son preliminares (D1). El resultado principal es el de ENA24 (D15). Limitación declarada: la misma cámara de ENA24 aparece en entrenamiento y prueba con el mismo fondo, así que no se mide generalización a cámaras nuevas (D13).

> **Revisión 2026-10-05.** RT-DETRv3 no se valida con Ultralytics. Sus detecciones de validación se exportan desde PaddleDetection y el cuaderno de evaluación las procesa igual que las de YOLO26: mismo emparejamiento, misma regla B y mismas particiones. Para comparar el mAP entre arquitecturas se usa el que calcule el cuaderno con el mismo código para todos los modelos (pregunta 32). El de cada librería queda como control.

> **Revisión 2026-10-06.** El mAP que se compara entre arquitecturas lo calcula pycocotools 2.0.11 con sus parámetros estándar (D26), en el cuaderno de evaluación versión 3. El cálculo propio del cuaderno (el emparejamiento en 10 umbrales de IoU y `compute_ap`) y las cifras de Ultralytics y de PaddleDetection quedan como control.

> **Revisión 2026-10-07.** RT-DETRv3 produce 300 cajas por foto y YOLO26 unas 2. Antes de la evaluación final se comprueba si la ventaja de RT-DETRv3 en mAP50-95 depende de eso, recalculando el mAP con las k cajas de mayor confianza por foto (pregunta 33; lectura fijada en la ficha D26).

> **Revisión 2026-11-15.** La comprobación de las cajas por foto (pregunta 33) se hizo: con k = 3, RT-DETRv3 sigue 0.080 por encima de YOLO26m en mAP50-95 global, así que la comparación de arquitecturas se reporta con el mAP estándar de pycocotools (detalle al final de la parte 2). Desde la versión 4, el cuaderno guarda además todas las detecciones de los modelos de Ultralytics desde 0.001 (`detecciones_completas.csv.gz`). `umbral_detecciones.csv.gz` sigue guardando solo las de confianza ≥ 0.01, y con él no se puede repetir el mAP del cuaderno.

> **Revisión 2026-11-18.** La evaluación final sobre prueba la fija la ficha D27, que entró en git con el commit `95f5d13` antes de tocar prueba. Fija 13 modelos con los umbrales B de validación congelados en `docs/modelado/eval_final/umbrales_congelados.csv`, las metas y su lectura, los márgenes, los controles y la evaluación externa con WCS. Si algo de esta sección contradice a D27, manda D27. En particular, ya no se valida con Ultralytics sobre prueba (sustituye al segundo punto de esta sección): las métricas de prueba salen del cuaderno de evaluación y de `calcular_umbral.py` versión 3, igual que las de validación, y el mAP es el de pycocotools (D26).

> **Revisión 2026-11-20.** La exportación local de RT-DETRv3 no pasó con E6 su control de validación (D27, punto 7.3), así que, por el punto 8 de D27, las detecciones de RT-DETRv3 sobre prueba y WCS se exportan en Kaggle, por el mismo camino que la validación y con el mismo control (detalle al final de la parte 2).

### 1.7 Qué se anota por corrida

Fecha, ID, modelo y pesos de partida, argumentos que difieren del protocolo, versión de Ultralytics y GPU, optimizador elegido por `auto`, tiempo total y por época, época del mejor `best.pt` según Ultralytics, métricas sobre validación (global y por fuente), ruta de los pesos y del `results.csv`, y cualquier aviso que imprimiera el entrenamiento. Las métricas sobre prueba se añaden solo al cerrar el modelo.

---

## Parte 2. Registro de corridas

### E0. Verificación del pipeline
 
- Fecha: 2026-09-16.
- Entorno: Kaggle, Tesla T4 (una de dos), Python 3.12.13, torch 2.10.0+cu128, Ultralytics 8.4.138. Cuaderno `notebooks/e0_verificacion_yolo26n.ipynb`.
- Argumentos: `model=yolo26n.pt epochs=10 imgsz=640 batch=16 seed=0 deterministic=True cache=ram device=0`. Resto por defecto.
- Optimizador elegido por `auto`: AdamW, lr 0.002, momentum 0.9.
- Escaneo de etiquetas: train 2656 imágenes, 1274 fondos, 0 corruptas. val 598 imágenes, 272 fondos, 0 corruptas. Particiones: val_ena24 338 imágenes y 162 cajas, val_inat 260 imágenes y 189 cajas, ambas sin descartes.
- Tiempo: 31.7 s por época con validación; 6.9 minutos en total contando descarga de pesos, comprobación de AMP y caché.
- Avisos: caché de etiquetas no escribible en `/kaggle/input` (esperado); `cache='ram'` puede ser no determinista (ver revisión de 1.3); Albumentations activo (ver revisión de 1.4); un `UserWarning` de `ray` sobre `get_trial_id`, ajeno al entrenamiento.
- Resultado: funciona de punta a punta. Métricas sobre validación con `best.pt` (época 10), solo como comprobación del mecanismo, no como resultado:

  | Partición | P | R | mAP50 | mAP50-95 |
  |---|---|---|---|---|
  | Global (598) | 0.872 | 0.835 | 0.910 | 0.694 |
  | ENA24 (338) | 0.884 | 0.891 | 0.938 | 0.716 |
  | iNaturalist (260) | 0.863 | 0.798 | 0.886 | 0.681 |
 
- Observación: ENA24 sale por encima de iNaturalist, al contrario de lo que se anticipó en D15. Hipótesis a revisar con los modelos completos: el fondo fijo compartido entre train y val por la misma cámara de ENA24 (limitación declarada en D13).
- Pesos: `e0_yolo26n_best.pt` descargado del cuaderno, no se conserva en el repositorio. `results.csv` guardado como `docs/modelado/e0_results.csv` (por decidir si se versiona).

### E1. YOLO26n, línea base (`degrees=0`, `seed=0`)
 
- Fecha: 2026-09-17. Cuaderno `notebooks/entrenar_yolo26.ipynb`, celda 0 con `RUN_ID=e1_n_deg0_s0`.
- Entorno: Kaggle, Tesla T4, Ultralytics 8.4.138, Albumentations activo (Blur, MedianBlur, ToGray, CLAHE, p=0.01). Optimizador elegido por `auto`: AdamW, lr 0.002, momentum 0.9.
- Argumentos: protocolo 1.3 con `degrees=0`, `seed=0`, `cache=ram`. 100 épocas completas.
- Tiempo: 30.0 s por época, 50.1 min de entrenamiento, 52.3 min la celda.
- Mejor época: 99 (mAP50-95 val 0.7586). Última época: 0.7565.
- Validación con `best.pt`:
| Partición | P | R | mAP50 | mAP50-95 |
|---|---|---|---|---|
| Global (598) | 0.923 | 0.903 | 0.932 | 0.759 |
| ENA24 (338) | 0.939 | 0.951 | 0.955 | 0.786 |
| iNaturalist (260) | 0.916 | 0.866 | 0.908 | 0.732 |
 
- Curvas (`docs/modelado/curvas_nano_ablacion.png`): la pérdida de caja en validación baja hasta el final (mínimo en la época 99) y mAP50-95 sigue subiendo en las últimas 20 épocas (+0.006). La pérdida de clase en validación toca mínimo en la época 88 y sube levemente después (+0.015 en las últimas 20), sin que mAP se resienta. No hay señal de sobreajuste en la localización; hay una señal leve en la clasificación al final, absorbida por la selección de `best.pt`.
- Archivos: `docs/modelado/e1_n_deg0_s0_results.csv`, `e1_n_deg0_s0_args.yaml`. Pesos `e1_n_deg0_s0_best.pt` (5.4 MB) fuera del repositorio.
### E1b. YOLO26n, repetición de la línea base (`degrees=0`, `seed=1`)
 
- Fecha: 2026-09-17. `RUN_ID=e1b_n_deg0_s1`. Mismo entorno, optimizador y argumentos que E1 salvo `seed=1`.
- Tiempo: 29.2 s por época, 48.7 min de entrenamiento.
- Mejor época: 95 (mAP50-95 val 0.7565). Última época: 0.7498.
- Validación con `best.pt`:

| Partición | P | R | mAP50 | mAP50-95 |
|---|---|---|---|---|
| Global (598) | 0.912 | 0.890 | 0.929 | 0.758 |
| ENA24 (338) | 0.909 | 0.923 | 0.933 | 0.762 |
| iNaturalist (260) | 0.945 | 0.852 | 0.922 | 0.758 |
 
- Curvas: prácticamente superpuestas a las de E1 en pérdida de caja y mAP. La pérdida de clase en validación sube algo más al final (+0.06 en las últimas 20 épocas, mínimo en la 79).
- **Ruido entre corridas (E1 contra E1b)**: 0.001 en mAP50-95 global y 0.003 en mAP50 global. Por fuente, 0.024 en ENA24 y 0.026 en iNaturalist, en direcciones opuestas. Con dos corridas es una estimación gruesa, pero fija una regla de lectura: en las particiones por fuente (260 a 338 imágenes) las diferencias por debajo de 0.03 de mAP50-95 no se interpretan como efecto; en la validación global sí se puede resolver menos.
- Archivos: `docs/modelado/e1b_n_deg0_s1_results.csv`, `e1b_n_deg0_s1_args.yaml`.
### E2. YOLO26n, rotación (`degrees=10`, `seed=0`)
 
- Fecha: 2026-09-17. `RUN_ID=e2_n_deg10_s0`. Mismo entorno, optimizador y argumentos que E1 salvo `degrees=10`.
- Tiempo: 29.5 s por época, 49.1 min de entrenamiento.
- Mejor época: 70 (mAP50-95 val 0.7394). Última época: 0.7317.
- Validación con `best.pt`:

| Partición | P | R | mAP50 | mAP50-95 |
|---|---|---|---|---|
| Global (598) | 0.945 | 0.874 | 0.932 | 0.738 |
| ENA24 (338) | 0.926 | 0.924 | 0.955 | 0.753 |
| iNaturalist (260) | 0.946 | 0.841 | 0.916 | 0.727 |
 
- Curvas: la pérdida de caja, tanto en entrenamiento como en validación, va por encima de las líneas base durante las 100 épocas y no las alcanza. mAP50-95 se estanca desde la época 70 y baja levemente en las últimas 20 (−0.004).
- Archivos: `docs/modelado/e2_n_deg10_s0_results.csv`, `e2_n_deg10_s0_args.yaml`.
### Resultado de la ablación de rotación y decisión
 
| | mAP50 global | mAP50-95 global | mAP50-95 ENA24 | mAP50-95 iNat | R global |
|---|---|---|---|---|---|
| E1 (0°, s0) | 0.932 | 0.759 | 0.786 | 0.732 | 0.903 |
| E1b (0°, s1) | 0.929 | 0.758 | 0.762 | 0.758 | 0.890 |
| E2 (10°, s0) | 0.932 | 0.738 | 0.753 | 0.727 | 0.874 |
| E2 menos E1 | 0.000 | −0.020 | −0.032 | −0.006 | −0.029 |
| E2 menos E1b | +0.003 | −0.020 | −0.008 | −0.032 | −0.016 |
 
Con rotación de ±10° el modelo detecta igual (mAP50 idéntico) pero ajusta peor la caja (mAP50-95 0.020 por debajo de las dos líneas base, veinte veces el ruido entre semillas en global) y pierde recall. La mejor época llega en la 70 en lugar de al final, y la pérdida de caja nunca alcanza la de las líneas base. Es el patrón que predice el mecanismo descrito en 1.4: las etiquetas infladas por la envolvente de la caja rotada enseñan cajas holgadas. Con una corrida por condición no es una prueba estadística; es un resultado consistente en las tres particiones y explicable.
 
**Decisión (2026-09-17)**: `degrees=0` para E3 y E4. Se transfiere la decisión a los tamaños s y m bajo el supuesto, declarado, de que el efecto de la rotación no depende del tamaño del modelo. Si al leer E3 y E4 hiciera falta, la ablación se repetiría solo en medium.
 
Nota sobre el protocolo de 100 épocas sin parada temprana, a raíz de las curvas: en las dos líneas base la mejor época cae en la 95 y la 99 y la validación no se degrada, así que 100 épocas no sobreajustan a nano; si acaso, se queda algo corto. No se cambia el protocolo en esta iteración, porque el número de épocas es lo que hace comparables las corridas. Queda anotado como posible experimento (150 épocas en nano) si sobran horas.

### E3. YOLO26s (`degrees=0`, `seed=0`)
 
- Fecha: 2026-09-18. `RUN_ID=e3_s_deg0_s0`. Kaggle, Tesla T4, Ultralytics 8.4.138, Albumentations activo. Optimizador elegido por `auto`: AdamW, lr 0.002, momentum 0.9.
- Parámetros: 9,465,567 (modelo fusionado, 20.8 GFLOPs).
- Tiempo: 52.2 s por época, 87.0 min de entrenamiento, 88.9 min la celda.
- Mejor época: 91 (mAP50-95 val 0.7464 durante el entrenamiento). Última época: 0.7370.
- Validación con `best.pt` (celda 5):


| Partición | P | R | mAP50 | mAP50-95 |
|---|---|---|---|---|
| Global (598) | 0.939 | 0.866 | 0.935 | 0.743 |
| ENA24 (338) | 0.935 | 0.887 | 0.946 | 0.754 |
| iNaturalist (260) | 0.947 | 0.851 | 0.920 | 0.738 |
 
- Curvas (`docs/modelado/curvas_tamanos.png`): pérdida de caja por encima de nano durante todo el entrenamiento, en entrenamiento y en validación. mAP50-95 se aplana desde la época 90 y la pérdida de caja en validación sube levemente al final (+0.004 en las últimas 20 épocas); la pérdida de clase en validación baja. Sin señal clara de sobreajuste.
- Archivos: `docs/modelado/e3_s_deg0_s0_results.csv`, `e3_s_deg0_s0_args.yaml`. Pesos `e3_s_deg0_s0_best.pt` (20.3 MB) fuera del repositorio.
### E4. YOLO26m (`degrees=0`, `seed=0`)
 
- Fecha: 2026-09-18. `RUN_ID=e4_m_deg0_s0`. Mismo entorno y optimizador que E3.
- Parámetros: 20,350,223 (modelo fusionado, 68.1 GFLOPs).
- Tiempo: 99.7 s por época, 166.2 min de entrenamiento, 167.7 min la celda.
- Mejor época: 100 (mAP50-95 val 0.7520). Última época: la misma.
- Validación con `best.pt` (celda 5):

| Partición | P | R | mAP50 | mAP50-95 |
|---|---|---|---|---|
| Global (598) | 0.965 | 0.862 | 0.933 | 0.752 |
| ENA24 (338) | 0.967 | 0.913 | 0.957 | 0.767 |
| iNaturalist (260) | 0.941 | 0.846 | 0.912 | 0.746 |
 
- Curvas: la pérdida de caja más alta de los tres tamaños durante todo el entrenamiento. En las últimas 20 épocas mAP50-95 sigue subiendo (+0.008) y las dos pérdidas de validación siguen bajando, y la mejor época es la última. El modelo no había terminado de mejorar a las 100 épocas.
- Archivos: `docs/modelado/e4_m_deg0_s0_results.csv`, `e4_m_deg0_s0_args.yaml`. Pesos `e4_m_deg0_s0_best.pt` (44.0 MB) fuera del repositorio.

### E3b. YOLO26s, repetición con `seed=1`
 
- Fecha: 2026-09-18. `RUN_ID=e3b_s_deg0_s1`. Mismo entorno, optimizador (AdamW 0.002) y argumentos que E3 salvo `seed=1`.
- Tiempo: 47.0 s por época, 78.3 min de entrenamiento.
- Mejor época: 97 (0.7566). Última época: 0.7556.
- Validación con `best.pt` (celda 5):

| Partición | P | R | mAP50 | mAP50-95 |
|---|---|---|---|---|
| Global (598) | 0.948 | 0.906 | 0.941 | 0.758 |
| ENA24 (338) | 0.962 | 0.944 | 0.957 | 0.769 |
| iNaturalist (260) | 0.935 | 0.873 | 0.930 | 0.754 |
 
- Archivos: `docs/modelado/e3b_s_deg0_s1_results.csv`, `e3b_s_deg0_s1_args.yaml`.
### E4b. YOLO26m, repetición con `seed=1`
 
- Fecha: 2026-09-18. `RUN_ID=e4b_m_deg0_s1`. Mismo entorno, optimizador y argumentos que E4 salvo `seed=1`.
- Tiempo: 89.0 s por época, 148.3 min de entrenamiento.
- Mejor época: 100 (0.7560), la última, igual que en E4. Las dos pérdidas de validación siguen bajando en las últimas 20 épocas.
- Validación con `best.pt` (celda 5):

| Partición | P | R | mAP50 | mAP50-95 |
|---|---|---|---|---|
| Global (598) | 0.939 | 0.882 | 0.936 | 0.755 |
| ENA24 (338) | 0.945 | 0.926 | 0.959 | 0.765 |
| iNaturalist (260) | 0.937 | 0.847 | 0.917 | 0.755 |
 
- Archivos: `docs/modelado/e4b_m_deg0_s1_results.csv`, `e4b_m_deg0_s1_args.yaml`.

### Comparación de tamaños (validación, protocolo común de 100 épocas)
 
| Modelo | Corrida | s/época (T4) | Pesos | mAP50 global | mAP50-95 global | mAP50-95 ENA24 | mAP50-95 iNat |
|---|---|---|---|---|---|---|---|
| YOLO26n | E1 (semilla 0) | 30.0 | 5.4 MB | 0.932 | 0.759 | 0.786 | 0.732 |
| YOLO26n | E1b (semilla 1) | 29.2 | 5.4 MB | 0.929 | 0.758 | 0.762 | 0.758 |
| YOLO26s | E3 | 52.2 | 20.3 MB | 0.935 | 0.743 | 0.754 | 0.738 |
| YOLO26m | E4 | 99.7 | 44.0 MB | 0.933 | 0.752 | 0.767 | 0.746 |
 
### Comparación de tamaños (validación, protocolo común de 100 épocas, dos semillas por tamaño)
 
| Modelo | Semilla 0 | Semilla 1 | Media | Diferencia entre semillas | Parámetros (fusionado) | GFLOPs | s/época (T4) | Pesos |
|---|---|---|---|---|---|---|---|---|
| YOLO26n (E1, E1b) | 0.759 | 0.758 | 0.758 | 0.001 | 2,375,031 | 5.3 | 29 a 30 | 5.4 MB |
| YOLO26s (E3, E3b) | 0.743 | 0.758 | 0.751 | 0.014 | 9,465,567 | 20.8 | 47 a 52 | 20.3 MB |
| YOLO26m (E4, E4b) | 0.752 | 0.755 | 0.753 | 0.003 | 20,350,223 | 68.1 | 89 a 100 | 44.0 MB |
 
Cifras: mAP50-95 global sobre validación. mAP50 queda entre 0.929 y 0.941 en las seis corridas.
 
Lectura:
 
- Los tres tamaños se solapan. La diferencia entre semillas de small (0.014) es casi igual a la distancia entre small y nano que se había señalado con una sola corrida (0.015), así que esa distancia era ruido. La mejor corrida de cada tamaño queda en 0.758 o 0.759 para nano y small, y en 0.755 para medium.
- Conclusión con el protocolo común: aumentar el tamaño del modelo no mejora la detección en este dataset. No se puede afirmar que nano sea mejor; se puede afirmar que no es peor, y cuesta un tercio del tiempo de small y un octavo del peso de medium.
- Medium tiene su mejor época en la 100 en las dos semillas y sus pérdidas de validación siguen bajando. No había convergido. Se declara como limitación del protocolo.
- La diferencia entre semillas varía mucho de un tamaño a otro (de 0.001 a 0.014). Dos corridas por tamaño no bastan para estimar bien esa variación; la regla de lectura práctica para esta iteración es que diferencias de mAP50-95 global por debajo de unos 0.015 no se interpretan.
- ENA24 sigue por encima de iNaturalist en las siete corridas.
**Corrección a la lectura de la ablación de rotación (E2).** Tras E1 y E1b se escribió que la caída de E2 (0.020 en mAP50-95 global) era "veinte veces el ruido". Esa cifra se apoyaba en la diferencia entre las dos semillas de nano (0.001), que resultó ser la más pequeña de los tres tamaños. Con la variación observada en small (0.014), la caída de E2 sigue siendo mayor que cualquier diferencia entre semillas vista en la iteración, pero con un margen pequeño. La decisión de usar `degrees=0` se mantiene porque se apoya en tres cosas juntas: esa caída, el hecho de que la pérdida de caja de E2 va por encima de las líneas base durante las 100 épocas, y el mecanismo conocido de las cajas infladas. Se reporta como indicio consistente, no como efecto demostrado.
 
GPU consumida en la iteración hasta aquí: unas 11.5 horas.

### Evaluación sobre validación: umbral de confianza, recall por imagen y falsas alarmas (2026-09-30)
 
- **Herramientas**: `notebooks/evaluar_umbral_yolo26.ipynb` (Kaggle, Tesla T4, Ultralytics 8.4.138) obtiene las detecciones de los seis modelos sobre validación, con confianza de 0.001 en adelante y una imagen por vez. `scripts/calcular_umbral.py` aplica en local la regla del umbral. Archivos en `docs/modelado/`: `umbral_metricas.csv`, `umbral_imagenes.csv`, `umbral_detecciones.csv.gz` y `umbral_opcion_b.csv`.
- **Definiciones**: una detección acierta si su caja se solapa con una caja real con IoU de 0.5 o más. Se emparejan de mayor a menor confianza y cada caja real se usa una sola vez. Recall por imagen: fotos con oso en las que hay al menos una detección por encima del umbral. Falsa alarma: foto sin oso con al menos una detección por encima del umbral. Intervalos de confianza del 95 % por el método de Wilson.
- **Comprobaciones**: los conteos de imágenes, cajas, fuentes y estratos coinciden con `informe_preparacion_datos.md`. Las nocturnas de ENA24 (224) también. El cuaderno encontró además 9 fotos de iNaturalist en blanco y negro, que no se usan en las particiones de día y noche.
- **Control de calidad**: el mAP50 calculado por el cuaderno difiere del de Ultralytics en hasta 0.007 en global y en ENA24, con signo variable. En iNaturalist difiere en hasta 0.015, siempre por debajo. Causa probable, no verificada: Ultralytics valida en lotes de 16 fotos agrupadas por forma y con un borde extra (`pad=0.5` en `ultralytics/data/build.py`), y el cuaderno procesa cada foto sola con el borde mínimo. En iNaturalist, con fotos horizontales y verticales mezcladas, ese borde cambia más. No afecta el recall por imagen ni las falsas alarmas, que no dependen del emparejamiento de cajas.
- **Incidencia**: el primer intento se detuvo por falta de memoria en la GPU, porque las 598 rutas se pasaron a Ultralytics como lista y las procesó en un solo lote. Se corrigió pasando un archivo de texto con las rutas.
**ENA24, regla anterior (A) frente a regla B**
 
| Modelo | Umbral A | Fotos con oso detectadas (A) | Falsas alarmas (A) | Umbral B | Fotos con oso detectadas (B) | Falsas alarmas (B) | P caja (B) | R caja (B) |
|---|---|---|---|---|---|---|---|---|
| E1 nano s0 | 0.496 | 144/156 (0.92) | 3/182 | 0.363 | 149/156 (0.955) | 3/182 | 0.950 | 0.932 |
| E1b nano s1 | 0.611 | 147/156 (0.94) | 5/182 | 0.461 | 149/156 (0.955) | 6/182 | 0.919 | 0.914 |
| E3 small s0 | 0.452 | 145/156 (0.93) | 8/182 | 0.404 | 149/156 (0.955) | 9/182 | 0.893 | 0.926 |
| E3b small s1 | 0.756 | 142/156 (0.91) | 4/182 | 0.431 | 149/156 (0.955) | 4/182 | 0.962 | 0.944 |
| E4 medium s0 | 0.498 | 144/156 (0.92) | 2/182 | 0.256 | 149/156 (0.955) | 4/182 | 0.899 | 0.932 |
| E4b medium s1 | 0.679 | 145/156 (0.93) | 2/182 | 0.501 | 149/156 (0.955) | 2/182 | 0.943 | 0.926 |
 
**Regla B en las demás particiones** (fotos con oso detectadas · falsas alarmas)
 
| Modelo | iNaturalist | Global | ENA24 de día | ENA24 de noche |
|---|---|---|---|---|
| E1 nano s0 | 155/170 (0.91) · 3/90 | 304/326 (0.93) · 6/272 | 47/52 (0.90) · 2/62 | 102/104 (0.98) · 1/120 |
| E1b nano s1 | 149/170 (0.88) · 4/90 | 298/326 (0.91) · 10/272 | 48/52 (0.92) · 4/62 | 101/104 (0.97) · 2/120 |
| E3 small s0 | 158/170 (0.93) · 6/90 | 307/326 (0.94) · 15/272 | 49/52 (0.94) · 6/62 | 100/104 (0.96) · 3/120 |
| E3b small s1 | 153/170 (0.90) · 4/90 | 302/326 (0.93) · 8/272 | 47/52 (0.90) · 3/62 | 102/104 (0.98) · 1/120 |
| E4 medium s0 | 153/170 (0.90) · 4/90 | 302/326 (0.93) · 8/272 | 46/52 (0.88) · 3/62 | 103/104 (0.99) · 1/120 |
| E4b medium s1 | 150/170 (0.88) · 5/90 | 299/326 (0.92) · 7/272 | 49/52 (0.94) · 0/62 | 100/104 (0.96) · 2/120 |
 
**Lectura**
 
- Con la regla B, los seis modelos cumplen en validación todas las metas del apartado 1.1 medidas sobre ENA24: recall por imagen de 0.955, recall de cajas de 0.91 a 0.94, precisión de cajas de 0.89 a 0.96 y falsas alarmas de 1 a 5 % en ENA24 y de 3 a 7 % en iNaturalist. El 0.955 lo fija la regla, así que no es una estimación del rendimiento. La medida honesta sale del conjunto de prueba.
- Pasar de la regla A a la B recuperó entre 2 y 7 fotos con oso por modelo. A cambio, las falsas alarmas en ENA24 subieron como mucho en 2 fotos, y en tres modelos no subieron.
- Queda margen. El umbral más bajo que todavía mantendría las falsas alarmas por debajo del 10 % va de 0.007 (E1) a 0.23 (E4b), muy por debajo de los umbrales elegidos.
- Con el recall por imagen igualado, las falsas alarmas en ENA24 van de 2 a 9 de 182 y sus intervalos se solapan. Ningún tamaño es mejor que otro, lo mismo que se vio con el mAP.
- El umbral cambia mucho entre modelos y entre semillas del mismo tamaño (de 0.26 a 0.50). Cada archivo de pesos lleva su propio umbral.
- iNaturalist es más difícil que ENA24 en los seis modelos, al contrario de lo previsto en D15 (ver la revisión de esa ficha).
- En ENA24 se detecta mejor de noche que de día: de 0.96 a 0.99 frente a 0.88 a 0.94. Hay solo 52 fotos con oso de día, así que la diferencia es indicativa. Una hipótesis sin verificar: en entrenamiento hay el doble de osos nocturnos que diurnos (396 frente a 196).
- Con la regla B, cada modelo deja sin aviso 7 fotos con oso de ENA24. Cuáles son y qué tienen en común queda para el análisis de errores de la fase de evaluación. `umbral_imagenes.csv` tiene la información para identificarlas.

### Modelo de la aplicación (2026-09-30)
 
Se fija sobre validación, antes de tocar el conjunto de prueba: **E1 (YOLO26n, semilla 0) con umbral 0.363** (regla B). Motivos y alternativas en la ficha correspondiente de `registro_decisiones.md` (D19). Queda por medir su velocidad en CPU, que es el primer paso de la siguiente conversación.

> **Revisión 2026-09-30.** Velocidad medida en el equipo local: 52 ms por foto y 412 MB de RAM como máximo (ver "Velocidad en CPU"). La decisión se mantiene.
 
### Velocidad en CPU (2026-09-30)
 
- **Herramienta**: `scripts/medir_velocidad_cpu.py`, en el equipo local: AMD Ryzen 5 3600 (6 núcleos, 12 hilos), Windows, Python 3.14.2, torch 2.12.1+cpu, Ultralytics 8.4.138. Ultralytics usó 8 hilos de PyTorch y el formato de memoria channels_last, lo que hace por su cuenta en CPU (verificado en el código; ver `ESTADO_PROYECTO.md`, sección 7).
- **Protocolo**: un modelo por ejecución, para que la memoria de uno no se sume a la del otro. 100 fotos fijas de validación (50 de ENA24 y 50 de iNaturalist, semilla 0), después de 10 de calentamiento; 640 px; una foto por vez; umbral de la regla B de cada modelo. "Total" es el reloj alrededor de `predict` e incluye leer el JPEG; "red" es el tiempo de inferencia que guarda Ultralytics en `Results.speed`, que no incluye la lectura.

| Modelo | Total, mediana | Total, p95 | Total, máximo | Red, mediana | Red, p95 | RAM con el modelo cargado | Pico de RAM |
|---|---|---|---|---|---|---|---|
| E1 nano | 51.9 ms | 73.1 ms | 85.5 ms | 34.4 ms | 60.3 ms | 240 MB | 412 MB |
| E3 small | 81.8 ms | 108.4 ms | 127.2 ms | 67.6 ms | 96.7 ms | 273 MB | 492 MB |
| E4 medium | 183.1 ms | 225.8 ms | 265.6 ms | 169.3 ms | 218.5 ms | 324 MB | 597 MB |
 
- Por fuente (total, mediana y p95): E1, ENA24 53.6 y 70.4 ms, iNaturalist 50.0 y 79.2 ms; E3, 83.6 y 89.5 ms, 77.7 y 116.0 ms; E4, 184.6 y 195.1 ms, 178.3 y 240.6 ms. Carga del modelo: de 0.08 a 0.11 s. Primera foto, que prepara el predictor: de 0.17 a 0.33 s.
- **Lectura**: los tres tamaños cumplen las metas de los criterios (menos de 1 s por foto y menos de 4 GB) con mucho margen. Con la misma precisión, nano es unas 3.5 veces más rápido que medium en tiempo total y unas 4.9 veces en tiempo de red. Confirma D19.
- **Salvedad**: E1 se midió primero y su "resto" (lectura del JPEG y llamada) salió unos 4 ms mayor que en E3 y E4. Lo más probable es la caché de disco de Windows con las mismas fotos; no está verificado. Para comparar tamaños, la columna limpia es la de red.
- **Coherencia**: la referencia del plan, 9 ms de red a 320 px, equivale a unos 36 ms a 640 px (cuatro veces los píxeles). Medido: 34.4 ms.
- **Pendiente**: fotos de mayor resolución (las de Angochagua pueden pasar de 3 MP) y MP4.
- **Archivos**: `docs/modelado/velocidad_cpu_e1_n_deg0_s0.csv`, `velocidad_cpu_e3_s_deg0_s0.csv` y `velocidad_cpu_e4_m_deg0_s0.csv`.

> **Revisión 2026-10-07.** RT-DETRv3 se midió con el mismo protocolo y las mismas 100 fotos: 1.41 s por foto (ver "Velocidad de RT-DETRv3 en CPU", al final de la sección de RT-DETRv3).

### Análisis de errores sobre validación (2026-09-30 y 2026-10-01)
 
- **Herramienta**: `scripts/listar_errores.py`, con el umbral de la regla B de cada modelo y la misma comparación que `calcular_umbral.py` (los conteos coinciden con `umbral_opcion_b.csv`). Salida: `docs/modelado/errores_val.csv`, con 79 fotos, y copias con las cajas dibujadas y mosaicos en `data/errores_val/`. Los mosaicos se revisaron a ojo con el estudiante. La especie de los negativos de ENA24 sale de `ena24.json` y la de los de iNaturalist, de la columna `taxon` de su `registro_licencias.csv`.

Fotos con oso sin aviso, por modelo:
 
| | E1 | E1b | E3 | E3b | E4 | E4b |
|---|---|---|---|---|---|---|
| ENA24 de día (52) | 5 | 4 | 3 | 5 | 6 | 3 |
| ENA24 de noche (104) | 2 | 3 | 4 | 2 | 1 | 4 |
| iNaturalist (170) | 15 | 21 | 12 | 17 | 17 | 20 |
 
Falsas alarmas, por modelo:
 
| | E1 | E1b | E3 | E3b | E4 | E4b |
|---|---|---|---|---|---|---|
| ENA24 de día (62) | 2 | 4 | 6 | 3 | 3 | 0 |
| ENA24 de noche (120) | 1 | 2 | 3 | 1 | 1 | 2 |
| iNaturalist (90) | 3 | 4 | 6 | 4 | 4 | 5 |
 
Fotos distintas con error, según en cuántos de los seis modelos fallan:
 
| | 1 | 2 | 3 | 4 | 5 | 6 | Total |
|---|---|---|---|---|---|---|---|
| Con oso, ENA24 de día | 7 | 2 | 1 | 0 | 0 | 2 | 12 |
| Con oso, ENA24 de noche | 7 | 1 | 1 | 1 | 0 | 0 | 10 |
| Con oso, iNaturalist | 12 | 5 | 2 | 6 | 4 | 5 | 34 |
| Sin oso, ENA24 de día | 4 | 2 | 2 | 1 | 0 | 0 | 9 |
| Sin oso, ENA24 de noche | 2 | 0 | 1 | 0 | 1 | 0 | 4 |
| Sin oso, iNaturalist | 6 | 1 | 0 | 0 | 0 | 3 | 10 |
 
Tamaño del oso: lado menor de la caja más pequeña de la foto, en píxeles tal como lo ve la red a 640 (el lado mayor de la foto pasa a 640):
 
| | < 16 | 16–32 | 32–64 | ≥ 64 |
|---|---|---|---|---|
| ENA24, todas las fotos con oso | 0 | 0 | 18 | 138 |
| ENA24, perdidas por algún modelo | 0 | 0 | 2 | 20 |
| ENA24, perdidas por E1 | 0 | 0 | 1 | 6 |
| iNaturalist, todas las fotos con oso | 2 | 4 | 27 | 137 |
| iNaturalist, perdidas por algún modelo | 2 | 1 | 1 | 30 |
| iNaturalist, perdidas por E1 | 2 | 1 | 0 | 12 |
 
En las fotos con varios osos se mide el más pequeño, lo que exagera lo pequeño; solo 3 de las 56 fotos perdidas tienen más de un oso.
 
- **Causas** (clasificación a ojo sobre los mosaicos):
  - ENA24, 22 fotos: oso muy cerca de la cámara o cortado por el borde 14 (en 8 el oso ocupa más de un cuarto de la foto y 6 están cortados por el borde); mancha de luz en el lente y oso movido 1 (9472); oso completo a pleno sol en una ráfaga de 3 fotos, cada una perdida por un modelo distinto, 3 (9483 a 9485); lejanos 2 (9000 y 9002, misma escena al anochecer); otros 2. En todo ENA24, 312 de las 959 cajas ocupan más de un cuarto de la foto, así que 8 de 22 no es desproporcionado: describe cómo son los fallos, no prueba que los primeros planos sean más difíciles. Fallan en los seis modelos la 9472 y la 9618 (solo asoma el hocico).
  - iNaturalist, 34 fotos: tapados por vegetación u objetos 13, poca visibilidad (contraluz, niebla, sombra o foto borrosa) 8, lejanos 5, primer plano 3, nadando 1, sin causa evidente 4. De las 15 que fallan en 4 modelos o más: tapados 7, poca visibilidad 4, lejanos 3, nadando 1. Hay dos observaciones con dos fotos cada una entre los fallos (268470121 y 351866524). El caso más llamativo es `inat_48660817_77200359`: un oso bien visible en la hierba al que los seis modelos dan casi 0.
  - E1: en ENA24, 7 (primer plano o cortado 5, mancha de luz 1, lejano 1); en iNaturalist, 15 (tapados 6, poca visibilidad 4, lejanos 3, nadando 1, sin causa evidente 1).

Falsas alarmas por tipo de negativo (fotos de validación):
 
| Negativo | Fotos | Con alarma en algún modelo | Con alarma en E1 |
|---|---|---|---|
| Tapir de montaña (iNat) | 5 | 3 | 2 |
| Cuervo americano (ENA24) | 2 | 2 | 1 |
| Vaca (iNat) | 9 | 1 | 1 |
| Gato doméstico (ENA24) | 22 | 3 | 1 |
| Lince rojo (ENA24) | 73 | 7 | 1 |
| Lobo de páramo (iNat) | 13 | 3 | 0 |
| Perro (ENA24 34, iNat 3) | 37 | 2 | 0 |
| Rastros y paisajes (iNat) | 23 | 1 | 0 |
| Coyote, venado, caballo, puma, oveja y otras | 88 | 1 | 0 |
 
- **Lectura de las falsas alarmas**: se concentran en animales oscuros y de cuerpo macizo. Las dos fotos de tapir de la misma observación (345028290) disparan en los seis modelos, con confianza de hasta 0.96; también dispara en los seis una vaca negra con blanco. Las 3 de gato son el mismo gato negro en una ráfaga (6621 a 6623). Tres alarmas no caen sobre un animal: una roca oscura, un zapato junto a un excremento y unas nubes. Los linces son 73 de los 182 negativos de ENA24 en validación (40 %), por el reparto por grupos, y en proporción no destacan. Perros (1 de 34) y coyotes (0 de 17), que el informe de comprensión anticipaba como negativos difíciles, casi no disparan.
- **Umbral de E1 y sensibilidad**: fotos con alguna caja por encima del umbral (aunque la caja no caiga sobre el oso):

| Umbral | Con oso, ENA24 | Con oso, iNat | Con oso, total | Falsas alarmas ENA24 | Falsas alarmas iNat |
|---|---|---|---|---|---|
| 0.363 (regla B) | 149/156 | 155/170 | 304/326 | 3/182 | 3/90 |
| 0.20 | 151/156 | 158/170 | 309/326 | 3/182 | 4/90 |
| 0.10 | 154/156 | 162/170 | 316/326 | 4/182 | 4/90 |
| 0.05 | 154/156 | 165/170 | 319/326 | 6/182 | 5/90 |
| 0.01 | 154/156 | 167/170 | 321/326 | 10/182 | 8/90 |
 
  En la mayoría de las fotos perdidas el modelo pone una caja débil, y en los mosaicos esa caja suele caer sobre el oso. No se cambia el umbral: el proxy no tiene fotos vacías y con ellas las falsas alarmas reales pueden subir. Se revisa en la iteración 2.
- **Etiquetas revisadas**: `inat_190412124_333788182_frame_000` (oso trepado y tapado por el tronco; la detección de la izquierda es una rama) e `inat_268470424_482568294` (oso tras unas barandas, no cautivo según su observación en iNaturalist). Las dos etiquetas se mantienen.
- **Decisión**: D20, no se corre el experimento de resolución.
- **Para la iteración 2**: incluir como negativos los animales oscuros que aparezcan en las cámaras de Angochagua.

### Ablación por fuente: A1, A1b y A2 (2026-09-30 y 2026-10-01)
 
- **Objetivo**: pregunta 22. Si las fotos de iNaturalist ayudan a detectar osos en cámara trampa, y qué datos conservar en el fine-tuning de la iteración 2.
- **Cuaderno**: `notebooks/entrenar_yolo26.ipynb`, versión 2, con el parámetro `FUENTE`. Entorno igual que en septiembre: Kaggle, Tesla T4, Python 3.12.13, torch 2.10.0+cu128, Ultralytics 8.4.138, albumentations 2.0.8.
- **Argumentos**: protocolo 1.3 con `degrees=0` y 100 épocas. Solo cambian los datos de entrenamiento. Validación durante el entrenamiento y elección de `best.pt` con la validación completa (598 imágenes), como en E1.
- **Escaneo**: A1 y A1b, entrenamiento 1437 imágenes, 845 de fondo; A2, 1219 imágenes, 429 de fondo; validación 598 (272 de fondo), ENA24 338 (182), iNaturalist 260 (90). Cero corruptas. Optimizador elegido por `auto` en las tres: AdamW, lr 0.002, momentum 0.9 (iteraciones nominales 2300 y 2000, por debajo de 10000).

| Corrida | Entrenado con | s/época | Minutos de entrenamiento | Mejor época (mAP50-95 global) | Última época |
|---|---|---|---|---|---|
| A1 `a1_n_ena24_s0` | ENA24, semilla 0 | 17.5 | 29.1 | 66 (0.5308) | 0.4917 |
| A1b `a1b_n_ena24_s1` | ENA24, semilla 1 | 17.7 | 29.5 | 57 (0.5188) | 0.4930 |
| A2 `a2_n_inat_s0` | iNaturalist, semilla 0 | 15.9 | 26.4 | 94 (0.6216) | 0.6112 |
 
Validación con `best.pt` (celda 5):
 
| Corrida | Partición | P | R | mAP50 | mAP50-95 |
|---|---|---|---|---|---|
| A1 | Global (598) | 0.836 | 0.668 | 0.743 | 0.532 |
| A1 | ENA24 (338) | 0.887 | 0.918 | 0.942 | 0.730 |
| A1 | iNaturalist (260) | 0.694 | 0.508 | 0.532 | 0.331 |
| A1b | Global (598) | 0.890 | 0.670 | 0.745 | 0.519 |
| A1b | ENA24 (338) | 0.927 | 0.920 | 0.932 | 0.716 |
| A1b | iNaturalist (260) | 0.712 | 0.522 | 0.564 | 0.330 |
| A2 | Global (598) | 0.862 | 0.709 | 0.791 | 0.622 |
| A2 | ENA24 (338) | 0.739 | 0.612 | 0.637 | 0.470 |
| A2 | iNaturalist (260) | 0.923 | 0.841 | 0.914 | 0.746 |
 
Comparación con E1 y E1b (mismo protocolo, ambas fuentes):
 
| Entrenado con | Corridas | ENA24 mAP50 | ENA24 mAP50-95 | iNat mAP50 | iNat mAP50-95 |
|---|---|---|---|---|---|
| Ambas fuentes | E1, E1b | 0.933–0.955 | 0.762–0.786 | 0.908–0.922 | 0.732–0.758 |
| Solo ENA24 | A1, A1b | 0.932–0.942 | 0.716–0.730 | 0.532–0.564 | 0.330–0.331 |
| Solo iNaturalist | A2 | 0.637 | 0.470 | 0.914 | 0.746 |
 
- **Lectura provisional**:
  - Sin fotos de cámara trampa, el modelo no sirve en cámara trampa: A2 cae a 0.64 de mAP50 en ENA24. Hipótesis sin verificar: 104 de las 156 fotos con oso de ENA24 en validación son nocturnas, e iNaturalist casi no tiene fotos de noche (4 en escala de grises en total).
  - Sin iNaturalist, en ENA24 la detección (mAP50) queda dentro del rango de E1 y E1b, pero el ajuste de las cajas (mAP50-95) baja unos 0.05: por encima de la regla de ruido de 0.03 de las particiones por fuente, y sin que los rangos se toquen.
  - Ninguna fuente estorba a la otra: en iNaturalist, entrenar con ambas da lo mismo que entrenar solo con iNaturalist.
  - A la inversa, sin fotos de iNaturalist el modelo no sirve en iNaturalist: A1 y A1b caen a 0.33 de mAP50-95 en esa partición.
- **Salvedades**:
  - A1 y A1b eligieron su mejor época con la validación completa, que incluye las fotos de iNaturalist donde fallan. Sus mejores épocas (66 y 57) llegan mucho antes que las de E1 y E1b (99 y 95), y después la métrica global baja. Puede que una época elegida mirando solo ENA24 acortara la diferencia en mAP50-95. Se puede comprobar evaluando su `last.pt`.
  - Cada modelo de la ablación entrena con cerca de la mitad de las imágenes de E1, con otra proporción de negativos (1.43 negativos por positivo con ENA24, 0.54 con iNaturalist, 0.92 en E1), y A2 tiene una sola semilla.
  - Las P y R de Ultralytics están en el umbral de máximo F1 de cada modelo y no se comparan entre modelos.
- **Respuesta provisional a la pregunta 22**: conservar ambas fuentes en el fine-tuning de la iteración 2. ENA24 no se puede quitar, porque sin ella se pierde la cámara trampa, e iNaturalist no cuesta nada, aporta la especie y probablemente mejora el ajuste de las cajas.
- **Evaluación por imagen:** hecha el 2 de octubre (sección siguiente). La respuesta provisional se confirma.
- **GPU**: unos 85 minutos de entrenamiento entre las tres corridas.
- **Archivos**: `docs/modelado/a1_n_ena24_s0_*`, `a1b_n_ena24_s1_*` y `a2_n_inat_s0_*` (`results.csv`, `args.yaml`, `val_por_particion.csv`). Pesos `*_best.pt` (5.4 MB cada uno) y `*_run.zip` fuera del repositorio.

### Evaluación con la regla B del modelo COCO sin entrenar y de la ablación (2026-10-02)
 
- **Herramientas:**
  - `notebooks/evaluar_umbral_yolo26.ipynb`, versión 2, corrido en Kaggle (Tesla T4, Ultralytics 8.4.138).
  - `scripts/calcular_umbral.py`, versión 2, en local.
  - Archivos en `docs/modelado/eval_coco_ablacion/`.
- **Modelos:** el COCO sin entrenar, E1 y E1b (control), y A1, A1b y A2. Los `last.pt` de A1 y A1b no se subieron, así que no se evaluaron.
- **Control:** E1 y E1b repiten exactamente las cifras del 30 de septiembre:
  - Umbrales A de 0.496 y 0.611.
  - Umbrales B de 0.363 y 0.461.
  - Los mismos conteos en las cinco particiones.
  La versión 2 del cuaderno no cambió los resultados.
- **Control de mAP50** (este cuaderno frente a Ultralytics):
  - E1 y E1b: igual que en septiembre (hasta 0.0065 en global y en ENA24, y hasta −0.015 en iNaturalist).
  - Ablación: difiere más: −0.013 y −0.014 en global para A1 y A1b; −0.017, −0.035 y −0.019 en iNaturalist para A1, A1b y A2; +0.0145 en ENA24 para A2.
  - Las referencias de la ablación tienen 3 decimales. Hipótesis sin verificar: en particiones donde el modelo es malo, cambios pequeños de caja mueven más el AP (pregunta 30).
  - No afecta al recall por imagen ni a las falsas alarmas.
**Umbrales:**
 
| Modelo | Umbral A | Umbral por recall de imagen | Umbral mínimo por falsas alarmas | Umbral B | Estado |
|---|---|---|---|---|---|
| COCO sin entrenar | 0.0014 | inalcanzable | 0.1688 | 0.1688 | Recall por imagen de 0.95 inalcanzable |
| E1 | 0.4960 | 0.3629 | 0.0071 | 0.3629 | Cumple |
| E1b | 0.6108 | 0.4608 | 0.0111 | 0.4608 | Cumple |
| A1 | 0.4436 | 0.1931 | 0.7380 | 0.7380 | No cumple: falsas alarmas en iNaturalist |
| A1b | 0.3294 | 0.1824 | 0.6419 | 0.6419 | No cumple: falsas alarmas en iNaturalist |
| A2 | inalcanzable | inalcanzable | 0.0212 | 0.0212 | Ninguna meta de recall alcanzable |
 
En el modelo COCO, el recall de cajas máximo en ENA24 con confianza de 0.001 o más es 0.914.
 
**Regla B** (fotos con oso detectadas · falsas alarmas):
 
| Modelo | ENA24 | iNaturalist | ENA24 de día | ENA24 de noche | P y R de cajas en ENA24 |
|---|---|---|---|---|---|
| COCO sin entrenar | 103/156 (0.66) · 18/182 | 135/170 (0.79) · 8/90 | 41/52 · 16/62 | 62/104 · 2/120 | 0.780 · 0.636 |
| E1 | 149/156 (0.96) · 3/182 | 155/170 (0.91) · 3/90 | 47/52 · 2/62 | 102/104 · 1/120 | 0.950 · 0.932 |
| E1b | 149/156 (0.96) · 6/182 | 149/170 (0.88) · 4/90 | 48/52 · 4/62 | 101/104 · 2/120 | 0.919 · 0.914 |
| A1 | 126/156 (0.81) · 1/182 | 51/170 (0.30) · 8/90 | 37/52 · 1/62 | 89/104 · 0/120 | 0.977 · 0.796 |
| A1b | 137/156 (0.88) · 4/182 | 74/170 (0.44) · 8/90 | 40/52 · 3/62 | 97/104 · 1/120 | 0.933 · 0.858 |
| A2 | 110/156 (0.71) · 18/182 | 163/170 (0.96) · 6/90 | 32/52 · 11/62 | 78/104 · 7/120 | 0.629 · 0.660 |
 
**mAP50 calculado por el cuaderno** (global · ENA24 · iNaturalist):
- COCO: 0.789 · 0.737 · 0.846
- E1: 0.926 · 0.960 · 0.892
- E1b: 0.922 · 0.934 · 0.912
- A1: 0.730 · 0.944 · 0.515
- A1b: 0.731 · 0.933 · 0.529
- A2: 0.785 · 0.652 · 0.895

**Recall por imagen igualado** (`--max-falsas 1.0`: el umbral sale solo de las metas de recall en ENA24; archivo `umbral_solo_recall.csv`):
 
| Modelo | Umbral | ENA24 · falsas alarmas | P · R de cajas en ENA24 | iNaturalist · falsas alarmas | ENA24 de día | ENA24 de noche |
|---|---|---|---|---|---|---|
| E1 | 0.3629 | 149/156 · 3/182 | 0.950 · 0.932 | 155/170 (0.91) · 3/90 | 47/52 · 2/62 | 102/104 · 1/120 |
| E1b | 0.4608 | 149/156 · 6/182 | 0.919 · 0.914 | 149/170 (0.88) · 4/90 | 48/52 · 4/62 | 101/104 · 2/120 |
| A1 | 0.1931 | 149/156 · 9/182 | 0.831 · 0.938 | 90/170 (0.53) · 18/90 | 45/52 · 5/62 | 104/104 · 4/120 |
| A1b | 0.1824 | 149/156 · 8/182 | 0.857 · 0.926 | 100/170 (0.59) · 21/90 | 45/52 · 5/62 | 104/104 · 3/120 |
 
Con el umbral mínimo (0.0001), ni el COCO ni A2 llegan a 0.95 en ENA24:
- COCO: 146/156 con 112/182 falsas alarmas. No pone ninguna caja de oso en 10 fotos con oso.
- A2: 132/156 (0.85) con 66/182 falsas alarmas, igual de día (44/52) que de noche (88/104).

**Lectura:**
 
- **Lo que aporta el entrenamiento.** Frente al modelo COCO, E1 pasa de 0.66 a 0.96 de recall por imagen en ENA24 y de 18 a 3 falsas alarmas de 182. La mayor diferencia está de noche (0.60 frente a 0.98). En iNaturalist la ganancia es menor (0.79 frente a 0.91, y 8 frente a 3 falsas alarmas de 90): el modelo COCO ya reconoce osos en fotografías comunes, pero no en el infrarrojo de cámara trampa.
- **Sin cámaras trampa (A2):** no se alcanza la meta en cámara trampa, ni de día ni de noche. La hipótesis de que A2 fallaba sobre todo de noche no se sostiene.
- **Sin iNaturalist (A1, A1b), en cámara trampa:** con el mismo recall por imagen, da algo más de falsas alarmas (8 y 9 frente a 3 y 6 de 182, con intervalos solapados) y cajas menos precisas (0.83 y 0.86 frente a 0.95 y 0.92). Coincide con la caída de mAP50-95 vista el 1 de octubre, pero la diferencia en falsas alarmas no está demostrada.
- **Sin iNaturalist, en fotos comunes:** detecta 0.53 y 0.59 de los osos andinos y da 20 y 23 % de falsas alarmas con otras especies. Con la regla B completa, eso obliga a subir el umbral a 0.64–0.74, y el recall en ENA24 cae a 0.81–0.88.
- **Lo que no separa la ablación:** cuánto se debe a las fotos de oso de iNaturalist y cuánto a las de otras especies.
- **Respuesta a la pregunta 22:** conservar las dos fuentes en el fine-tuning de la iteración 2 (D21). ENA24 aporta la cámara trampa y la noche. iNaturalist aporta la especie y las otras especies andinas, que son las que verá el modelo en Angochagua.
- **Salvedades:**
  - La elección de época de A1 y A1b sigue sin comprobarse, aunque con el recall igualado su diferencia con E1 en ENA24 ya es pequeña.
  - A2 tiene una sola semilla.
  - Todo es sobre validación, y el umbral de cada modelo se eligió con esos mismos datos.
 
 ### RT-DETRv3-R18 con la implementación oficial (2026-10-03 a 2026-10-05)

- **Objetivo:** la comparación de arquitecturas que dispuso el director (D9). El par emparejado en parámetros es RT-DETRv3-R18 frente a YOLO26m (E4 y E4b).
- **Fuentes verificadas el 3 de octubre:**
  - Repositorio oficial `clxia12/RT-DETRv3`, implementación del artículo de WACV 2025, licencia Apache-2.0, último commit `349e7d99a5065e7b684118912e6a74178d4f4625` del 18 de marzo de 2025. Es PaddlePaddle, con una copia de PaddleDetection dentro. No hay versión en PyTorch (issue #6, abierto).
  - Configuración `configs/rtdetrv3/rtdetrv3_r18vd_6x_coco.yml` y sus bases (`optimizer_6x.yml`, `rtdetrv3_r50vd.yml` y `rtdetr_reader.yml`). Según el README, R18 tiene 20 M de parámetros, 60 GFLOPs y 48.1 AP en COCO.
  - `requirements.txt` no fija la versión de Paddle. En PyPI, `paddlepaddle-gpu` llega hasta la 2.6.2. La 3.3.0 está en el índice propio de Paddle, para Python 3.9 a 3.13.
  - Ultralytics 8.4.138 solo trae el RT-DETR original (`rtdetr-l`, `rtdetr-x`, `rtdetr-resnet50` y `rtdetr-resnet101`), con pesos para L y X. No hizo falta usarlo (D22).
- **Receta oficial, E6 y YOLO26** (verificado en las configuraciones de RT-DETRv3 y en el código de Ultralytics 8.4.138):

| Aspecto | Receta oficial de RT-DETRv3-R18 | E6 | YOLO26 (protocolo 1.3) |
|---|---|---|---|
| Pesos de partida | ImageNet (ResNet18-vd) | COCO (RT-DETRv3-R18 del README) | COCO |
| Épocas | 72 | 100 | 100 |
| Fotos por actualización de pesos | 64 (4 GPU × 16) | 8 (2 T4 × 4) | 64 (lotes de 16, gradientes acumulados) |
| Optimizador | AdamW, lr 0.0004, weight decay 0.0001, recorte del gradiente a norma 0.1 | Igual, con lr 0.00005 (0.0004 × 8 / 64) | AdamW, lr 0.002, elegido por `optimizer=auto` |
| Tasa de aprendizaje | Calentamiento lineal de 2000 pasos y después constante | Igual: 2000 pasos son unas 6 épocas | Calentamiento de 3 épocas y bajada lineal hasta el 1 % |
| EMA de los pesos | Sí, 0.9999 | Igual | Sí, el de Ultralytics |
| Normalización | BatchNorm sincronizada entre GPU | Sincronizada entre las 2 T4 (8 fotos) | BatchNorm por lote (16 fotos) |
| Precisión | Completa | Completa | Mixta |
| Aumento de datos | Color (p 0.8), expansión, recorte (p 0.8), volteo, escala de 480 a 800 px | Igual | Sección 1.4 |
| Evaluación | Foto reescalada a 640 × 640 sin conservar la proporción | Igual | 640 conservando la proporción, con bordes |
| Mejor época | mAP50-95 de validación (pycocotools), pesos EMA | Igual, elegida entre sesiones | mAP50-95 de validación (`fitness`) |
| Fotos sin oso | Descartadas salvo con `allow_empty: true` | Incluidas | Incluidas |

- **Entorno en Kaggle:** T4 x2, entorno virtual con Python 3.12.13 (instalado con `uv`), PaddlePaddle 3.3.0 para CUDA 12.6 desde el índice de Paddle y 67 paquetes con versión fija (`requisitos_rtdetrv3.txt`). Paddle funciona en la T4: su lista de arquitecturas compiladas incluye la 7.5. Detalle en `ESTRUCTURA_Y_SCRIPTS.md`, sección 3.
- **Problemas resueltos para que corriera:**

| # | Problema | Dónde apareció | Arreglo |
|---|---|---|---|
| 1 | PaddlePaddle instalado en el Python de Kaggle reemplaza las librerías de CUDA y cuDNN de torch por versiones que pip marca como incompatibles | Kaggle, 3 oct | Paddle va siempre en un entorno virtual aparte |
| 2 | El código necesita numpy anterior a 2 (`imgaug` usa `np.sctypes`), y la imagen nueva de Kaggle trae Python 3.13 con numpy 2.1.3. numpy 1.26 no tiene versión para Python 3.13 | CPU y Kaggle, 3 oct | Entorno virtual con Python 3.12.13 y numpy 1.26.4 |
| 3 | setuptools 81 o posterior ya no trae `pkg_resources`, que PaddleDetection importa | CPU, 3 oct | setuptools 80.10.2 |
| 4 | El `sklearn==0.0` de `requirements.txt` instala un paquete vacío, y el código hace `import sklearn` | CPU, 3 oct | scikit-learn 1.9.1 |
| 5 | El enlace de Baidu a los pesos COCO de R18 da 404 | Kaggle, 3 oct | Enlace de Google Drive del README, con el md5 anotado |
| 6 | El entorno virtual hereda el `MPLBACKEND` que Kaggle fija para el cuaderno, y matplotlib no lo reconoce | Kaggle, 3 oct | `MPLBACKEND=Agg` en cada llamada |
| 7 | `--enable_ce` necesita un valor y solo fija la semilla 0 | CPU, 3 oct | Lanzador propio `entrenar_con_semilla.py` |
| 8 | `print_params=True` falla con Paddle 3 (`IndexError`) | CPU, 3 oct | Parámetros contados aparte |
| 9 | `infer.py` baja una fuente tipográfica de Baidu para dibujar las cajas, y la configuración de prueba pide el `instances_val2017.json` de COCO | CPU, 3 oct | Script propio que imprime las cajas sin dibujarlas |
| 10 | El lector COCO descarta las imágenes sin cajas | Lectura del código, 3 oct | `allow_empty: true`. El registro confirma 2656 imágenes válidas y 0 descartadas |
| 11 | Un lote sin ninguna caja hace fallar al modelo (`paddle.concat` con `None` en `rtdetr_transformerv3.py`) | CPU, 3 oct | Parche versión 1 (saltar el lote) y, desde el 5 de octubre, versión 2 (entrenarlo sin denoising, D24) |
| 12 | Con memoria compartida, las fotos sin oso tumban la carga de datos (`Tensor holds no memory`) | Kaggle, 5 oct | `use_shared_memory: false` |
| 13 | Sin memoria con 16 fotos por GPU: pidió 2.86 GiB con 12.55 GiB ocupados | Kaggle, 5 oct | 8 fotos |
| 14 | Sin memoria con 8 fotos por GPU: pidió 1.43 GiB con 13.82 GiB ocupados | Kaggle, 5 oct | 4 fotos por GPU |
| 15 | En las opciones `-o`, `5e-05` se lee como texto (YAML 1.1) | CPU, 5 oct | Tasa escrita con decimales fijos |

  Seis aparecieron solo en Kaggle, siete solo en las pruebas previas en CPU, uno en los dos sitios y uno leyendo el código. Paddle imprime la memoria en "GB", pero son GiB: 16 fotos × 8 cabezas × 2450 × 2450 consultas × 4 bytes dan exactamente 2.862215 GiB, la cifra del error.

- **Prueba con los pesos COCO sin entrenar** (3 de octubre, 1 T4, tres fotos de entrenamiento): en la foto de iNaturalist detecta `bear` (0.86 la caja más alta). En la de ENA24 con oso, ninguna de las 5 cajas de mayor puntaje es `bear` (la primera es `elephant`, con 0.26). En la de ENA24 sin oso, `bear` con 0.54, una falsa alarma. Es el mismo patrón de YOLO26n sin entrenar: los modelos COCO no conocen la cámara trampa.
- **Parámetros** (configuración de una clase, contados en CPU con PaddleDetection): 22.214 M al entrenar. ResNet18-vd 11.200 M, codificador híbrido 4.965 M, transformer 4.781 M y rama auxiliar (`aux_o2m_head`) 1.268 M. Al detectar se usan unos 20.1 M, porque la rama auxiliar y las cabezas del codificador de los grupos extra de consultas (unos 0.8 M) solo existen en el entrenamiento. Emparejado con YOLO26m (20.35 M).

#### E6v. Corrida corta de verificación (2026-10-05)

- Cuaderno interactivo `rtdetrv3_entorno` en Kaggle. 1 T4, 4 fotos por paso, lr 0.000025 (0.0004 × 4 / 64), precisión completa, semilla 0 con el lanzador y parche versión 1. 3 épocas, con validación en cada una.
- Comando: `entrenar_con_semilla.py RT-DETRv3 0 -c rtdetrv3_r18vd_oso.yml --eval -o epoch=3 save_dir=… log_iter=20`.
- Carga: 2656 imágenes de entrenamiento válidas y 0 descartadas; 598 de validación.
- 664 pasos por época. Las 3 épocas (1992 pasos) caen dentro del calentamiento de 2000 pasos.
- El parche saltó 106 lotes sin cajas en 3 épocas, unos 35 por época: cerca del 11 % de las fotos sin oso de cada época. Por eso se escribió la versión 2.
- Pérdida total: de 52.3 en el primer registro a 19.0 en el último, sin NaN.
- Tiempo: 719 y 710 s por época con la validación; 36.1 minutos en total.
- Memoria: 10 641 MiB como máximo según nvidia-smi (la T4 tiene 15 360). Según PaddleDetection, 10 134 MiB reservados y 8 372 MiB ocupados como máximo (su registro dice "MB", pero divide entre 1024²).
- Validación según PaddleDetection, época por época:

| Época | mAP50-95 | mAP50 | AR (100 detecciones) |
|---|---|---|---|
| 1 | 0.088 | 0.111 | 0.665 |
| 2 | 0.365 | 0.475 | 0.863 |
| 3 | 0.544 | 0.681 | 0.883 |

- Detecciones exportadas: 179 400 con confianza ≥ 0.001 (300 por foto, las 598 fotos). Confianza máxima por foto: mediana 0.32 y máximo 0.69, todavía en calentamiento.
- La evaluación de PaddleDetection dio 23.5 fotos por segundo en la T4, con lotes de 16. No se compara con la velocidad en CPU.
- **Lectura:** solo comprueba que el entorno entrena, evalúa y exporta. No es un resultado: la tasa seguía en calentamiento y el parche era el de la versión 1. Cumple el criterio de "corre" fijado de antemano (D22).
- **Archivos:** no se conservaron. La sesión interactiva se cerró y estas cifras salen de la salida que se copió en la conversación.

#### Sondeo de velocidad (2026-10-05)

- Cuaderno `notebooks/rtdetrv3_sondeo.ipynb`, T4 x2, parche versión 2. Cada configuración entrena 6 minutos, sin validación, con 4 fotos por GPU y la tasa oficial escalada al lote total. Del registro se toman los segundos por paso y la espera de datos, sin los dos primeros registros. La memoria se mide con nvidia-smi cada 15 segundos. Los minutos por época suman 40 s de validación, medidos en E6v.
- Regla fijada antes de ver los números: la configuración más fiel a la receta oficial con la que 100 épocas quepan en 11 horas. Orden de fidelidad: 2 GPU en precisión completa, 1 GPU en precisión completa, 2 GPU en precisión mixta y 1 GPU en precisión mixta.

| Configuración | Lote total | Pasos por época | s por paso | Espera de datos | Fotos por s | min por época | h para 100 épocas | NaN | Memoria máx. (MiB) |
|---|---|---|---|---|---|---|---|---|---|
| 1 GPU, precisión completa | 4 | 664 | 1.034 | 0 % | 3.9 | 12.1 | 20.2 | No | 10 511 |
| 2 GPU, precisión completa | 8 | 332 | 1.465 | 0 % | 5.5 | 8.8 | 14.6 | No | 11 081 y 10 899 |
| 1 GPU, precisión mixta | 4 | 664 | 0.872 | 0 % | 4.6 | 10.3 | 17.2 | No | 11 069 |
| 2 GPU, precisión mixta | 8 | 332 | 1.330 | 0 % | 6.0 | 8.0 | 13.4 | No | 11 801 y 11 235 |

- **Lectura:**
  - Lo que limita es la GPU: la espera de datos es 0 % en las cuatro.
  - Con dos GPU cada época tarda 1.38 veces menos, no la mitad. Cada paso con dos GPU dura unos 0.43 s más que con una, porque las dos se coordinan después de cada paso (pérdidas, gradientes y BatchNorm sincronizada).
  - La precisión mixta acelera poco: 1.19 veces con una GPU y 1.10 con dos. Tampoco ahorra memoria: la softmax de la atención sigue en precisión completa (`paddle/amp/amp_lists.py`).
  - Ninguna configuración cabe en 11 horas, así que la regla no se puede cumplir tal cual. El cuaderno propuso la más rápida (2 GPU, precisión mixta, 13.4 h). Como las dos más rápidas necesitan de todos modos dos sesiones y se diferencian en 1.2 horas, se eligió la más fiel: 2 GPU en precisión completa (D23).
- **GPU:** unos 35 minutos de sondeo más unos 10 de preparación.
- **Archivos:** `docs/modelado/rtdetrv3/sondeo_rtdetrv3.csv` y `sondeo_registros.zip`.

#### E6 y E6b. RT-DETRv3-R18, semillas 0 y 1 (2026-10-05 y 2026-10-06)

- `RUN_ID`: `e6_rtdetrv3r18_s0` y `e6b_rtdetrv3r18_s1`. Cuaderno `notebooks/rtdetrv3_entrenar.ipynb`, T4 x2, en dos cuentas de Kaggle. Entre las dos solo cambian `RUN_ID` y `SEMILLA`.
- Configuración (D23): 2 T4 × 4 fotos, lr 0.00005, precisión completa, BatchNorm sincronizada, 100 épocas con validación en cada una, semilla fijada con el lanzador, parche versión 2 y pesos COCO.
- Comando: `python -m paddle.distributed.launch --devices 0,1 --log_dir <RUN_ID>/entreno/log entrenar_con_semilla.py /tmp/RT-DETRv3 <SEMILLA> -c rtdetrv3_r18vd_oso.yml --eval -o epoch=100 save_dir=<RUN_ID>/entreno log_iter=50`, con `-r …/ultimo/ultimo` en la sesión 2.
- Lanzadas en paralelo el 5 de octubre hacia las 16:15 (hora de Ecuador). La sesión 2 de cada una corrió el 6 de octubre.

| | Sesión 1 | Sesión 2 | Horas de entrenamiento (registro) | min por época, mediana por sesión (rango) | Mejor época (mAP50-95 de PaddleDetection) |
|---|---|---|---|---|---|
| E6 | épocas 1–73 | 74–100 | 10.81 + 4.16 = 14.97 | 8.8 y 9.2 (8.5–9.7) | 85 (0.8307), de la sesión 2 |
| E6b | épocas 1–68 | 69–100 | 10.71 + 4.92 = 15.63 | 9.5 y 9.1 (8.9–9.9) | 44 (0.8270), de la sesión 1 |

- **Fin de cada sesión.** Las sesiones 1 se detuvieron por tiempo antes de las 11 horas. Las sesiones 2 terminaron las 100 épocas (`model_final`). Las tres líneas de error del registro de cada sesión 1 (`C++ Traceback`, `Error Message Summary` y `FatalError: Termination signal is detected by the operating system`) son el aviso de Paddle al recibir la señal de parada que manda el cuaderno. El texto está en `libpaddle.so` de Paddle 3.3.0. En las sesiones 2 no hay ninguna.
- **Reanudación**, verificada en `train_s2.log`. La sesión 2 carga pesos, EMA y optimizador ("Exchange model and ema_model to load" … "Finish resuming model weights", `ppdet/utils/checkpoint.py`, `load_weight`) y empieza desde el paso 0 la época en que se cortó la sesión 1 (la 73 en E6 y la 68 en E6b, contadas desde 0). La tasa sigue en 0.000050, así que no repite el calentamiento. En el CSV no hay salto entre sesiones: 0.828 y 0.828 en E6, y 0.825 y 0.825 en E6b.
- **NaN:** ninguno. El único valor vacío del CSV es `min_epoca` de la época 100, que no tiene una época siguiente con la que medirse.
- **Memoria máxima** (nvidia-smi, sesión 2): 12 055 y 11 135 MiB (E6) y 11 321 y 11 135 MiB (E6b), de 15 360.
- **Curva** (`<RUN_ID>_epocas.csv`, métricas de PaddleDetection):
  - Sube rápido: 0.79 de mAP50-95 en la época 8. Después se aplana. E6 queda entre 0.828 y 0.831 desde la época 57, y E6b entre 0.821 y 0.827 desde la 43.
  - El mAP50 llega antes a su máximo (0.970 en la época 30 de E6 y 0.971 en la 23 de E6b) y termina en 0.962 y 0.963. Con más épocas las cajas ajustan algo mejor y la detección baja un poco. La mejor época se elige por mAP50-95, como en YOLO26.
  - En E6, la época 85 ganó a la 96 y a la 98 por menos de 0.0003. Con una curva plana, la mejor época se decide por el cuarto decimal.
  - La mejor época queda unos 0.002 por encima del promedio de la meseta (0.8307 frente a 0.8291 en E6, y 0.8270 frente a 0.8246 en E6b).
- **GPU:** E6, unas 15.4 horas. E6b, unas 16.1. Son las horas de entrenamiento más unos 13 minutos por sesión de preparación y cierre, estimados.
- **Archivos:** `docs/modelado/rtdetrv3/<RUN_ID>_epocas.csv`, `_best.json` y `_detecciones_val.csv.gz`, y los registros de cada sesión en `docs/modelado/rtdetrv3/<RUN_ID>/`. Los pesos `<RUN_ID>_best.pdparams` (unos 89 MB), fuera del repositorio.

#### Evaluación de E6 y E6b sobre validación (2026-10-06)

- **Herramientas:** `notebooks/evaluar_umbral_yolo26.ipynb` versión 3 (Kaggle, Tesla T4, Ultralytics 8.4.138 y pycocotools 2.0.11) y `scripts/calcular_umbral.py` versión 2 (local, sin cambios). Archivos en `docs/modelado/eval_rtdetrv3/`.
- **Modelos:** E1 y E1b (control), E4 y E4b (YOLO26m, el par emparejado en parámetros) y E6 y E6b (detecciones exportadas, tipo `externo`).
- **Fijado en la celda 0 antes de correrlo:** la regla de D25 con su precisión del 6 de octubre (media de E6 y E6b frente a la de E4 y E4b, en mAP50-95 global de pycocotools, con un margen de 0.015).
- **Detecciones:** YOLO26, de 1018 a 1340 por modelo con confianza ≥ 0.001. RT-DETRv3, 156 160 y 178 231 (hasta 300 por foto). Recall de cajas máximo en ENA24: de 0.969 a 0.988 en YOLO26 y 1.000 en RT-DETRv3.
- **Controles:**
  - Conteos de imágenes, cajas, fuentes y particiones iguales a los del informe de preparación. Para pycocotools, 351 cajas reales, ninguna recortada ni descartada, y ninguna foto con orientación EXIF.
  - E1, E1b, E4 y E4b repiten exactamente septiembre: el umbral A (0.496, 0.611, 0.498 y 0.679) y, con él, las fotos con oso detectadas y las falsas alarmas en ENA24. Con `calcular_umbral.py`, también los umbrales B (0.3629, 0.4608, 0.2559 y 0.5009) y los conteos de las cinco particiones.
  - mAP50 del cuaderno frente a Ultralytics: igual que en septiembre (de −0.0065 a +0.0054 en global y en ENA24, y hasta −0.0152 en iNaturalist).
  - pycocotools sobre las detecciones exportadas frente a PaddleDetection: 0.8308 frente a 0.8307 (E6) y 0.8270 frente a 0.8270 (E6b). +0.0001 en las dos.

**mAP común (pycocotools, y entre paréntesis el cálculo propio del cuaderno):**

| Modelo | mAP50-95 global | mAP50 global | mAP50-95 ENA24 | mAP50-95 iNat | mAP50-95 de la librería |
|---|---|---|---|---|---|
| E1 (YOLO26n) | 0.7494 (0.7519) | 0.9218 | 0.7763 | 0.7290 | 0.759 (Ultralytics) |
| E1b (YOLO26n) | 0.7388 (0.7412) | 0.9178 | 0.7483 | 0.7375 | 0.758 (Ultralytics) |
| E4 (YOLO26m) | 0.7434 (0.7461) | 0.9274 | 0.7526 | 0.7439 | 0.752 (Ultralytics) |
| E4b (YOLO26m) | 0.7468 (0.7495) | 0.9291 | 0.7605 | 0.7446 | 0.755 (Ultralytics) |
| E6 (RT-DETRv3) | 0.8308 (0.8339) | 0.9616 | 0.8318 | 0.8293 | 0.8307 (PaddleDetection) |
| E6b (RT-DETRv3) | 0.8270 (0.8302) | 0.9631 | 0.8237 | 0.8291 | 0.8270 (PaddleDetection) |

- El cálculo propio sale entre 0.0024 y 0.0032 por encima de pycocotools en los seis modelos, porque integra la curva de otra forma y no corta en 100 detecciones por foto. La diferencia es parecida entre arquitecturas, algo mayor en RT-DETRv3, que da más detecciones por foto.
- El de Ultralytics sale entre 0.008 y 0.019 por encima del de pycocotools en YOLO26. Por eso, en la tesis, las cifras de YOLO26 de septiembre y las de la comparación de arquitecturas no se mezclan.

**Regla B** con `calcular_umbral.py` (fotos con oso detectadas · falsas alarmas):

| Modelo | Umbral B | ENA24 | P · R de cajas en ENA24 | iNaturalist | Global | ENA24 de día | ENA24 de noche |
|---|---|---|---|---|---|---|---|
| E1 | 0.3629 | 149/156 · 3/182 | 0.950 · 0.932 | 155/170 · 3/90 | 304/326 · 6/272 | 47/52 · 2/62 | 102/104 · 1/120 |
| E1b | 0.4608 | 149/156 · 6/182 | 0.919 · 0.914 | 149/170 · 4/90 | 298/326 · 10/272 | 48/52 · 4/62 | 101/104 · 2/120 |
| E4 | 0.2559 | 149/156 · 4/182 | 0.899 · 0.932 | 153/170 · 4/90 | 302/326 · 8/272 | 46/52 · 3/62 | 103/104 · 1/120 |
| E4b | 0.5009 | 149/156 · 2/182 | 0.943 · 0.926 | 150/170 · 5/90 | 299/326 · 7/272 | 49/52 · 0/62 | 100/104 · 2/120 |
| E6 | 0.8420 | 149/156 · 3/182 | 0.968 · 0.938 | 161/170 · 1/90 | 310/326 · 4/272 | 48/52 · 3/62 | 101/104 · 0/120 |
| E6b | 0.8213 | 149/156 · 4/182 | 0.962 · 0.938 | 155/170 · 2/90 | 304/326 · 6/272 | 48/52 · 3/62 | 101/104 · 1/120 |

Las dos semillas de RT-DETRv3 cumplen las dos metas de recall con falsas alarmas por debajo del 10 %. Su umbral mínimo por falsas alarmas es 0.075 y 0.119, muy por debajo del elegido.

**Lectura:**
- **mAP50-95:** RT-DETRv3 supera a YOLO26m por 0.084 (medias de 0.8289 y 0.7451), más de cinco veces el margen de lectura, y en las dos fuentes (+0.07 en ENA24 y +0.085 en iNaturalist). Sus dos semillas difieren en 0.004.
- **mAP50:** la distancia es menor (0.962 frente a 0.928). RT-DETRv3 detecta algo más, pero sobre todo ajusta mejor las cajas.
- **Regla B en ENA24:** empate. Con el recall por imagen que fija la regla (149/156), las falsas alarmas de RT-DETRv3 (3 y 4 de 182) quedan dentro del rango de los seis YOLO26 de septiembre (de 2 a 9). Lo mismo de día (48/52) y de noche (101/104). Las cajas son más precisas: 0.96 y 0.97, frente a 0.90 a 0.95.
- **Regla B en iNaturalist:** indicio a favor de RT-DETRv3. E6 detecta 161 de 170 con 1 falsa alarma, más que cualquiera de los seis YOLO26 (de 149 a 158, con 3 a 6). E6b detecta 155, con 2. Los intervalos se solapan. Es la partición donde YOLO26 fallaba con osos tapados o con poca visibilidad.
- **Umbral:** el de RT-DETRv3 (0.82 y 0.84) es mucho más alto que el de YOLO26 (de 0.26 a 0.50). Las confianzas de las dos arquitecturas no se comparan, y cada modelo lleva su umbral.
- **Modelo de la aplicación:** D19 no cambia por ahora. En la métrica principal RT-DETRv3 empata, falta su velocidad en CPU y necesitaría otro Python en el equipo del usuario. Se decide con el director (pregunta 24).
- **Regla de D25:** se cumple. Condición 1: mejores épocas 85 y 44. Condición 2: +0.0838 frente a un mínimo de 0.015. Se entrena E7.
- **Salvedades:**
  - Todo es validación: el umbral y la mejor época de cada modelo se eligieron con estas mismas fotos.
  - Las recetas son distintas. En 100 épocas, RT-DETRv3 actualizó sus pesos unas 33 200 veces, con lotes de 8 fotos. YOLO26m, unas 4 200, con 64 fotos por actualización, porque Ultralytics acumula gradientes (`engine/trainer.py`).
  - La mejor época de RT-DETRv3 salió de una meseta, lo que le da una ventaja de unos 0.002 sobre su promedio. YOLO26m casi no la tiene, porque su mejor época fue la última.
  - YOLO26m no había convergido a las 100 épocas. Para eso es E7.

#### E7. YOLO26m con 200 épocas (`e7_m_deg0_s0`, regla de D25)

- Cuaderno `notebooks/entrenar_yolo26.ipynb` versión 3: `MODEL = yolo26m.pt`, `DEGREES = 0`, `SEED = 0`, `EPOCHS = 200`, `FUENTE = "ambas"` y `patience=EPOCHS`. El resto, como E4.
- Entorno: Kaggle, Tesla T4 (una de dos), Python 3.12.13, torch 2.10.0+cu128, Ultralytics 8.4.138 y albumentations 2.0.8. Es el entorno de septiembre, no la imagen que vio el cuaderno de RT-DETRv3 el 3 de octubre.
- Optimizador elegido por `auto`: AdamW, lr 0.002, momentum 0.9 (8400 iteraciones nominales).
- 200 épocas hechas. 98.6 s por época, 328.5 minutos de entrenamiento y 335.6 minutos la celda. GPU: unas 5.7 horas.
- Terminó el 7 de octubre. Revisada y evaluada esa noche (las tres secciones siguientes).

#### E7: curva, mejor época y tiempo (2026-10-07)

- Archivos: `docs/modelado/e7_m_deg0_s0_results.csv`, `_args.yaml` y `_val_por_particion.csv`. Pesos `e7_m_deg0_s0_best.pt` en `yolodeteccionoso` (carpeta `e7_m_deg0_s0/`).
- 200 épocas sin incidentes. Tiempo: la primera época, 128.9 s; las demás, de 96.6 a 100.5 s (98.4 de mediana; 96.8 con Mosaic apagado). 328.5 minutos de entrenamiento.
- Tasa de aprendizaje: baja en línea recta desde 0.002 hasta 0.00003 en la época 200, y desde la época 4 coincide exactamente con la fórmula de Ultralytics. En la época 100, E7 tenía 0.00102, mientras que E4 terminaba con 0.00004.
- **Mejor época: la 165** (mAP50-95 0.7631, mAP50 0.9468). Última: 0.7531. El mAP50 máximo, 0.9479, está en la 164.
- mAP50-95 medio por tramos de 20 épocas:

| Épocas | 81–100 | 101–120 | 121–140 | 141–160 | 161–180 | 181–200 |
|---|---|---|---|---|---|---|
| mAP50-95 | 0.720 | 0.733 | 0.738 | 0.747 | 0.754 | 0.754 |

- **Meseta:** de la época 166 a la 200, media de 0.754 (entre 0.750 y 0.758). Desde la 157, todas las épocas quedan a 0.015 o menos de la mejor.
- La época 165 queda 0.009 por encima de la media de sus diez vecinas (0.754). Es una ventaja de elección mayor que la de RT-DETRv3 (0.002).
- **Pérdidas de validación:** la de caja toca su mínimo en la época 169 (0.758) y la L1 en la 172 (0.0128), y después quedan planas. La de clasificación toca su mínimo en la 134 (0.490) y sube hasta 0.589 en la 200, mientras la de entrenamiento sigue bajando. Es la señal leve de sobreajuste en la clasificación que ya se vio en E1 y E1b, algo más marcada, y el mAP no se resiente.
- **Mosaic apagado** (épocas 191 a 200): las pérdidas de entrenamiento caen de golpe (caja de 0.587 a 0.464 y clasificación de 0.346 a 0.193, en medias de diez épocas), pero la validación no mejora: el mAP50-95 queda igual (0.754), el mAP50 baja 0.004 y las pérdidas de validación suben un poco.
- Tres caídas puntuales al principio (épocas 13, 23 y 45), cada una recuperada en la época siguiente.
- En la época 100, E7 da 0.743 y E4 terminó en 0.752. No se comparan: por la tasa de aprendizaje, son momentos distintos del entrenamiento.
- Validación con `best.pt` (celda 5, Ultralytics):

| Partición | P | R | mAP50 | mAP50-95 | mAP50-95 de E4 / E4b |
|---|---|---|---|---|---|
| Global (598) | 0.954 | 0.883 | 0.944 | 0.763 | 0.752 / 0.755 |
| ENA24 (338) | 0.956 | 0.936 | 0.958 | 0.784 | 0.767 / 0.765 |
| iNaturalist (260) | 0.913 | 0.887 | 0.924 | 0.743 | 0.746 / 0.755 |

- Frente a la media de E4 y E4b: +0.0095 en global, +0.018 en ENA24 y −0.007 en iNaturalist. Ninguna diferencia se interpreta (márgenes de 0.015 en global y de 0.03 por fuente).
- **Lectura:** medium se estabiliza con 200 épocas. Su meseta (0.754) está al nivel en que terminaron E4 y E4b, así que entrenar el doble no subió el techo de una forma que se distinga del azar. Lo que le da algo más a E7 es sobre todo la época 165.
- Verificado en el código de Ultralytics 8.4.138 (`ESTADO_PROYECTO.md`, sección 7): `best.pt` se elige solo por mAP50-95 y, si dos épocas empatan, se queda con la más tardía; la tasa baja en línea recta a lo largo de las épocas configuradas; Mosaic se apaga en la época 191; `time` es acumulado e incluye la validación; `l1_loss` aparece porque YOLO26 no usa DFL.

#### Evaluación de E7 sobre validación y reglas de después de E7 (2026-10-07)

- **Herramientas:** `notebooks/evaluar_umbral_yolo26.ipynb` versión 3 (Kaggle, Tesla T4, imagen nueva: Python 3.13.15, torch 2.11.0+cu128, Ultralytics 8.4.138, pycocotools 2.0.11) y `scripts/calcular_umbral.py` versión 2 (local). Archivos en `docs/modelado/eval_e7/`.
- **Modelos:** E1 y E1b (control), E4 y E4b, E7 (de la versión nueva de `yolodeteccionoso`) y E6 y E6b (detecciones exportadas).
- **Controles:**
  - E1 y E1b repiten septiembre: umbral A de 0.496 y 0.611, con 144 y 147 fotos con oso y 3 y 5 falsas alarmas en ENA24. E4 y E4b, también.
  - RT-DETRv3 frente a PaddleDetection: +0.0001 en las dos semillas.
  - Los seis modelos del 6 de octubre repiten al cuarto decimal su mAP común (global, ENA24 e iNaturalist) y los umbrales y conteos de la regla B en las cinco particiones.
  - E7 frente a Ultralytics, comparado a mano con `e7_m_deg0_s0_val_por_particion.csv`: mAP50 −0.0063 en global, +0.0080 en ENA24 y −0.0109 en iNaturalist. El +0.0080 pasa un poco el máximo visto hasta ahora en global y ENA24 (0.0065), con el mismo patrón. En mAP50-95, pycocotools da 0.0152 menos que Ultralytics (el rango de YOLO26 es de 0.008 a 0.019) y el cálculo propio del cuaderno, 0.0028 más (rango de 0.0024 a 0.0032).
- **Umbrales de E7:** regla A 0.7191 (recall de cajas máximo en ENA24: 0.981), regla B 0.4552 (la fija el recall por imagen) y umbral mínimo por falsas alarmas 0.0510. Cumple las dos metas de recall con falsas alarmas por debajo del 10 %.

**mAP común (pycocotools; entre paréntesis, el cálculo propio del cuaderno):**

| Modelo | mAP50-95 global | mAP50 global | mAP50-95 ENA24 | mAP50-95 iNat | mAP50-95 de la librería |
|---|---|---|---|---|---|
| E4 (YOLO26m, 100 épocas) | 0.7434 (0.7461) | 0.9274 | 0.7526 | 0.7439 | 0.752 (Ultralytics) |
| E4b (YOLO26m, 100 épocas) | 0.7468 (0.7495) | 0.9291 | 0.7605 | 0.7446 | 0.755 (Ultralytics) |
| E7 (YOLO26m, 200 épocas) | 0.7478 (0.7506) | 0.9335 | 0.7656 | 0.7400 | 0.763 (Ultralytics) |
| E6 (RT-DETRv3) | 0.8308 (0.8339) | 0.9616 | 0.8318 | 0.8293 | 0.8307 (PaddleDetection) |
| E6b (RT-DETRv3) | 0.8270 (0.8302) | 0.9631 | 0.8237 | 0.8291 | 0.8270 (PaddleDetection) |

ENA24 de día y de noche (pycocotools):

| Modelo | mAP50-95 de día | mAP50-95 de noche | mAP50 de día | mAP50 de noche |
|---|---|---|---|---|
| E4 | 0.747 | 0.758 | 0.943 | 0.957 |
| E4b | 0.781 | 0.755 | 0.990 | 0.952 |
| E7 | 0.748 | 0.778 | 0.943 | 0.975 |
| E6 | 0.813 | 0.843 | 0.978 | 0.974 |
| E6b | 0.806 | 0.836 | 0.966 | 0.975 |

**Regla B** (fotos con oso detectadas · falsas alarmas):

| Modelo | Umbral B | ENA24 | P · R de cajas en ENA24 | iNaturalist | Global | ENA24 de día | ENA24 de noche |
|---|---|---|---|---|---|---|---|
| E4 | 0.2559 | 149/156 · 4/182 | 0.899 · 0.932 | 153/170 · 4/90 | 302/326 · 8/272 | 46/52 · 3/62 | 103/104 · 1/120 |
| E4b | 0.5009 | 149/156 · 2/182 | 0.943 · 0.926 | 150/170 · 5/90 | 299/326 · 7/272 | 49/52 · 0/62 | 100/104 · 2/120 |
| E7 | 0.4552 | 149/156 · 4/182 | 0.956 · 0.944 | 153/170 · 4/90 | 302/326 · 8/272 | 47/52 · 3/62 | 102/104 · 1/120 |
| E6 | 0.8420 | 149/156 · 3/182 | 0.968 · 0.938 | 161/170 · 1/90 | 310/326 · 4/272 | 48/52 · 3/62 | 101/104 · 0/120 |
| E6b | 0.8213 | 149/156 · 4/182 | 0.962 · 0.938 | 155/170 · 2/90 | 304/326 · 6/272 | 48/52 · 3/62 | 101/104 · 1/120 |

**Reglas de después de E7 (ficha D25), aplicadas tal como se fijaron:**
1. E7 se evaluó igual que los demás modelos, con E1 y E1b de control, y los controles pasaron.
2. E7 frente a la media de RT-DETRv3 (0.8289): 0.0811 por debajo, más que el margen de 0.015. Se lee que la ventaja de RT-DETRv3 no venía solo de que medium no hubiera convergido. Frente a la media de E4 y E4b (0.7451): +0.0027, por debajo del margen; 100 épocas más no dan una ganancia que se distinga del azar. La distancia con RT-DETRv3 pasa de 0.0838 a 0.0811.
3. **E7b no se entrena:** E7 queda a 0.081 de RT-DETRv3, más del límite de 0.03. Se declara que E7 tiene una sola semilla.
4. La mejor época fue la 165, no la última, así que no hay nada que declarar sobre la convergencia.
5. El protocolo principal sigue en 100 épocas, y E7 es un punto de comparación adicional.

**Lectura:**
- Con la regla B, E7 se comporta como E4 en las cinco particiones. Sus cajas son algo más precisas que las de E4 y E4b (P de cajas en ENA24 de 0.956, frente a 0.899 y 0.943) y se acercan a las de RT-DETRv3 (0.962 y 0.968).
- En iNaturalist sigue el indicio a favor de RT-DETRv3 (161 y 155 fotos, frente a 153 de E7), con intervalos solapados.
- D19 no cambia. E7 no se midió en CPU: tiene la misma red que E4 (183 ms por foto).
- **¿Es el resultado esperado?** Está bien medido (mismos datos, misma división, mismo evaluador y controles que pasan), pero no es el que predecían las fuentes:
  - En COCO, YOLO26m (53.1 de mAP50-95, Tabla 2 del marco) supera a RT-DETRv3-R18 (48.1 según su README).
  - El estudio [39] del apartado 1.5.2 encontró a RT-DETR (el original) por debajo de YOLOv8 en mAP50 (0.84 frente a 0.89) y sin ninguna detección en una escena nocturna. Aquí RT-DETRv3 tiene más mAP50 (0.962 frente a valores de 0.927 a 0.934 en YOLO26m). De noche, en ENA24, empata en detección por imagen (101 de 104 fotos, frente a 100 a 103) y tiene más mAP50-95 (0.84 frente a valores de 0.755 a 0.778).
  - No indica un error: son otras versiones y otros datos, y en [39] el caso nocturno es una sola escena. El capítulo 3 tiene que discutirlo.
- **Comprobación pendiente** (pregunta 33): RT-DETRv3 produce 300 cajas por foto (con confianza ≥ 0.001 quedan entre 261 y 298 de media) y pycocotools usa hasta 100, las de mayor confianza. YOLO26 da unas 2 por foto. En el mAP de COCO, las cajas de confianza baja pueden sumar aciertos al final de la curva y casi no restan: solo bajan la precisión de los aciertos con confianza todavía menor. No se sabe cuánta de la ventaja de 0.08 viene de ahí. No afecta a la regla B, que solo usa las cajas por encima del umbral.
- **Salvedades:**
  - Todo es validación.
  - E7 tiene una sola semilla, y su mejor época sobresale 0.009 sobre su meseta. Si esa época tuvo algo de suerte, E7 estaría todavía más lejos de RT-DETRv3.
  - Las recetas siguen siendo distintas: E7 actualizó sus pesos unas 8 400 veces, con 64 fotos por actualización; RT-DETRv3, unas 33 200 en 100 épocas, con 8 fotos. E7 responde a la duda de la convergencia, no a la de la receta.

#### Velocidad de RT-DETRv3 en CPU (2026-10-07)

- **Herramienta:** `scripts/medir_velocidad_cpu_rtdetrv3.py` (nuevo), en el equipo local (AMD Ryzen 5 3600, 6 núcleos y 12 hilos, Windows), con el Python 3.12.9 de `C:\Users\Martin\venv_paddle`: PaddlePaddle 3.3.0 para CPU y las 67 versiones de `requisitos_rtdetrv3.txt`. Código oficial en el commit `349e7d9`, con el parche de D24, que no actúa al detectar.
- **Entorno local:** creado con `py -3.12 -m venv` y `pip install --only-binary=:all: -r docs\modelado\rtdetrv3\requisitos_rtdetrv3.txt paddlepaddle==3.3.0`. Todo tenía rueda para Windows en PyPI y `pip check` salió limpio.
- **Protocolo**, el de YOLO26 del 30 de septiembre:
  - Las mismas 100 fotos, tomadas de `velocidad_cpu_e1_n_deg0_s0.csv` en su orden (el sorteo con la semilla 0 dio las mismas), tras 10 de calentamiento, una por una.
  - Con la librería de RT-DETRv3, en modo dinámico y sin exportar el modelo: el mismo código que produjo las detecciones de validación. Preproceso del `TestReader` oficial (640 × 640 sin conservar la proporción).
  - 8 hilos, como Ultralytics con YOLO26. Paddle trae 1 por defecto, y `libiomp5md.dll` pasó de 1 a 8. oneDNN sin activar, que es como viene Paddle (activarlo no cambió el tiempo de una convolución en una prueba en Linux).
  - Umbral de la regla B de E6: 0.842.
- **Control:** la confianza máxima de cada foto coincide con la de la evaluación en GPU (`eval_e7/umbral_imagenes.csv`): diferencia mediana de 0.0000 y máxima de 0.0003, sin ninguna foto por encima de 0.01. Los pesos y el preproceso son los de la evaluación.
- **Resultados** (E6, `e6_rtdetrv3r18_s0_best.pdparams`):

| Tiempo por foto (ms) | Mediana | p95 | Máximo |
|---|---|---|---|
| Total, ENA24 | 1417.7 | 1458.9 | 1490.4 |
| Total, iNaturalist | 1398.0 | 1444.1 | 1449.8 |
| Total, todas | 1410.0 | 1450.1 | 1490.4 |
| Lectura del JPEG | 22.6 | 36.5 | 81.0 |
| Preproceso | 5.0 | 6.1 | 7.1 |
| Red, sin posproceso | 1378.0 | 1420.7 | 1454.3 |
| Posproceso | 0.7 | 0.8 | 1.0 |

  - Carga del modelo: 1.49 s; primera foto: 1.52 s.
  - RAM (RSS): 21 MB al arrancar, 327 tras importar, 427 con el modelo cargado y 460 como máximo durante la medición. Pico del proceso (Windows): 614 MB.
  - 56 de las 100 fotos tienen alguna detección con confianza ≥ 0.842. La red entrega siempre 300 cajas.

Comparación con YOLO26 (mismas fotos, mismo protocolo):

| Modelo | Total, mediana (p95) | Red, mediana | Pico de RAM |
|---|---|---|---|
| E1 YOLO26n | 51.9 ms (73.1) | 34.4 ms | 412 MB |
| E3 YOLO26s | 81.8 ms (108.4) | 67.6 ms | 492 MB |
| E4 YOLO26m | 183.1 ms (225.8) | 169.3 ms | 597 MB |
| E6 RT-DETRv3-R18 | 1410.0 ms (1450.1) | 1378.0 ms | 614 MB |

- **Lectura:**
  - No cumple la meta de menos de 1 s por foto: las 100 fotos pasan de 1.33 s. Cumple la de RAM, con un pico casi igual al de YOLO26m.
  - Frente a YOLO26m, con los mismos parámetros, es unas 8 veces más lento (7.7 en el total y 8.1 en la red). Frente a E1, unas 27 veces en el total.
  - Una carpeta de 10 000 fotos tardaría unas 3.9 horas con RT-DETRv3 y unos 9 minutos con E1.
  - Casi todo el tiempo es la red: la lectura y el preproceso suman unos 28 ms.
- **Salvedad:** la diferencia mezcla arquitectura y librería (Paddle en modo dinámico frente a PyTorch con Ultralytics, que además prepara la red: fusiona capas y elige el formato de memoria). Los GFLOPs publicados son del mismo orden (60 de RT-DETRv3-R18 según su README y 68.1 de YOLO26m según Ultralytics), aunque puede que no se cuenten igual. Ninguno de los dos se midió en un formato optimizado (exportado, ONNX u OpenVINO). Se declara así.
- **Indicio, sin confirmar en el equipo del estudiante:** en el entorno de Claude (2 núcleos, 2 hilos, pesos aleatorios), el tiempo de RT-DETRv3 se reparte así: backbone ResNet18, 57 %; codificador híbrido, 22 %; decodificador, 21 %; cabeza y posproceso, 0.1 %. Lo más lento es la parte convolucional, no la atención. Si se confirma con 8 hilos en el Ryzen, buena parte de la diferencia con YOLO26m vendría de cómo Paddle ejecuta las convoluciones en CPU en modo dinámico.
- **Decisión:** D19 se mantiene (revisión del 7 de octubre de la ficha). RT-DETRv3 queda como arquitectura de comparación.
- **Archivos:** `docs/modelado/velocidad_cpu_e6_rtdetrv3r18_s0.csv`.

GPU consumida en RT-DETRv3: unas 4 horas hasta el lanzamiento de E6 (entorno, E6v y sondeo), unas 15.4 en E6 y unas 16.1 en E6b. En E7, unas 5.7. E7b no se entrenó.

### Comprobación de las cajas por foto (pregunta 33, 2026-11-15)

- **Objetivo:** saber si la ventaja de RT-DETRv3 en mAP50-95 de validación (+0.084 sobre YOLO26m, pycocotools) viene del número de cajas por foto. RT-DETRv3 entrega 300 por foto y pycocotools usa las 100 de mayor confianza; YOLO26 da unas 2. En el mAP de COCO, las cajas de confianza baja pueden sumar aciertos al final de la curva y casi no restan.
- **Regla, fijada el 7 de octubre antes de calcular (ficha D26):** con las 3 cajas de mayor confianza por foto, si la media de E6 y E6b en mAP50-95 global supera a la de E4 y E4b por más de 0.015, la ventaja no viene del número de cajas. Si no, la comparación se reporta con el mismo k para todos y se declara. E7 se informa aparte.
- **Herramientas:**
  - `notebooks/evaluar_umbral_yolo26.ipynb` versión 4 (Kaggle): la versión 3 más una celda final que guarda todas las detecciones de los modelos de Ultralytics desde 0.001, sin redondear, en `detecciones_completas.csv.gz`, y comprueba que el archivo se lea de vuelta idéntico.
  - `scripts/comprobar_cajas_por_foto.py` versión 1.1 (local, sin GPU, con el Python de `venv_paddle`): recalcula con pycocotools el mAP con `params.maxDets = [1, 3, 10, 100]` y aplica la regla.
  - Archivos en `docs/modelado/eval_p33/`.
- **Incidencia, antes de ver ninguna cifra por k:**
  - El primer diseño leía YOLO26 desde `umbral_detecciones.csv.gz` (confianza ≥ 0.01, 4 decimales). Con k = 100, el control (repetir `map_comun.csv`, con una tolerancia de 0.005 fijada antes) no pasó: en YOLO26 el mAP50-95 global salía entre 0.006 y 0.010 por debajo del cuaderno, y el mAP50 hasta 0.020. RT-DETRv3, con su archivo completo, lo repetía exacto.
  - Causa, medida: a YOLO26 le faltan las cajas de confianza entre 0.001 y 0.01 (entre el 51 y el 60 % de las suyas), y algunas son aciertos. El redondeo a 4 decimales no explica la diferencia: en RT-DETRv3 mueve el mAP50-95 0.0005 como mucho.
  - Se añadió la celda al cuaderno, se volvió a correr la evaluación y la lectura principal pasó a usar las detecciones completas de todos los modelos. Se conservó la variante con solo las cajas ≥ 0.01 para todos. Las tolerancias de los dos controles quedaron en 0.0005, fijadas antes de ver resultados por k.
  - La versión 1 del script no encontraba las detecciones de RT-DETRv3, que el estudiante guarda en una subcarpeta por corrida; la 1.1 las busca también ahí.
- **Detecciones** (validación, confianza ≥ 0.001): YOLO26, de 1018 a 1393 por modelo (de 1.7 a 2.3 por foto de media; máximo de 20 a 36 en una foto). RT-DETRv3, 156 160 y 178 231 (261 y 298 por foto de media; máximo 300).
- **Controles:**
  1. La corrida del cuaderno versión 4 repite la del 7 de octubre: 35 cifras de mAP (siete modelos, cinco particiones), diferencia máxima 0. También los controles de su sección 8: E1 y E1b frente a septiembre ("igual") y RT-DETRv3 frente a PaddleDetection (+0.0001).
  2. Con k = 100 el script repite `map_comun.csv` en los siete modelos y en global, ENA24 e iNaturalist: diferencia máxima 0.
  3. Internos del script: con k = 100, la lectura de la matriz de precisión repite `summarize()`; con k = 3, quitar a mano las cajas sobrantes de cada foto da lo mismo que `maxDets = 3`.
  4. Por otra vía, en el entorno de Claude (Linux, Python 3.12.3, numpy 1.26.4 y pycocotools 2.0.11): un cálculo del AP de COCO escrito desde cero, sin pycocotools, repite a pycocotools con una diferencia de 2e-16, y repite al cuarto decimal las cifras del estudiante en RT-DETRv3 (48 cifras) y en la variante. Las de YOLO26 con detecciones completas no se repitieron fuera de su equipo.

**mAP50-95 global con k cajas por foto** (pycocotools):

| Modelo | k = 1 | k = 3 | k = 10 | k = 100 (estándar, = cuaderno) |
|---|---|---|---|---|
| E1 (YOLO26n) | 0.7003 | 0.7438 | 0.7497 | 0.7494 |
| E1b (YOLO26n) | 0.6874 | 0.7352 | 0.7389 | 0.7388 |
| E4 (YOLO26m) | 0.6949 | 0.7391 | 0.7432 | 0.7434 |
| E4b (YOLO26m) | 0.6962 | 0.7429 | 0.7460 | 0.7468 |
| E7 (YOLO26m, 200 épocas) | 0.6884 | 0.7441 | 0.7477 | 0.7478 |
| E6 (RT-DETRv3) | 0.7693 | 0.8232 | 0.8300 | 0.8308 |
| E6b (RT-DETRv3) | 0.7642 | 0.8195 | 0.8265 | 0.8270 |

**mAP50 global con k cajas por foto:**

| Modelo | k = 1 | k = 3 | k = 10 | k = 100 |
|---|---|---|---|---|
| E1 | 0.8592 | 0.9180 | 0.9221 | 0.9218 |
| E1b | 0.8537 | 0.9098 | 0.9180 | 0.9178 |
| E4 | 0.8678 | 0.9181 | 0.9275 | 0.9274 |
| E4b | 0.8765 | 0.9254 | 0.9291 | 0.9291 |
| E7 | 0.8615 | 0.9292 | 0.9336 | 0.9335 |
| E6 | 0.8950 | 0.9510 | 0.9619 | 0.9616 |
| E6b | 0.8927 | 0.9568 | 0.9623 | 0.9631 |

**Media de RT-DETRv3 (E6, E6b) menos media de YOLO26m (E4, E4b):**

| | k = 1 | k = 3 | k = 10 | k = 100 |
|---|---|---|---|---|
| mAP50-95 global | +0.0712 | **+0.0804** | +0.0837 | +0.0838 |
| mAP50 global | +0.0217 | +0.0322 | +0.0338 | +0.0341 |
| mAP50-95 ENA24* | +0.068 | +0.074 | +0.071 | +0.071 |
| mAP50-95 iNaturalist* | +0.069 | +0.079 | +0.085 | +0.085 |
| Variante (todos ≥ 0.01), mAP50-95 global | +0.0746 | +0.0854 | +0.0919 | +0.0922 |
| Variante (todos ≥ 0.01), mAP50 global | +0.0258 | +0.0380 | +0.0430 | +0.0430 |

\* Calculadas con las cifras de 4 decimales de la salida; las exactas están en `cajas_por_foto.csv`.

**Cajas que quedan con cada k** (validación, 598 fotos):

| Modelo | k = 1 | k = 3 | k = 10 | k = 100 | Todas |
|---|---|---|---|---|---|
| E1 | 370 | 684 | 930 | 1018 | 1018 |
| E1b | 401 | 756 | 1034 | 1076 | 1076 |
| E4 | 402 | 799 | 1131 | 1201 | 1201 |
| E4b | 412 | 861 | 1276 | 1340 | 1340 |
| E7 | 411 | 857 | 1283 | 1393 | 1393 |
| E6 | 598 | 1794 | 5980 | 59 786 | 156 160 |
| E6b | 598 | 1794 | 5980 | 59 800 | 178 231 |

**Lectura con la regla de D26:** con k = 3, mAP50-95 global de 0.8232 (E6), 0.8195 (E6b), 0.7391 (E4) y 0.7429 (E4b). Media de RT-DETRv3 0.8214 y de YOLO26m 0.7410: **+0.0804**, más que el margen de 0.015. La ventaja de RT-DETRv3 no viene del número de cajas por foto. La variante da +0.0854: la misma lectura. E7, aparte: 0.7441 con k = 3; RT-DETRv3 queda +0.0773.

**Otras lecturas:**
- Con una sola caja por foto, RT-DETRv3 sigue 0.071 por encima en mAP50-95. La ventaja está en el ajuste de las cajas, como ya indicaba que la distancia fuera mayor en mAP50-95 que en mAP50.
- Con k = 3 el tope es el mismo, pero RT-DETRv3 lo llena en todas las fotos (1794 cajas) y YOLO26m no (799 y 861). Con k = 1 ninguno pasa de una caja por foto, y la diferencia sigue en 0.071.
- En mAP50, parte de la ventaja sí depende de las cajas extra: de +0.034 (k = 100) a +0.022 (k = 1). Informativo; la regla es sobre mAP50-95.
- Las cajas de confianza baja ayudan más a YOLO26 que a RT-DETRv3. Quitando las de confianza < 0.01, YOLO26m baja de 0.7451 a 0.7363 en mAP50-95 (y de 0.9282 a 0.9191 en mAP50), y RT-DETRv3 de 0.8289 a 0.8285. Las 300 cajas por foto no inflan el mAP de RT-DETRv3; la preocupación de la pregunta 33 era la contraria.
- El mAP no siempre sube con k: E1 da 0.7497 con k = 10 y 0.7494 con k = 100. Las cajas que entran pueden tener más confianza que aciertos de otras fotos y bajarles la precisión.

**Consecuencia:** la comparación de arquitecturas del capítulo 3 se reporta con el mAP estándar de pycocotools (k = 100), y esta comprobación va como prueba de robustez.

**Salvedades:**
- Todo es validación, y la mejor época y el umbral de cada modelo se eligieron con estas fotos.
- Con k < 100 el mAP no es el estándar de COCO: solo sirve para esta comprobación.
- La comprobación responde a la duda del número de cajas, no a la de la receta (lotes de 8 fotos frente a 64 y más actualizaciones de pesos en RT-DETRv3).
- E7 tiene una sola semilla.

**Archivos:** `docs/modelado/eval_p33/` (las salidas del cuaderno versión 4, `cajas_por_foto.csv` y `salida_cajas_por_foto.txt`).

### Evaluación final: protocolo y primer script (2026-11-18)
 
- **Protocolo:** ficha D27 en `registro_decisiones.md`, escrita y en git antes de tocar prueba (commit `95f5d13`, 18 de noviembre a las 16:22:17 −05:00, con `docs/modelado/eval_final/umbrales_congelados.csv`).
  - 13 modelos (sin E2), cada uno con su umbral B de validación, copiado por script de los tres `umbral_opcion_b.csv` de origen (septiembre, `eval_coco_ablacion` y `eval_e7`).
  - Comprobado al copiarlos: E1, E1b, E4 y E4b tienen el mismo umbral en todos los archivos donde aparecen.
  - Resultado principal: E1 en ENA24 de prueba con 0.3629.
  - Decide además: WCS como evaluación externa, el 92.6 % de [4] solo como contexto, los opcionales descartados y RT-DETRv3 exportado en el equipo local.
- **`calcular_umbral.py` versión 3:** el modo de la evaluación final, con los controles del punto 7 de D27. Pruebas:
  - Con los archivos de validación de septiembre, de la ablación y de `eval_p33`, la versión 2 repite exactamente los tres `umbral_opcion_b.csv` de origen (en septiembre solo cambia el redondeo del umbral A, como se esperaba). La versión 3, en el modo de la versión 2, repite byte a byte las salidas y la pantalla de la versión 2, con Python 3.14.6 y pandas 2.3.3 y 3.1.1.
  - En el equipo del estudiante (Python 3.14.2, pandas 3.0.0) repite `eval_e7/umbral_opcion_b.csv`.
  - Corrida simulada: validación real de las tres evaluaciones (13 modelos) y prueba sintética con los conteos del informe de preparación.
    - Los controles pasan.
    - La regla B de prueba, recalculada por otra vía en los 13 modelos y las cinco particiones, coincide.
    - La validación recalculada repite los tres archivos de origen en doce columnas, intervalos incluidos.
    - Pandas 2.3.3 y 3.1.1 dan salidas idénticas.
  - Caminos de fallo, todos detenidos sin mostrar prueba:
    - un umbral de validación que cambia;
    - un modelo ausente;
    - el mAP de validación que se aparta 0.001;
    - una foto de prueba de menos (este último se detiene aunque se usen las dos opciones de seguir);
    - salidas que ya existen;
    - archivos de origen que no se encuentran.
    Con `--aceptar-diferencias` y `--permitir-ausentes` sigue, y lo deja escrito.
- **Hallazgo:** la confianza máxima por foto de validación (4 decimales) cambia 0.0001 entre el entorno de septiembre y el del 15 de noviembre en E1b (2 fotos), E4 (1) y E4b (1). E1 no cambia, y la ablación (2 de octubre) repite septiembre. No cambió ningún umbral ni ningún conteo. El control 2 lo informa, y solo se detiene si cambia un umbral o un conteo (D27, punto 8).
- **El conjunto de prueba sigue sin tocarse.**

### Evaluación final: exportación local de RT-DETRv3 (2026-11-20)

- **Herramienta:** `scripts/exportar_rtdetrv3.py` versión 1, en el equipo local (AMD Ryzen 5 3600, Windows) con el Python 3.12.9 de `venv_paddle`: PaddlePaddle 3.3.0 para CPU, numpy 1.26.4, OpenCV 4.5.5, pandas 3.0.6 y pycocotools 2.0.11. Código oficial en el commit `349e7d9`, con el parche de D24, que no actúa al detectar. 8 hilos.
- **Qué hace:** antes de cargar la red, comprueba las fotos y los archivos de referencia; después exporta validación en CPU y aplica el control 7.3 de D27; solo si pasa, exporta prueba y WCS, sin calcular ninguna métrica. La conversión es la de la sección 7 de `rtdetrv3_entrenar.ipynb`.
- **Pruebas antes de entregarlo** (Linux, Python 3.12.13, Paddle 3.3.0 para CPU y las 67 versiones):
  - Datos sintéticos, con una "exportación de GPU" hecha con `tools/eval.py` y la conversión del cuaderno: la corrida completa, la reanudación tras un corte, `--solo-control`, `--sobrescribir` y los caminos de fallo, que se detienen sin abrir prueba. La exportación del script repite la de `tools/eval.py` con 0.000003 o menos.
  - Archivos reales: las exportaciones de GPU de E6 y E6b (156 160 y 178 231 filas, cuya confianza máxima por foto repite `eval_p33/umbral_imagenes.csv`), `map_comun.csv`, `umbrales_congelados.csv` y las tablas de WCS (462 fotos).
- **Corrida con E6** (20 de noviembre, 14:44):
  - Comprobaciones previas: 598 fotos de validación (338 de ENA24 y 260 de iNaturalist, 326 con oso y 351 cajas), 578 de prueba (solo por el nombre) y 462 de WCS. La exportación de GPU, evaluada por el script, repite `map_comun.csv` exactamente (0.830843 y 0.961638).
  - Validación: 598 fotos en 17.2 minutos (mediana de 1.71 s por foto), todas con 300 cajas y del mismo tamaño que con PIL.

| Control (D27, punto 7.3) | Resultado | Límite | Lectura |
|---|---|---|---|
| Confianza máxima por foto, CPU frente a GPU | Mediana 0.000001, p99 0.000325, máxima 0.001270 (`ena24_9599.jpg`: 0.899394 en GPU y 0.898124 en CPU). 12 fotos por encima de 0.0001 y 1 por encima de 0.001 | 0.001 | No repite |
| mAP50-95 global (pycocotools) | 0.8309 frente a 0.8308 (+0.00001) | 0.002 | Repite |
| mAP50 global | 0.9617 frente a 0.9616 (+0.00006) | 0.002 | Repite |

- **Informativo:** ENA24, 0.8319 y 0.9735 (0.8318 y 0.9734); iNaturalist, 0.8293 y 0.9508 (iguales). Filas con confianza ≥ 0.001: 156 159 en CPU y 156 160 en GPU. Con el umbral congelado (0.8420), ninguna foto cambia de decisión.
- **Fin de la corrida:** el script se detuvo sin abrir prueba ni WCS (código de salida 1), y E6b, encadenada con `if ($LASTEXITCODE -eq 0)`, no arrancó.
- **Lectura:** la exportación en CPU repite el mAP, pero no la confianza de cada foto con la tolerancia fijada. La causa más probable son las diferencias numéricas entre la CPU y la GPU: la mediana es 0.000001 y solo la cola se aparta. El 7 de octubre, con 100 fotos, el máximo había sido 0.0003. No apunta a un error de código: con las dos exportaciones hechas en CPU, el script repite con 0.000003 o menos.
- **Decisión** (nota del 20 de noviembre en D27): por el punto 8, E6 y E6b se exportan en Kaggle, por el mismo camino que la validación y con el mismo control.
- **Archivos:** `docs/modelado/eval_final/rtdetrv3/e6_rtdetrv3r18_s0_detecciones_val_cpu.csv.gz`, `_control_val.csv` y `_exportacion.txt`.
- **El conjunto de prueba sigue sin tocarse.**

### Evaluación final: exportación de RT-DETRv3 en Kaggle (2026-11-20)

- **Por qué:** la exportación local de E6 no pasó el control 7.3 de D27. Por el punto 8, E6 y E6b se exportan en Kaggle, por el mismo camino que su validación (nota del 20 de noviembre en D27).
- **Herramienta:** `scripts/exportar_rtdetrv3_kaggle.py` versión 1 (md5 `8e9523c70ef548967bba76df404a3191`). Lo escribe y lo corre el cuaderno `notebooks/rtdetrv3_exportar.ipynb` (md5 `a54ee30730e21e95cf0fc74b85ad486d`) con el Python del entorno de Paddle, un modelo por ejecución. Usa `tools/eval.py` de PaddleDetection con el `.pdparams` de cada modelo, una GPU T4, el `EvalReader` oficial (lotes de 16, 640 × 640 sin conservar la proporción) y la conversión de la sección 7 de `rtdetrv3_entrenar.ipynb`.
- **Prueba y WCS sin etiquetas ni métricas:** JSON solo de imágenes, sin la clave `annotations`, así que PaddleDetection no lee ninguna etiqueta. Con `--save_prediction_only`, guarda `bbox.json` sin calcular el mAP. Se comprobó antes en CPU con datos sintéticos, y el script verifica además en el registro que no se calculó ninguna métrica.
- **Pruebas antes de entregarlo** (Linux, Python 3.12.13, Paddle 3.3.0 para CPU y las 67 versiones):
  - fotos sintéticas, una con orientación EXIF 6;
  - pesos aleatorios con la cabeza de puntaje escalada;
  - una "exportación de GPU" hecha con la sección 7 del cuaderno de entrenamiento;
  - un auditor que comprobaba que no se abriera ninguna etiqueta de prueba;
  - la corrida completa y los caminos de fallo.

  No se probó en GPU antes de Kaggle.
- **Entradas en Kaggle:**
  - `deteccionoso`;
  - `rtdetrv3deteccionoso`, versión 1, con las exportaciones de validación del 6 de octubre;
  - un dataset nuevo, `rtdetrv3exportar`, con los dos `.pdparams`, `map_comun.csv` de `eval_p33`, `wcs_descarga.csv` y las 462 fotos de WCS en un zip (Kaggle lo descomprimió en una carpeta).
- **md5 de los pesos:** E6 `60ece47fd2411766a44617a43d651966`, E6b `ebc4f6bf42dd4e1f45a672962a7380a4`.
- **Control 7.3**, primero E6 y después E6b:

| Control (D27, punto 7.3) | E6 | E6b | Límite | Lectura |
|---|---|---|---|---|
| Confianza máxima de las 598 fotos, frente a la exportación del 6 de octubre | 0.000000 | 0.000000 | 0.001 | Repite |
| mAP50-95 y mAP50 global (pycocotools) | 0.8308 y 0.9616 | 0.8270 y 0.9631 | 0.002 | Repite |
| Filas con confianza ≥ 0.001 | 156 160 | 178 231 | — | Las mismas |

- **Prueba y WCS:** sin calcular ninguna métrica.
  - Prueba (578 fotos): 151 217 filas E6 y 172 021 E6b.
  - WCS (462 fotos): 125 270 y 138 596.
- **Tiempos:** E6 8.3 minutos y E6b 2.4; el cuaderno completo, 19.9 minutos.
- **Lectura:** en GPU, el mismo camino da exactamente la exportación original. La diferencia del 20 de noviembre en el equipo local venía de la CPU, no del código ni de los pesos.
- **Subida de prueba a `rtdetrv3deteccionoso`** (D27, punto 9.3):
  - **Versión 2: mal. Error de Claude.**
    - El script escribe cada archivo con un nombre temporal y lo renombra al terminar.
    - pandas guarda dentro del gzip el nombre con que escribe, así que quedó `<RUN_ID>_detecciones_test.csv.gz.tmp`.
    - Kaggle usó ese nombre al descomprimir, y cada archivo quedó como una carpeta con un `.tmp` dentro.
    - Simulado con la búsqueda de archivos del cuaderno v5: se habría detenido con un error, sin dar cifras.
  - **Versión 3: bien.** Los dos archivos van como `.csv` sin comprimir. Se descomprimieron en local y se comprobaron las filas, la cabecera y que el contenido fuera igual al del `.gz`:
    - E6: 151 217 filas, 9.7 MB, md5 `d33042960555dfd5772b7de971d0a270`;
    - E6b: 172 021 filas, 11.0 MB, md5 `1170397d38ba488fb87ab52a22e7ac12`.
  - Los `_detecciones_wcs.csv.gz` guardan el mismo nombre interno. En local no importa, porque pandas no lo usa. Si alguna vez se suben a Kaggle, hay que descomprimirlos antes.
- **Archivos** en `docs/modelado/eval_final/rtdetrv3/`:
  - por modelo: `_detecciones_val_kaggle.csv.gz`, `_control_val_kaggle.csv`, `_detecciones_test.csv.gz`, `_detecciones_wcs.csv.gz`, `_eval_val.log`, `_eval_test.log`, `_eval_wcs.log` y `_exportacion_kaggle.txt`;
  - además, `entorno_exportacion.txt`.

### Evaluación final: cuaderno de evaluación versión 5 (2026-11-20)

- **Cuaderno:** `evaluar_umbral_yolo26.ipynb` versión 5 (md5 `4586f649a54c2e2851e1a42b22b470c9`). Es la versión 4 con estos cambios:
  - `EVALUAR_PRUEBA = True`, `MOSTRAR_PRUEBA = False`, `APLICAR_D25 = False` y los 13 modelos de D27 en `INCLUIR`;
  - en pantalla solo salen las cifras de validación, y las de prueba quedan en los archivos;
  - las salidas son las mismas que en la versión 4.
- **Pruebas antes de entregarlo:** con un simulador de Ultralytics (con la `compute_ap` real de 8.4.138) y detecciones sintéticas de RT-DETRv3, con la prueba oculta y mostrada.
- **Corrida en Kaggle** (20 de noviembre, noche): T4 x2, Internet activado, y como entradas `deteccionoso`, `yolodeteccionoso` y `rtdetrv3deteccionoso` versión 3. El entorno no se anotó; está en la celda 1 de esa versión.
  - **Sección 2:** los 13 modelos, con las rutas de las detecciones de RT-DETRv3. Prueba está en la raíz de la versión 3, y validación en la carpeta `rtdetrv3deteccionoso/` de la versión 1. Mejores épocas 85 y 44, con mAP50-95 de PaddleDetection de 0.8307 y 0.8270.
  - **Sección 3:** los conteos de validación y de prueba son iguales a los del informe de preparación. Cajas reales para pycocotools: 351 en validación y 349 en prueba. En prueba se recortaron al borde de la foto 2 cajas, y no se descartó ninguna.
  - **Sección 4:** los modelos de Ultralytics tardaron de 14 a 22 s por modelo y conjunto. De RT-DETRv3 se leyó la prueba completa: 151 217 y 172 021 detecciones en las 578 fotos, sin descartar ninguna. Los aciertos de prueba no se muestran.
  - **Sección 5:** los 13 umbrales A son iguales a los conocidos, y A2 sigue inalcanzable.
  - **Sección 8:** E1, E1b, E4 y E4b repiten septiembre, y RT-DETRv3 repite PaddleDetection (+0.0001). La regla de D25 no se vuelve a aplicar.
  - **Sección 9:** `detecciones_completas.csv.gz` tiene 32 248 filas, con validación y prueba de los 11 modelos de Ultralytics, y se lee de vuelta idéntico.
- **Archivos** en `docs/modelado/eval_final/`: `umbral_metricas.csv`, `umbral_imagenes.csv`, `umbral_detecciones.csv.gz`, `map_comun.csv`, `modelos_evaluados.csv` y `detecciones_completas.csv.gz`. El commit `2f24c2c` (20 de noviembre, 22:52:12 −05:00), antes de la lectura, lleva los cuatro que no son `.gz`, porque `.gitignore` ignora `*.gz`.

### Evaluación final: controles y lectura de prueba (2026-11-20)

- **Herramienta:** `scripts/calcular_umbral.py` versión 3, en el equipo local (Python 3.14.2, pandas 3.0.0, numpy 2.4.2), con `--umbrales-de docs\modelado\eval_final\umbrales_congelados.csv`.
- **Controles de D27, punto 7** (`--solo-control`, antes de leer nada de prueba). Pasan sin `--aceptar-diferencias` ni `--permitir-ausentes`.
  - **Control 1:** validación tiene 598 fotos, 326 con oso y 351 cajas; prueba, 578, 313 y 349. Coinciden con el informe de preparación.
  - **Control 2:** en los 13 modelos, la regla B recalculada sobre la validación nueva da el umbral congelado, con los mismos conteos y cajas que el archivo de origen.
    - La confianza máxima cambia 0.0001 en 1 a 4 fotos de 7 modelos (E1b 2, E3 1, E3b 1, E4 1, E4b 1, COCO 4 y A2 2), sin mover ningún umbral ni conteo.
    - En E1, E7, E6, E6b, A1 y A1b no cambia ninguna foto.
  - **Control 3:** el mAP común de validación repite `eval_p33/map_comun.csv` en los 35 pares de modelo y partición (7 modelos), con una diferencia máxima de 0.000000.
- **Lectura:** una sola vez, en el orden de D27 (punto 9.5). Salidas: `umbral_opcion_b_test.csv`, `umbral_solo_recall_test.csv`, `umbral_opcion_b_val.csv` y `salida_calcular_umbral_test.txt`, que es la salida completa. Commit `ddca03b` (20 de noviembre, 23:09:04 −05:00).

**Resultado principal: E1 en ENA24 de prueba, umbral 0.3629** (lectura de D27, punto 4):

| Meta (criterios, apartado 1.1) | Prueba [IC 95 %] | Validación | Lectura |
|---|---|---|---|
| Recall por imagen ≥ 0.95 | 135/145 = 0.931 [0.878–0.962] | 149/156 = 0.955 | No alcanzada en la estimación puntual; el intervalo cruza la meta: con 145 fotos con oso no se puede afirmar con confianza |
| Recall de cajas ≥ 0.90 | 145/159 = 0.912 [0.858–0.947] | 0.932 | Alcanzada en la estimación puntual; el intervalo cruza la meta: con 159 cajas no se puede afirmar con confianza |
| Precisión de cajas ≥ 0.70 | 145/156 = 0.929 [0.878–0.960] | 0.950 | Alcanzada |
| Falsas alarmas < 10 % en ENA24 | 6/173 = 0.035 [0.016–0.074] | 3/182 | Alcanzada |
| Falsas alarmas < 10 % en iNaturalist | 1/92 = 0.011 [0.002–0.059] | 3/90 | Alcanzada |
| mAP50 ≥ 0.85 (pycocotools, ENA24) | 0.9661 | — | Alcanzada |

- El mAP50-95 de E1 en ENA24 de prueba es 0.7722.
- **Por qué el recall por imagen queda debajo de validación.** En validación, el umbral se eligió para dar 0.955 de recall por imagen en ENA24, y D27 preveía que prueba quedara algo por debajo. Se reporta tal cual y se discute en el capítulo 3; no se cambia nada.
- **Ninguno de los nueve modelos principales llega a 0.95** en ENA24 de prueba: sacan entre 134 y 137 de 145, y hacían falta 138. En validación, todos tenían 149 de 156.
- **Día y noche:** E1 detecta 53/59 en ENA24 de día (0.90) y 82/86 de noche (0.95). En validación fueron 47/52 y 102/104.

**Regla B en prueba, por partición** (umbrales congelados; entre paréntesis, validación; salida de `calcular_umbral.py`):

**ENA24 (resultado principal)**

| Modelo | Umbral | P cajas | R cajas | Recall por imagen [IC 95 %] | (val.) | Falsas alarmas [IC 95 %] | (val.) |
|---|---|---|---|---|---|---|---|
| E1 | 0.3629 | 0.929 | 0.912 | 135/145 = 0.93 [0.88–0.96] | 149/156 | 6/173 = 0.03 [0.02–0.07] | 3/182 |
| E1b | 0.4608 | 0.953 | 0.887 | 134/145 = 0.92 [0.87–0.96] | 149/156 | 6/173 = 0.03 [0.02–0.07] | 6/182 |
| E3 | 0.4037 | 0.900 | 0.906 | 135/145 = 0.93 [0.88–0.96] | 149/156 | 9/173 = 0.05 [0.03–0.10] | 9/182 |
| E3b | 0.4305 | 0.960 | 0.912 | 137/145 = 0.94 [0.89–0.97] | 149/156 | 5/173 = 0.03 [0.01–0.07] | 4/182 |
| E4 | 0.2559 | 0.919 | 0.931 | 137/145 = 0.94 [0.89–0.97] | 149/156 | 7/173 = 0.04 [0.02–0.08] | 4/182 |
| E4b | 0.5009 | 0.928 | 0.887 | 134/145 = 0.92 [0.87–0.96] | 149/156 | 6/173 = 0.03 [0.02–0.07] | 2/182 |
| E7 | 0.4552 | 0.942 | 0.912 | 137/145 = 0.94 [0.89–0.97] | 149/156 | 5/173 = 0.03 [0.01–0.07] | 4/182 |
| E6 | 0.8420 | 0.993 | 0.918 | 137/145 = 0.94 [0.89–0.97] | 149/156 | 1/173 = 0.01 [0.00–0.03] | 3/182 |
| E6b | 0.8213 | 1.000 | 0.918 | 137/145 = 0.94 [0.89–0.97] | 149/156 | 0/173 = 0.00 [0.00–0.02] | 4/182 |
| COCO | 0.1688 | 0.850 | 0.535 | 76/145 = 0.52 [0.44–0.60] | 103/156 | 13/173 = 0.08 [0.04–0.12] | 18/182 |
| A1 | 0.7380 | 0.976 | 0.767 | 118/145 = 0.81 [0.74–0.87] | 126/156 | 2/173 = 0.01 [0.00–0.04] | 1/182 |
| A1b | 0.6419 | 0.961 | 0.780 | 118/145 = 0.81 [0.74–0.87] | 137/156 | 4/173 = 0.02 [0.01–0.06] | 4/182 |
| A2 | 0.0212 | 0.563 | 0.616 | 96/145 = 0.66 [0.58–0.73] | 110/156 | 30/173 = 0.17 [0.12–0.24] | 18/182 |

**iNaturalist**

| Modelo | Umbral | P cajas | R cajas | Recall por imagen [IC 95 %] | (val.) | Falsas alarmas [IC 95 %] | (val.) |
|---|---|---|---|---|---|---|---|
| E1 | 0.3629 | 0.970 | 0.853 | 156/168 = 0.93 [0.88–0.96] | 155/170 | 1/92 = 0.01 [0.00–0.06] | 3/90 |
| E1b | 0.4608 | 0.943 | 0.863 | 158/168 = 0.94 [0.89–0.97] | 149/170 | 2/92 = 0.02 [0.01–0.08] | 4/90 |
| E3 | 0.4037 | 0.922 | 0.868 | 159/168 = 0.95 [0.90–0.97] | 158/170 | 4/92 = 0.04 [0.02–0.11] | 6/90 |
| E3b | 0.4305 | 0.952 | 0.842 | 156/168 = 0.93 [0.88–0.96] | 153/170 | 2/92 = 0.02 [0.01–0.08] | 4/90 |
| E4 | 0.2559 | 0.881 | 0.858 | 159/168 = 0.95 [0.90–0.97] | 153/170 | 5/92 = 0.05 [0.02–0.12] | 4/90 |
| E4b | 0.5009 | 0.946 | 0.837 | 153/168 = 0.91 [0.86–0.95] | 150/170 | 2/92 = 0.02 [0.01–0.08] | 5/90 |
| E7 | 0.4552 | 0.959 | 0.868 | 157/168 = 0.93 [0.89–0.96] | 153/170 | 4/92 = 0.04 [0.02–0.11] | 4/90 |
| E6 | 0.8420 | 0.988 | 0.879 | 157/168 = 0.93 [0.89–0.96] | 161/170 | 1/92 = 0.01 [0.00–0.06] | 1/90 |
| E6b | 0.8213 | 0.977 | 0.889 | 159/168 = 0.95 [0.90–0.97] | 155/170 | 3/92 = 0.03 [0.01–0.09] | 2/90 |
| COCO | 0.1688 | 0.848 | 0.795 | 147/168 = 0.88 [0.82–0.92] | 135/170 | 9/92 = 0.10 [0.05–0.18] | 8/90 |
| A1 | 0.7380 | 0.862 | 0.295 | 55/168 = 0.33 [0.26–0.40] | 51/170 | 6/92 = 0.07 [0.03–0.14] | 8/90 |
| A1b | 0.6419 | 0.820 | 0.432 | 82/168 = 0.49 [0.41–0.56] | 74/170 | 8/92 = 0.09 [0.04–0.16] | 8/90 |
| A2 | 0.0212 | 0.738 | 0.905 | 166/168 = 0.99 [0.96–1.00] | 163/170 | 10/92 = 0.11 [0.06–0.19] | 6/90 |

**Global**

| Modelo | Umbral | P cajas | R cajas | Recall por imagen [IC 95 %] | (val.) | Falsas alarmas [IC 95 %] | (val.) |
|---|---|---|---|---|---|---|---|
| E1 | 0.3629 | 0.950 | 0.880 | 291/313 = 0.93 [0.90–0.95] | 304/326 | 7/265 = 0.03 [0.01–0.05] | 6/272 |
| E1b | 0.4608 | 0.947 | 0.874 | 292/313 = 0.93 [0.90–0.96] | 298/326 | 8/265 = 0.03 [0.02–0.06] | 10/272 |
| E3 | 0.4037 | 0.912 | 0.885 | 294/313 = 0.94 [0.91–0.96] | 307/326 | 13/265 = 0.05 [0.03–0.08] | 15/272 |
| E3b | 0.4305 | 0.956 | 0.874 | 293/313 = 0.94 [0.90–0.96] | 302/326 | 7/265 = 0.03 [0.01–0.05] | 8/272 |
| E4 | 0.2559 | 0.899 | 0.891 | 296/313 = 0.95 [0.91–0.97] | 302/326 | 12/265 = 0.05 [0.03–0.08] | 8/272 |
| E4b | 0.5009 | 0.938 | 0.860 | 287/313 = 0.92 [0.88–0.94] | 299/326 | 8/265 = 0.03 [0.02–0.06] | 7/272 |
| E7 | 0.4552 | 0.951 | 0.888 | 294/313 = 0.94 [0.91–0.96] | 302/326 | 9/265 = 0.03 [0.02–0.06] | 8/272 |
| E6 | 0.8420 | 0.991 | 0.897 | 294/313 = 0.94 [0.91–0.96] | 310/326 | 2/265 = 0.01 [0.00–0.03] | 4/272 |
| E6b | 0.8213 | 0.987 | 0.903 | 296/313 = 0.95 [0.91–0.97] | 304/326 | 3/265 = 0.01 [0.00–0.03] | 6/272 |
| COCO | 0.1688 | 0.849 | 0.676 | 223/313 = 0.71 [0.66–0.76] | 238/326 | 22/265 = 0.08 [0.06–0.12] | 26/272 |
| A1 | 0.7380 | 0.937 | 0.510 | 173/313 = 0.55 [0.50–0.61] | 177/326 | 8/265 = 0.03 [0.02–0.06] | 9/272 |
| A1b | 0.6419 | 0.900 | 0.590 | 200/313 = 0.64 [0.58–0.69] | 211/326 | 12/265 = 0.05 [0.03–0.08] | 12/272 |
| A2 | 0.0212 | 0.663 | 0.774 | 262/313 = 0.84 [0.79–0.87] | 273/326 | 40/265 = 0.15 [0.11–0.20] | 24/272 |

**ENA24 de día**

| Modelo | Umbral | P cajas | R cajas | Recall por imagen [IC 95 %] | (val.) | Falsas alarmas [IC 95 %] | (val.) |
|---|---|---|---|---|---|---|---|
| E1 | 0.3629 | 0.931 | 0.900 | 53/59 = 0.90 [0.80–0.95] | 47/52 | 3/62 = 0.05 [0.02–0.13] | 2/62 |
| E1b | 0.4608 | 0.948 | 0.917 | 54/59 = 0.92 [0.82–0.96] | 48/52 | 3/62 = 0.05 [0.02–0.13] | 4/62 |
| E3 | 0.4037 | 0.864 | 0.950 | 56/59 = 0.95 [0.86–0.98] | 49/52 | 6/62 = 0.10 [0.05–0.20] | 6/62 |
| E3b | 0.4305 | 0.966 | 0.933 | 55/59 = 0.93 [0.84–0.97] | 47/52 | 2/62 = 0.03 [0.01–0.11] | 3/62 |
| E4 | 0.2559 | 0.905 | 0.950 | 56/59 = 0.95 [0.86–0.98] | 46/52 | 4/62 = 0.06 [0.03–0.15] | 3/62 |
| E4b | 0.5009 | 0.918 | 0.933 | 55/59 = 0.93 [0.84–0.97] | 49/52 | 3/62 = 0.05 [0.02–0.13] | 0/62 |
| E7 | 0.4552 | 0.967 | 0.967 | 57/59 = 0.97 [0.88–0.99] | 47/52 | 2/62 = 0.03 [0.01–0.11] | 3/62 |
| E6 | 0.8420 | 0.982 | 0.933 | 55/59 = 0.93 [0.84–0.97] | 48/52 | 1/62 = 0.02 [0.00–0.09] | 3/62 |
| E6b | 0.8213 | 1.000 | 0.950 | 56/59 = 0.95 [0.86–0.98] | 48/52 | 0/62 = 0.00 [0.00–0.06] | 3/62 |
| COCO | 0.1688 | 0.780 | 0.650 | 38/59 = 0.64 [0.52–0.75] | 41/52 | 9/62 = 0.15 [0.08–0.25] | 16/62 |
| A1 | 0.7380 | 1.000 | 0.867 | 51/59 = 0.86 [0.75–0.93] | 37/52 | 0/62 = 0.00 [0.00–0.06] | 1/62 |
| A1b | 0.6419 | 0.978 | 0.733 | 44/59 = 0.75 [0.62–0.84] | 40/52 | 1/62 = 0.02 [0.00–0.09] | 3/62 |
| A2 | 0.0212 | 0.500 | 0.533 | 37/59 = 0.63 [0.50–0.74] | 32/52 | 16/62 = 0.26 [0.17–0.38] | 11/62 |

**ENA24 de noche**

| Modelo | Umbral | P cajas | R cajas | Recall por imagen [IC 95 %] | (val.) | Falsas alarmas [IC 95 %] | (val.) |
|---|---|---|---|---|---|---|---|
| E1 | 0.3629 | 0.929 | 0.919 | 82/86 = 0.95 [0.89–0.98] | 102/104 | 3/111 = 0.03 [0.01–0.08] | 1/120 |
| E1b | 0.4608 | 0.956 | 0.869 | 80/86 = 0.93 [0.86–0.97] | 101/104 | 3/111 = 0.03 [0.01–0.08] | 2/120 |
| E3 | 0.4037 | 0.926 | 0.879 | 79/86 = 0.92 [0.84–0.96] | 100/104 | 3/111 = 0.03 [0.01–0.08] | 3/120 |
| E3b | 0.4305 | 0.957 | 0.899 | 82/86 = 0.95 [0.89–0.98] | 102/104 | 3/111 = 0.03 [0.01–0.08] | 1/120 |
| E4 | 0.2559 | 0.929 | 0.919 | 81/86 = 0.94 [0.87–0.97] | 103/104 | 3/111 = 0.03 [0.01–0.08] | 1/120 |
| E4b | 0.5009 | 0.934 | 0.859 | 79/86 = 0.92 [0.84–0.96] | 100/104 | 3/111 = 0.03 [0.01–0.08] | 2/120 |
| E7 | 0.4552 | 0.926 | 0.879 | 80/86 = 0.93 [0.86–0.97] | 102/104 | 3/111 = 0.03 [0.01–0.08] | 1/120 |
| E6 | 0.8420 | 1.000 | 0.909 | 82/86 = 0.95 [0.89–0.98] | 101/104 | 0/111 = 0.00 [0.00–0.03] | 0/120 |
| E6b | 0.8213 | 1.000 | 0.899 | 81/86 = 0.94 [0.87–0.97] | 101/104 | 0/111 = 0.00 [0.00–0.03] | 1/120 |
| COCO | 0.1688 | 0.920 | 0.465 | 38/86 = 0.44 [0.34–0.55] | 62/104 | 4/111 = 0.04 [0.01–0.09] | 2/120 |
| A1 | 0.7380 | 0.959 | 0.707 | 67/86 = 0.78 [0.68–0.85] | 89/104 | 2/111 = 0.02 [0.00–0.06] | 0/120 |
| A1b | 0.6419 | 0.952 | 0.808 | 74/86 = 0.86 [0.77–0.92] | 97/104 | 3/111 = 0.03 [0.01–0.08] | 1/120 |
| A2 | 0.0212 | 0.600 | 0.667 | 59/86 = 0.69 [0.58–0.77] | 78/104 | 14/111 = 0.13 [0.08–0.20] | 7/120 |

**mAP de prueba (pycocotools, D26):**

| Modelo | mAP50-95 global | mAP50 global | mAP50-95 ENA24 | mAP50-95 iNat | (val. mAP50-95 global) |
|---|---|---|---|---|---|
| E1 | 0.7387 | 0.9283 | 0.7722 | 0.7155 | 0.7494 |
| E1b | 0.7366 | 0.9250 | 0.7602 | 0.7216 | 0.7388 |
| E3 | 0.7203 | 0.9208 | 0.7369 | 0.7148 | 0.7336 |
| E3b | 0.7275 | 0.9261 | 0.7488 | 0.7174 | 0.7495 |
| E4 | 0.7200 | 0.9205 | 0.7431 | 0.7074 | 0.7434 |
| E4b | 0.7208 | 0.9162 | 0.7319 | 0.7186 | 0.7468 |
| E7 | 0.7288 | 0.9239 | 0.7519 | 0.7170 | 0.7478 |
| E6 | 0.8177 | 0.9714 | 0.8361 | 0.8028 | 0.8308 |
| E6b | 0.8038 | 0.9665 | 0.8267 | 0.7881 | 0.8270 |
| COCO | 0.6479 | 0.7843 | 0.5167 | 0.7789 | 0.6568 |
| A1 | 0.5120 | 0.7171 | 0.7112 | 0.3321 | 0.5171 |
| A1b | 0.5211 | 0.7449 | 0.7147 | 0.3455 | 0.5211 |
| A2 | 0.5984 | 0.7898 | 0.4046 | 0.7380 | 0.6204 |

**Lecturas de D27, punto 5:**
- **Arquitecturas** (media de E6 y E6b frente a media de E4 y E4b, en mAP50-95):
  - RT-DETRv3 saca 0.8108 (rango 0.8038–0.8177), y YOLO26m 0.7204 (0.7200–0.7208).
  - La diferencia es +0.0903 en global (margen 0.015), +0.0939 en ENA24 y +0.0824 en iNaturalist (margen 0.03): **queda por encima RT-DETRv3**, como en validación (+0.084).
  - En mAP50 global, que es informativo: +0.0506.
  - E7, que se informa aparte, saca 0.7288; RT-DETRv3 queda +0.0820 por encima.
- **Tamaños de YOLO26** (mAP50-95 global; media de dos semillas y rango): nano 0.7377 (0.7366–0.7387), small 0.7239 (0.7203–0.7275) y medium 0.7204 (0.7200–0.7208).
  - Nano − small = +0.0138: empate.
  - Small − medium = +0.0035: empate.
  - **Nano − medium = +0.0172: queda por encima nano** (margen 0.015).
  - En validación los tres empataban (nano − medium = −0.0010). Es la única lectura de mAP que cambia respecto de validación, y pasa el margen por poco.
- **Por imagen.** Solo se cuentan los pares cuyos intervalos de Wilson no se solapan. En falsas alarmas, "A > B" quiere decir que A da más.
  - Entre los nueve modelos principales no se declara ninguna diferencia de recall por imagen, ni en ENA24, ni en iNaturalist, ni en global.
  - En falsas alarmas, E3 > E6b en ENA24 (9 frente a 0 de 173) y E3 > E6 en global (13 frente a 2 de 265).
  - Los nueve superan en recall por imagen al modelo COCO y a A1, A1b y A2, en ENA24 y en global. En iNaturalist superan a A1 y A1b, y A2 (0.99 con un umbral de 0.0212) supera a E4b, COCO, A1 y A1b.
  - COCO da más falsas alarmas que E6, E6b y A1 en ENA24, y que E1, E3b, E6 y E6b en global. A2 da más que los otros once modelos, salvo COCO, en ENA24 y en global, y más que E1 y E6 en iNaturalist.
- **Validación frente a prueba:** los nueve modelos principales pierden entre 0.002 (E1b) y 0.026 (E4b) de mAP50-95 global, como se esperaba.
- **Modelo COCO sin entrenar:** en ENA24, 76/145 (0.52) con 13/173 falsas alarmas; en iNaturalist, 147/168 (0.88) con 9/92.
- **Ablación** (D21 no se revisa con estas cifras), con el umbral solo por recall:

| Modelo | Umbral | ENA24: recall por imagen | ENA24: falsas alarmas | iNat: recall por imagen | iNat: falsas alarmas |
|---|---|---|---|---|---|
| E1 | 0.3629 | 135/145 = 0.93 [0.88–0.96] | 6/173 | 156/168 = 0.93 [0.88–0.96] | 1/92 |
| E1b | 0.4608 | 134/145 = 0.92 [0.87–0.96] | 6/173 | 158/168 = 0.94 [0.89–0.97] | 2/92 |
| A1 | 0.1931 | 141/145 = 0.97 [0.93–0.99] | 5/173 | 92/168 = 0.55 [0.47–0.62] | 12/92 |
| A1b | 0.1824 | 139/145 = 0.96 [0.91–0.98] | 10/173 | 113/168 = 0.67 [0.60–0.74] | 13/92 |

  Al igualar el recall en ENA24, los modelos entrenados solo con ENA24 quedan como E1 y E1b en cámara trampa, con intervalos solapados. Pero en iNaturalist detectan 0.55 y 0.67 y pasan del 10 % de falsas alarmas (0.13 y 0.14). Es el mismo patrón que en validación.
- **Umbral A** (informativo): E1, con 0.4960, detecta 132/145 en ENA24 con 6/173 falsas alarmas, y 154/168 en iNaturalist con 1/92. La tabla completa está en `salida_calcular_umbral_test.txt`.

**md5 de los archivos de `docs/modelado/eval_final/`** (20 de noviembre, después de la lectura):

| Archivo | md5 | En git |
|---|---|---|
| `detecciones_completas.csv.gz` | `8caf6bd20b31b4d25f8322fd64b7e2fc` | no (`*.gz`) |
| `map_comun.csv` | `6a0be6bf9edad8cb08b881fb66c1c08b` | sí |
| `modelos_evaluados.csv` | `e3628f4d1e1534bdef331f8ac4e9e8bb` | sí |
| `salida_calcular_umbral_test.txt` | `2ea3cda2b3035b38427055ce1667e17b` | sí |
| `umbrales_congelados.csv` | `5d63222c5a786d09105445ca7d346bb5` | sí |
| `umbral_detecciones.csv.gz` | `40d97752af98b361808d16b4f93b1afc` | no (`*.gz`) |
| `umbral_imagenes.csv` | `3832639094404d6d0b748a45ecbafadf` | sí |
| `umbral_metricas.csv` | `c770bb82ca80fa10ddf8d764cffc7c74` | sí |
| `umbral_opcion_b_test.csv` | `73a32e7a4d03fd5d1f91d4479e181ec6` | sí |
| `umbral_opcion_b_val.csv` | `749f90a6a9e229f60fe1ccdd4dd054b6` | sí |
| `umbral_solo_recall_test.csv` | `ae98c2dc6220a5dded2bb8c371b78bf6` | sí |
| `rtdetrv3/e6b_rtdetrv3r18_s1_control_val_kaggle.csv` | `f1e1f234c95ba9ffa91c73d222a2ba76` | sí |
| `rtdetrv3/e6b_rtdetrv3r18_s1_detecciones_test.csv.gz` | `3c81d2b57337123ef5245625741be143` | no (`*.gz`) |
| `rtdetrv3/e6b_rtdetrv3r18_s1_detecciones_val_kaggle.csv.gz` | `2fe7ad14c1e023b2d61c4d55e44a9201` | no (`*.gz`) |
| `rtdetrv3/e6b_rtdetrv3r18_s1_detecciones_wcs.csv.gz` | `85866d7a54fa8dc59bb6b8d79964956b` | no (`*.gz`) |
| `rtdetrv3/e6b_rtdetrv3r18_s1_eval_test.log` | `725b431bf2157ab5ffde9b262f8fed18` | sí |
| `rtdetrv3/e6b_rtdetrv3r18_s1_eval_val.log` | `df6d3b82d67182dc75c7fdce54406962` | sí |
| `rtdetrv3/e6b_rtdetrv3r18_s1_eval_wcs.log` | `7f4ef24db9aab716a1e423d2a2d5d8c2` | sí |
| `rtdetrv3/e6b_rtdetrv3r18_s1_exportacion_kaggle.txt` | `2d168602914f277bde6a17d4390e1b98` | sí |
| `rtdetrv3/e6_rtdetrv3r18_s0_control_val.csv` | `e23116281846aca1dddbdf5f7f397599` | sí |
| `rtdetrv3/e6_rtdetrv3r18_s0_control_val_kaggle.csv` | `7185753bd83efa4833002552c3264356` | sí |
| `rtdetrv3/e6_rtdetrv3r18_s0_detecciones_test.csv.gz` | `50cfedb0b7ba2eb66befe546d8b7395b` | no (`*.gz`) |
| `rtdetrv3/e6_rtdetrv3r18_s0_detecciones_val_cpu.csv.gz` | `5feaf24e088ac478568762adf040be93` | no (`*.gz`) |
| `rtdetrv3/e6_rtdetrv3r18_s0_detecciones_val_kaggle.csv.gz` | `5698aa86e52d56f01a20df387c1cebd6` | no (`*.gz`) |
| `rtdetrv3/e6_rtdetrv3r18_s0_detecciones_wcs.csv.gz` | `11df7972abd6117566307b08e7041511` | no (`*.gz`) |
| `rtdetrv3/e6_rtdetrv3r18_s0_eval_test.log` | `53dc7d40242c6a8c25ba427123f0a8ee` | sí |
| `rtdetrv3/e6_rtdetrv3r18_s0_eval_val.log` | `e1e096924d9cbf1e9656d1d98d9181bb` | sí |
| `rtdetrv3/e6_rtdetrv3r18_s0_eval_wcs.log` | `5817bc1cb55cddf798f0768f01b687ec` | sí |
| `rtdetrv3/e6_rtdetrv3r18_s0_exportacion.txt` | `eeb924231e4b6adfda5e538f1e7ce10f` | sí |
| `rtdetrv3/e6_rtdetrv3r18_s0_exportacion_kaggle.txt` | `016873e0b8010d88e01011c8f9be49c1` | sí |
| `rtdetrv3/entorno_exportacion.txt` | `8afa5a95d5716755eaf11402f8660f27` | sí |

- **El conjunto de prueba se usó una sola vez, como fija D27.** Quedan WCS (punto 9.6) y el análisis de errores sobre prueba (punto 9.7).

### Evaluación externa con WCS (2026-11-21)

- **Protocolo:** D27, puntos 2, 3, 5, 7.4, 7.5, 8 y 9.6, con la nota del 20 de noviembre (35 secuencias con oso; unión por el nombre de la copia).
  - WCS no es criterio de éxito y se presenta aparte del proxy.
  - Las diferencias entre modelos solo se describen. El intervalo por imagen es optimista y la noche no se interpreta.
- **Script:** `scripts/evaluar_wcs.py` versión 1, en el equipo del estudiante (Python 3.14.2, torch 2.12.1 en CPU, Ultralytics 8.4.138, pandas 3.0.0). Tiene tres fases: control, detectar y lectura.
- **Pruebas antes de usarlo,** en el entorno de Claude (Python 3.14.6, torch 2.15.0 en CPU, Ultralytics 8.4.138, pandas 3.0.0):
  - **Banco sintético:**
    - las tablas reales de WCS y `umbrales_congelados.csv`;
    - 462 fotos sintéticas, con sus copias hechas por `copia_revision` de `descargar_wcs.py`;
    - 598 fotos de validación con los nombres y tamaños reales;
    - modelos de una clase entrenados 2 épocas;
    - referencias `umbral_imagenes.csv` hechas con el código del cuaderno;
    - detecciones sintéticas de RT-DETRv3.
  - **Pasada completa:** el control pasa (diferencia máxima 0.00005, que es el redondeo a 4 decimales), las detecciones se leen de vuelta idénticas y un verificador independiente rehace la lectura con 0 diferencias.
  - **Prueba de estrés:** confianzas de YOLO26 a ±0.00015 del umbral y empates exactos. En 16 fotos, redondear en float32 o en float64 daría otra decisión; el script sigue al cuaderno (float32).
  - **19 caminos de fallo,** todos detenidos con su mensaje:
    - copias que faltan, sobran, están en otra carpeta o están intercambiadas dentro de una ráfaga;
    - md5 distintos;
    - una referencia apartada 0.0015;
    - pesos ausentes o cambiados después del control;
    - fases fuera de orden;
    - detecciones alteradas;
    - repetir la lectura.
- **Control (21 de noviembre, 18:28; 13.8 minutos):** pasa.
  - **Lista:** 462 de 462 fotos unidas por el nombre de la copia.
    - 362 con oso, 41 sin oso y 59 dudosas.
    - 40 secuencias, 35 con oso; 13 eventos y 8 ubicaciones.
    - De las 403 evaluadas, 16 son de noche (todas con oso). En escala de grises hay 236 con oso y 18 sin oso.
    - La columna `copia_revision` habría dado otra foto en 48 filas, como se sabía.
  - **Copias:** las 462 se parecen más a su original que a cualquier otra foto de su ubicación.
    - Diferencia media de gris con su original: mediana 0.58 y máxima 0.87.
    - Razón con la foto siguiente más parecida: mínima 2.60 y mediana 6.98. La mínima es entre dos fotos seguidas de una ráfaga: `wcs_133` y `wcs_134` de la ubicación 3429, secuencia 8 (0.57 frente a 1.49).
  - **md5:** `umbrales_congelados.csv` (`5d63222c…`) y las detecciones de RT-DETRv3 sobre WCS (`11df7972…` y `85866d7a…`, con 125 270 y 138 596 filas) son los registrados.
  - **Control 7.4,** los 11 modelos de Ultralytics en CPU sobre las 598 fotos de validación:
    - Todos repiten su referencia: septiembre para E1 a E4b, `eval_e7` para E7 y `eval_coco_ablacion` para COCO, A1, A1b y A2.
    - La diferencia máxima por modelo va de 0.000050 (E3b) a 0.000110 (E3). Solo una foto de E3 pasa de 0.0001, ninguna de 0.001, y ninguna cambia de decisión.
- **Detección (18:49; 9.0 minutos):** las 462 fotos, con los mismos pesos que el control (md5).
  - Filas con confianza ≥ 0.001: E1 1104, E1b 1282, E3 1668, E3b 1256, E4 1340, E4b 1448, E7 1627, COCO 1340, A1 1805, A1b 2329 y A2 1276.
  - En total, 16 475 filas (2.19 MB). El archivo se leyó de vuelta idéntico.
- **Commit `b76bad4`** (2026-11-21 19:02:01 −05:00): el script y las salidas del control y de la detección, antes de la lectura.
- **Lectura (19:03), una sola vez,** con el umbral B congelado de cada modelo:

| Modelo | Umbral B | Fotos con oso con aviso [IC 95 %] | Falsas alarmas [IC 95 %] | Secuencias con oso | Eventos con oso |
|---|---|---|---|---|---|
| E1 | 0.3629 | 328/362 = 0.91 [0.87–0.93] | 4/41 = 0.10 [0.04–0.23] | 33/35 | 13/13 |
| E1b | 0.4608 | 340/362 = 0.94 [0.91–0.96] | 8/41 = 0.20 [0.10–0.34] | 35/35 | 13/13 |
| E3 | 0.4037 | 352/362 = 0.97 [0.95–0.98] | 12/41 = 0.29 [0.18–0.44] | 35/35 | 13/13 |
| E3b | 0.4305 | 343/362 = 0.95 [0.92–0.97] | 11/41 = 0.27 [0.16–0.42] | 35/35 | 13/13 |
| E4 | 0.2559 | 346/362 = 0.96 [0.93–0.97] | 15/41 = 0.37 [0.24–0.52] | 35/35 | 13/13 |
| E4b | 0.5009 | 338/362 = 0.93 [0.90–0.96] | 7/41 = 0.17 [0.09–0.31] | 34/35 | 13/13 |
| E7 | 0.4552 | 336/362 = 0.93 [0.90–0.95] | 8/41 = 0.20 [0.10–0.34] | 34/35 | 13/13 |
| E6 | 0.8420 | 338/362 = 0.93 [0.90–0.96] | 10/41 = 0.24 [0.14–0.39] | 35/35 | 13/13 |
| E6b | 0.8213 | 337/362 = 0.93 [0.90–0.95] | 9/41 = 0.22 [0.12–0.37] | 35/35 | 13/13 |
| COCO | 0.1688 | 315/362 = 0.87 [0.83–0.90] | 4/41 = 0.10 [0.04–0.23] | 33/35 | 13/13 |
| A1 | 0.7380 | 278/362 = 0.77 [0.72–0.81] | 1/41 = 0.02 [0.00–0.13] | 31/35 | 13/13 |
| A1b | 0.6419 | 319/362 = 0.88 [0.84–0.91] | 7/41 = 0.17 [0.09–0.31] | 34/35 | 13/13 |
| A2 | 0.0212 | 338/362 = 0.93 [0.90–0.96] | 11/41 = 0.27 [0.16–0.42] | 35/35 | 13/13 |

  - **Cómo se lee (D27, puntos 3 y 5):** se describe sin declarar diferencias entre modelos. Las 403 fotos vienen de 35 secuencias y 13 eventos.
  - **E1:** avisa en 0.91 de las fotos con oso, en 33 de 35 secuencias y en los 13 eventos, con 4 falsas alarmas de 41. Las dos secuencias sin aviso son una de 3902 y una de 3907.
  - **Todos los modelos** avisan en los 13 eventos. Por imagen avisan entre 0.77 (A1) y 0.97 (E3). Dan entre 1 (A1) y 15 (E4) falsas alarmas de 41.
  - **Por ubicación:**
    - Las fotos sin aviso se concentran en 3902 (44 fotos con oso). La mayoría de los modelos pierde de 12 a 26; E3 pierde 3 y A1, 42.
    - Las falsas alarmas salen casi todas de 3429 y 3430, que tienen 26 de las 41 fotos sin oso: 100 de las 107 que suman los 13 modelos.
  - **Color o escala de grises:** la partición está mezclada con la ubicación, así que no se lee como efecto del color.
    - En WCS, escala de grises no es noche.
    - 3429 es toda en gris, y 3902 tiene 39 de sus 44 fotos con oso en color.
    - E1 avisa en 96 de 126 fotos en color y en 232 de 236 en gris. Al menos 21 de las 30 fotos en color que pierde E1 son de 3902.
  - **Noche** (16 fotos con oso): se reporta sin interpretar. E1, 16 de 16; COCO, 10 de 16.
  - Las tablas por partición y por ubicación están en `salida_wcs_lectura.txt`, y el detalle por evento, secuencia y foto, en `wcs_metricas.csv` y `wcs_por_foto.csv`.
  - No cambió ningún umbral ni modelo (D27, punto 6).
- **Commit `9da7776`** (2026-11-21 19:08:06 −05:00): la lectura.
- **Se declara** (nota del 21 de noviembre en D27): el script se escribió después de la lectura de prueba, aunque el punto 9.1 lo pedía antes. No hizo ninguna elección que dependa de prueba.

**md5 de los archivos de `docs/modelado/eval_final/wcs/`** (21 de noviembre, después de la lectura; todos en git):

| Archivo | md5 |
|---|---|
| `detecciones_wcs_ultralytics.csv` | `7a39b288510959ba895163e72d68ea5e` |
| `salida_wcs_control.txt` | `be2f32f4ddf09ab31f395ef6b0b63512` |
| `salida_wcs_detectar.txt` | `b090cf58fb2d21a70ac40c4d0dcd3b4d` |
| `salida_wcs_lectura.txt` | `aaa21efa9f04661667136a596367796a` |
| `wcs_control_cpu_val.csv` | `fe923665d49931b7ab01cb1a20869b42` |
| `wcs_fotos.csv` | `a9078cf378021813156cee122f1cbce8` |
| `wcs_metricas.csv` | `158708c2472a37d49185305114f44721` |
| `wcs_por_foto.csv` | `be06204c0e3f675fc83e62ddb6512377` |
| `wcs_registro.csv` | `e9015cdda55c11ffec7ef739ee6770ac` |

Los md5 de los 11 archivos de pesos de YOLO26 están en `wcs_registro.csv` (fase de control). La detección comprobó que eran los mismos.

- **WCS se usó una sola vez, como fija D27.** Queda el análisis de errores sobre prueba (punto 9.7).

### Análisis de errores sobre prueba (2026-11-21)

- **Protocolo:** D27, punto 9.7: el mismo método que en validación (tamaño del oso, coincidencia entre modelos, causas a la vista y falsas alarmas por especie del negativo). Se lee con los puntos 5 y 6: se describe, no se declara ninguna diferencia y no cambia ningún umbral ni modelo. Lo que se aprenda puede orientar la iteración 2, y se declara.
- **Pregunta guía:** ¿qué fotos con oso pierde E1 en ENA24 (10 de 145), y son las mismas en todos los modelos?
- **Herramienta:** `scripts/listar_errores.py` versión 2 (md5 `07816abcf2e8ba7e5a06924fd778cbf2`), en el equipo del estudiante (Python 3.14.2, pandas 3.0.0, numpy 2.4.2, Pillow 12.1.0), con las salidas del cuaderno v5 y los umbrales de `umbrales_congelados.csv`. No se corrió ningún modelo: usa las detecciones guardadas el 20 de noviembre. Comando: `python scripts\listar_errores.py --conjunto test --dir docs\modelado\eval_final --modelos E1 E1b E3 E3b E4 E4b E7 E6 E6b`.
- **Pruebas antes de usarlo,** en el entorno de Claude (Python 3.14.6, pandas 3.0.0, numpy 2.4.2, Pillow 13.0.0):
  - dos bancos sintéticos con los conteos del informe de preparación, armados con funciones copiadas de `calcular_umbral.py` versión 3 y del cuaderno v5, y un verificador aparte que rehace la tabla sin pandas;
  - 19 casos, caminos normales y de fallo, todos con el código de salida esperado;
  - con archivos como los de septiembre, repite byte a byte la tabla, las copias y los mosaicos de la versión 1.
  
  En el equipo del estudiante repite `errores_val.csv` (md5 `d547362b3d8665ddc819125695794c6c`). Su resumen repite además las tablas de validación que en esta parte 2 se escribieron a mano: las 22 fotos que pierde E1, las falsas alarmas por tipo de negativo y la sensibilidad de E1 al umbral.
- **Decisiones previas,** escritas en el mensaje del commit del script (`08d254f`, 2026-11-21 21:13:19 −05:00), antes de correrlo sobre prueba. Las propuso Claude; el estudiante, con poco tiempo, delegó en Claude la decisión.
  1. Cuentan los 9 modelos principales (E1, E1b, E3, E3b, E4, E4b, E7, E6 y E6b). COCO y la ablación no cumplen la regla B y taparían el conteo.
  2. Se lee con los puntos 5 y 6 de D27.
  3. Las causas se clasifican a ojo sobre los mosaicos, con las categorías de validación, una principal por foto.
  4. Las etiquetas dudosas se anotan y no se corrigen.
- **Control: pasa.**
  - Las cuatro entradas tienen el md5 registrado: `umbral_imagenes.csv` (`3832639094404d6d0b748a45ecbafadf`), `umbral_detecciones.csv.gz` (`40d97752af98b361808d16b4f93b1afc`), `umbral_opcion_b_test.csv` (`73a32e7a4d03fd5d1f91d4479e181ec6`) y `umbrales_congelados.csv` (`5d63222c5a786d09105445ca7d346bb5`).
  - 578 fotos de prueba: 313 con oso y 349 cajas; 318 de ENA24 y 260 de iNaturalist. Coinciden con el informe de preparación.
  - Los umbrales y los conteos de los 9 modelos son los de `umbral_opcion_b_test.csv`, en ENA24 y en iNaturalist.
  - El tamaño de cada foto es el de `umbral_imagenes.csv`. Las 318 fotos de ENA24 están en `ena24.json`, y los 77 negativos de otras especies de iNaturalist, en su registro de licencias.
- **Salidas** (commit `df8e33f`, 2026-11-21 21:32:30 −05:00):
  - `docs/modelado/eval_final/errores_test.csv`: 92 fotos, 68 con oso y 24 sin oso;
  - `salida_errores_test.txt`: el resumen;
  - `causas_errores_test.csv`: la causa de cada foto, con una nota y una columna de dudas;
  - en `data/errores_test/`, las copias dibujadas y 8 mosaicos (fuera de git por `*.jpg`).

Fotos con oso sin aviso, por modelo:

| | E1 | E1b | E3 | E3b | E4 | E4b | E7 | E6 | E6b |
|---|---|---|---|---|---|---|---|---|---|
| ENA24 de día (59) | 6 | 5 | 3 | 4 | 3 | 4 | 2 | 4 | 3 |
| ENA24 de noche (86) | 4 | 6 | 7 | 4 | 5 | 7 | 6 | 4 | 5 |
| iNaturalist (168) | 12 | 10 | 9 | 12 | 9 | 15 | 11 | 11 | 9 |

Falsas alarmas, por modelo:

| | E1 | E1b | E3 | E3b | E4 | E4b | E7 | E6 | E6b |
|---|---|---|---|---|---|---|---|---|---|
| ENA24 de día (62) | 3 | 3 | 6 | 2 | 4 | 3 | 2 | 1 | 0 |
| ENA24 de noche (111) | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 0 | 0 |
| iNaturalist (92) | 1 | 2 | 4 | 2 | 5 | 2 | 4 | 1 | 3 |

Fotos distintas con error, según en cuántos de los 9 modelos fallan:

| | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | Total |
|---|---|---|---|---|---|---|---|---|---|---|
| Con oso, ENA24 de día | 7 | 4 | 0 | 1 | 0 | 1 | 0 | 0 | 1 | 14 |
| Con oso, ENA24 de noche | 8 | 6 | 2 | 1 | 1 | 1 | 1 | 0 | 0 | 20 |
| Con oso, iNaturalist | 15 | 5 | 3 | 4 | 3 | 0 | 1 | 1 | 2 | 34 |
| Sin oso, ENA24 de día | 4 | 2 | 0 | 0 | 2 | 1 | 0 | 0 | 0 | 9 |
| Sin oso, ENA24 de noche | 0 | 0 | 0 | 0 | 0 | 0 | 3 | 0 | 0 | 3 |
| Sin oso, iNaturalist | 6 | 3 | 2 | 0 | 0 | 1 | 0 | 0 | 0 | 12 |

Con los mismos 6 YOLO26 de validación (E1, E1b, E3, E3b, E4 y E4b), para comparar con la tabla de validación:

| Fotos con oso | 1 | 2 | 3 | 4 | 5 | 6 | Total |
|---|---|---|---|---|---|---|---|
| Prueba, ENA24 de día | 7 | 2 | 1 | 0 | 1 | 1 | 12 |
| Prueba, ENA24 de noche | 9 | 4 | 2 | 1 | 0 | 1 | 17 |
| Prueba, iNaturalist | 12 | 7 | 1 | 4 | 2 | 2 | 28 |
| Prueba, total | 28 | 13 | 4 | 5 | 3 | 4 | 57 |
| Validación, total | 26 | 8 | 4 | 7 | 4 | 7 | 56 |

Fotos sin oso con alarma en alguno de los 6: 21 en prueba (10, 4, 0, 1, 3 y 3 según fallen en 1 a 6 modelos) y 23 en validación (12, 3, 3, 1, 1 y 3).

Tamaño del oso: lado menor de la caja más pequeña de la foto, en píxeles tal como lo ve la red a 640. En prueba, "perdidas por algún modelo" es entre los 9 modelos; en validación era entre 6.

| | < 16 | 16–32 | 32–64 | ≥ 64 |
|---|---|---|---|---|
| ENA24, todas las fotos con oso | 0 | 2 | 9 | 134 |
| ENA24, perdidas por algún modelo | 0 | 0 | 0 | 34 |
| ENA24, perdidas por E1 | 0 | 0 | 0 | 10 |
| iNaturalist, todas las fotos con oso | 2 | 12 | 22 | 132 |
| iNaturalist, perdidas por algún modelo | 1 | 6 | 6 | 21 |
| iNaturalist, perdidas por E1 | 1 | 2 | 2 | 7 |

- **Causas** (clasificación a ojo sobre los mosaicos, hecha por Claude; detalle foto por foto en `causas_errores_test.csv`):

| Causa | ENA24, algún modelo | iNat, algún modelo | ENA24, E1 | iNat, E1 |
|---|---|---|---|---|
| Muy cerca, primer plano o cortado por el borde | 29 | 4 | 10 | 1 |
| Lejano | 3 | 10 | 0 | 3 |
| Tapado | 0 | 10 | 0 | 4 |
| Sin causa evidente | 1 | 7 | 0 | 3 |
| Poca visibilidad | 0 | 3 | 0 | 1 |
| Otra (una rama desenfocada delante del lente) | 1 | 0 | 0 | 0 |
| Total | 34 | 34 | 10 | 12 |

  - Con los mismos 6 YOLO26, frente a validación:
    - ENA24: en prueba, 29 fotos (muy cerca o cortado 27, lejano 1, otra 1); en validación, 22 (muy cerca o cortado 14, mancha de luz 1, a pleno sol 3, lejanos 2, otros 2).
    - iNaturalist: en prueba, 28 (tapado 9, lejano 9, sin causa evidente 5, primer plano o cortado 3, poca visibilidad 2); en validación, 34 (tapados 13, poca visibilidad 8, lejanos 5, primer plano 3, nadando 1, sin causa evidente 4).
  - 13 de las 34 fotos de ENA24 son de una misma cámara, NRC130 (según la marca impresa en las fotos), en 5 tandas de archivos con numeración seguida. En casi todas, el oso pasa pegado al lente. 4 de las 10 que pierde E1 son de esa cámara.
  - Los osos lejanos de iNaturalist están en paisaje abierto: acantilados, laderas, páramo o el borde de un camino. Los 3 de ENA24 (uno entre la hierba y dos de noche, de la misma ráfaga) miden 64 px o más a 640; los pierde RT-DETRv3 con sus dos semillas, y E1 no.
- **Las 10 fotos de ENA24 que pierde E1** (la pregunta guía): 6 de día y 4 de noche. Las 10 son osos pegados al lente o cortados por el borde, de 79 a 456 px de lado menor a 640. No son las mismas en todos los modelos: una (`ena24_9621`) falla en los 9, dos (`ena24_9016` y `ena24_9094`) solo en E1, y las otras 7 en 2 a 7 modelos.
- **Las 3 fotos con oso que fallan en los 9 modelos:**
  - `ena24_9621`: pegado al lente y desenfocado; es de la misma visita que otras tres fotos perdidas;
  - `inat_324591523_587527930`: echado en una rama que lo tapa en parte, en una foto tomada por binoculares;
  - `inat_47272875_74973262`: entre hojas y con neblina; apenas se ve.
- **E1 frente a RT-DETRv3:**
  - De las 22 fotos que pierde E1, RT-DETRv3 avisa en 15 con sus dos semillas.
  - RT-DETRv3 pierde con sus dos semillas 13 fotos con oso, y E1 avisa en 8 de ellas. Las otras 5 las pierden los dos: las 3 que fallan en todos, `inat_175460020_304936660` (un oso en un acantilado) e `inat_58910805_94086278`.
  - En total aciertan casi lo mismo (E1 291 de 313; E6 294 y E6b 296), y por imagen no se declara ninguna diferencia (D27, punto 5).
- **Falsas alarmas de E1** (7 fotos):

| Copia | Archivo | Negativo | Confianza de E1 | Modelos con alarma (de 9) |
|---|---|---|---|---|
| 069 | `ena24_5212` | Perro (ENA24, de día) | 0.7927 | 6 |
| 070 | `ena24_5604` | Perro (ENA24, de día) | 0.7442 | 5 |
| 071 | `ena24_8398` | Cuervo americano (ENA24, de día) | 0.6451 | 5 |
| 078 | `ena24_5649` | Perro (ENA24, de noche) | 0.9089 | 7 |
| 079 | `ena24_5651` | Perro (ENA24, de noche) | 0.9055 | 7 |
| 080 | `ena24_5652` | Perro (ENA24, de noche) | 0.8990 | 7 |
| 091 | `inatneg_380156256_695462492` | Lobo de páramo (iNat) | 0.6893 | 1 |

  Las tres de noche son de una misma ráfaga, con un perro oscuro y lejano, y disparan en los 7 YOLO26, no en RT-DETRv3. Ninguna foto sin oso tiene alarma en los 9 modelos. De las 24 fotos sin oso con alarma en algún modelo, en 23 la caja cae sobre un animal y en una, sobre una sombra junto a un barril.

Falsas alarmas por tipo de negativo (fotos de prueba):

| Negativo | Fotos | Con alarma en algún modelo | Con alarma en E1 |
|---|---|---|---|
| Perro (ENA24) | 38 | 8 | 5 |
| Tapir de montaña (iNat) | 11 | 6 | 0 |
| Lince rojo (ENA24) | 55 | 2 | 0 |
| Puma (iNat) | 17 | 2 | 0 |
| Perro (iNat) | 5 | 2 | 0 |
| Lobo de páramo (iNat) | 11 | 1 | 1 |
| Venado de cola blanca (iNat) | 7 | 1 | 0 |
| Cuervo americano (ENA24) | 2 | 1 | 1 |
| Ardilla listada (ENA24) | 1 | 1 | 0 |
| Coyote, venado, vaca, oveja, caballo, gato, rastros y paisajes, y otras | 118 | 0 | 0 |

- **Sensibilidad de E1 al umbral** (informativa: el umbral no cambia, D27 punto 6). Fotos con alguna caja por encima del umbral, aunque la caja no caiga sobre el oso:

| Umbral | Con oso, ENA24 | Con oso, iNat | Con oso, total | Falsas alarmas ENA24 | Falsas alarmas iNat |
|---|---|---|---|---|---|
| 0.3629 (regla B) | 135/145 | 156/168 | 291/313 | 6/173 | 1/92 |
| 0.20 | 138/145 | 160/168 | 298/313 | 7/173 | 1/92 |
| 0.10 | 140/145 | 160/168 | 300/313 | 7/173 | 4/92 |
| 0.05 | 142/145 | 162/168 | 304/313 | 7/173 | 5/92 |
| 0.01 | 144/145 | 162/168 | 306/313 | 12/173 | 13/92 |

**Lectura** (se describe; D27, puntos 5 y 6):
- **La pregunta guía.** En ENA24, las 10 fotos que pierde E1 son osos pegados al lente o cortados por el borde, ninguno pequeño. En validación eran 5 de 7. No son las mismas en todos los modelos: solo una falla en los 9.
- **Coincidencia entre modelos.** Con los mismos 6 YOLO26, el patrón de validación se repite: la mitad de las fotos perdidas falla en un solo modelo (28 de 57; en validación, 26 de 56), es decir, queda cerca del umbral. En prueba fallan menos fotos en los 6 (4 frente a 7).
- **Las arquitecturas fallan en fotos distintas.** RT-DETRv3 avisa en 15 de las 22 fotos que pierde E1, pero pierde otras en las que E1 avisa, entre ellas los 3 osos lejanos de ENA24.
- **iNaturalist.** Las fotos perdidas son osos tapados, lejanos en paisaje abierto o con poca visibilidad, como en validación. Hay más osos lejanos que en validación (con los 6 YOLO26, 9 frente a 5), y prueba tiene más osos pequeños en iNaturalist (14 de menos de 32 px, frente a 6).
- **Falsas alarmas.** En prueba, los perros oscuros: disparan 8 de 38 perros de ENA24, frente a 1 de 34 en validación. El tapir de montaña sigue disparando (6 de 11 fotos en algún modelo, ninguna en E1). La vaca y el gato, que disparaban en validación, no disparan en prueba (11 y 5 fotos).
- **Sensibilidad.** Como en validación, en la mayoría de las fotos perdidas E1 pone una caja débil: con 0.05 avisaría en 142 de las 145 fotos con oso de ENA24, con una falsa alarma más en ENA24 y cuatro más en iNaturalist. No se usa para nada: el umbral no cambia.

**Lo que puede orientar la iteración 2** (se declara; no cambia nada de la iteración 1):
- En cámara trampa, el fallo típico es el oso pegado al lente o cortado por el borde, no el oso pequeño. El material etiquetado debería tener ejemplos así. D20 se sostiene para cámara trampa.
- Perros oscuros y tapir como negativos, si los hay en las cámaras (pregunta 27). Ya estaba en el plan (`PLAN_FASES_SIGUIENTES.md`, sección 6, paso 4).
- Osos lejanos en paisaje abierto: si las cámaras de Angochagua miran páramo abierto, se reconsidera D20, como ella misma prevé.
- YOLO26 y RT-DETRv3 fallan en fotos distintas. D19 no cambia.

**Salvedades:**
- La clasificación de causas es a ojo y la hizo Claude. Marcó 7 como dudosas entre dos categorías (copias 004, 014, 035, 038, 054, 060 y 061). Ninguna es de las 10 fotos de ENA24 que pierde E1; dos son de iNaturalist y E1 las pierde (035 y 038).
- Las fotos no son independientes: hay ráfagas y una cámara (NRC130) con 13 de las 34 fotos perdidas de ENA24. Las cámaras de ENA24 de prueba también aparecen en entrenamiento (D13).
- **Prueba tiene dos pares de fotos repetidas.** Cada par está entero en prueba, así que no hay fuga, pero cada foto cuenta dos veces. Tienen las mismas confianzas en los 9 modelos y el mismo tamaño:
  - un oso subido en dos observaciones: `inat_285192120_512613584` e `inat_285237118_512690775`;
  - un puma: `inatneg_333464688_605408035` e `inatneg_333464688_605408297`.
- El oso de ese par está de pie sobre una rejilla metálica. iNaturalist no lo marca como cautivo (el filtro de la descarga lo habría excluido). Se anota sin cambiar nada.
- En las fotos con varios osos, el tamaño es el del más pequeño.
- `listar_errores.py` llegó después de la lectura de prueba, aunque el punto 9.1 de D27 lo pedía antes (ya declarado en la nota del 21 de noviembre en D27). Las decisiones de este análisis se fijaron antes de correrlo sobre prueba.
- Son resultados de la iteración 1 sobre datos proxy.

**md5 de los archivos nuevos** (21 de noviembre, después del análisis):

| Archivo | md5 | En git |
|---|---|---|
| `scripts/listar_errores.py` (versión 2) | `07816abcf2e8ba7e5a06924fd778cbf2` | sí (`08d254f`) |
| `docs/modelado/eval_final/errores_test.csv` | `c3e3fba6a410d703143e3a38f9db1869` | sí (`df8e33f`) |
| `docs/modelado/eval_final/salida_errores_test.txt` | `2a14b54a8f252e6a9d240992b5e4cfa6` | sí (`df8e33f`) |
| `docs/modelado/eval_final/causas_errores_test.csv` | `d29050d588f2f90009b0268e3d22b5bd` | sí (`df8e33f`) |

- **Con esto se completa el punto 9 de D27.** El conjunto de prueba y WCS no se volvieron a usar para nada más.

---