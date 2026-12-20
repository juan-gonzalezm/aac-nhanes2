# Reproducción y verificación

Español · [English](reproduction.en.md)

## 1. Comprobaciones públicas (sin datos de participantes)

Desde la raíz del repositorio con Python 3.11 o posterior:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -e ".[dev]"
python -m aac
python -m aac.verify results
python -m unittest discover -s tests -v
```

- `python -m aac` ejecuta una comprobación sintética de geometría de banda anterior, índice C con empates y captación con promediado exacto de empates.
- `python -m aac.verify results` verifica las 20 tablas agregadas de `results/`: cuotas exactas, coherencia entre `screening.csv` y `brr.csv`, consistencia aritmética de los intervalos en `survival_contrasts.csv`, `ablation_weak_supervision.csv` y `multimodal_fusion.csv`, rangos válidos y ausencia de identificadores individuales.
- `tests/test_press_and_nested.py` verifica numéricamente la equivalencia del `PRESS` ponderado por participante único frente al reajuste por fuerza bruta bajo pesos BRR y bootstrap.

## 2. Regeneración completa con datos privados de NHANES II

El repositorio no distribuye radiografías, ficheros individuales del NCHS, anotaciones ni pesos entrenados. Para regenerar las tablas estadísticas desde representaciones congeladas previamente extraídas, ejecutar hacia un directorio privado fuera del repositorio:

```bash
python -m aac.run \
  --data-root /ruta/privada/datos \
  --output /ruta/privada/salida
```

Entradas requeridas bajo `--data-root`:

- `aac-lab-v2/cache/cohort_v2.pkl`: cohorte enlazada de 5.814 adultos.
- `aac-lab-v2/cache/dualstream_biomed_5814.npz`: representaciones congeladas de EmbeddingGemma Biomed (`emb_full`, `emb_aorta`, `emb_spine`, `emb_occ`, `zone_aorta`) y salidas del cabezal espacial `28 × 10` (`aac28`) para la ablación.
- `aac-residual/cache/controls.npz`: representaciones de las tres oclusiones desplazadas (`anterior_shift`, `vertebral_shift`, `random_shift`).
- `aac-residual/cache/nh2ecg.dat`, `aac-lab/local/k15/5252.txt` y `aac-lab/local/k15/5020.txt`: ficheros públicos del NCHS de electrocardiograma, radiografía de tórax e historia de tabaquismo.
- `aac-lab/local/k13/{data,labels}.npz`, `aac-lab/local/k07/tokens.npz` y `aac-lab/local/ranking/pending.npz`: etiquetas de Kauppila y tokens de las 348 radiografías de desarrollo únicamente para reproducir la ablación supervisada.

Los módulos de visión (`src/aac/vision/localizer.py`, `train_head.py`, `extract.py`, `controls.py`) requieren PyTorch con CUDA (`pip install -e ".[vision]"`) y las imágenes TIFF originales de NHANES II junto con el acceso a `google/embeddinggemma-biomed`.
