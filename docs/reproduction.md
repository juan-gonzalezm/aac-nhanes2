# Reproducción y verificación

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
- `python -m aac.verify results` verifica la integridad aritmética, las cuotas, la coherencia entre `screening.csv` y `brr.csv`, los rangos válidos y la ausencia de identificadores individuales en todas las tablas agregadas de `results/`.
- `tests/test_press_and_nested.py` comprueba numéricamente la equivalencia exacta del `PRESS` ponderado por participante único frente al reajuste por fuerza bruta bajo pesos BRR y bootstrap.

## 2. Regeneración completa con datos privados de NHANES II

El repositorio no distribuye radiografías, ficheros individuales del NCHS, anotaciones ni pesos entrenados. Para regenerar las tablas estadísticas desde representaciones congeladas previamente extraídas, ejecutar desde una carpeta de salida privada fuera del repositorio:

```bash
python -m aac.run \
  --data-root /ruta/privada/datos \
  --output /ruta/privada/salida
```

Requisitos de entrada bajo `--data-root`:

- `aac-lab-v2/cache/cohort_v2.pkl`: cohorte enlazada de 5.814 adultos.
- `aac-lab-v2/cache/dualstream_biomed_5814.npz`: representaciones congeladas de EmbeddingGemma Biomed (`emb_full`, `emb_aorta`, `emb_spine`, `emb_occ`) y salidas del cabezal espacial `28×10` (`aac28`).
- `aac-residual/cache/controls.npz`: representaciones de las tres perturbaciones desplazadas (`anterior_shift`, `vertebral_shift`, `random_shift`).
- `aac-residual/cache/nh2ecg.dat`, `aac-lab/local/k15/5252.txt` y `aac-lab/local/k15/5020.txt`: ficheros públicos del NCHS de electrocardiograma, radiografía de tórax e historia de tabaquismo.

Los módulos de entrenamiento de visión (`src/aac/vision/localizer.py`, `train_head.py`, `extract.py`, `controls.py`) requieren PyTorch con CUDA (`pip install -e ".[vision]"`) y los ficheros TIFF originales de NHANES II junto con el acceso a `google/embeddinggemma-biomed`.
