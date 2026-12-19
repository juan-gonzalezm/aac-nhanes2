# Representaciones visuales de radiografías lumbares y mortalidad en NHANES II

## Objetivo

Este estudio partió del intento de detectar calcificación aórtica abdominal en radiografías laterales de columna lumbar de NHANES II mediante localización vertebral con ResNet-18 y representaciones congeladas de **EmbeddingGemma Biomed**. Al vincular estas representaciones con el seguimiento longitudinal de mortalidad y con fenotipos clínicos adicionales, se evaluó: (1) qué información pronóstica añaden las señales supervisadas de la banda anterior y los embeddings globales frente a variables demográficas y clínicas bajo validación estrictamente anidada por unidades primarias de muestreo (UPM); y (2) hasta qué punto la señal focal aprendida es específica de la pared aórtica frente a carga general de enfermedad.

Los resultados muestran que las representaciones visuales congeladas capturan información asociada a la mortalidad que no queda absorbida por completo por los datos clínicos registrados, pero no demuestran una mejora sustancial en el cribado a cupo fijo frente a un perfil clínico completo ni especificidad exclusiva para la aorta. La conclusión se limita a esa observación: los modelos de representaciones pueden contener señal clínica adicional sobre el estado de salud que merece estudio posterior en cohortes contemporáneas.

## Cohorte y datos

Se utilizaron radiografías laterales lumbares de **NHANES II (1976–1980)** vinculadas al registro de mortalidad del NCHS hasta el 31 de diciembre de 1992 ([cohort_summary.csv](results/prognosis/cohort_summary.csv)).

- **Desarrollo visual (`n = 348`):** radiografías anotadas con marcas puntuales de posible calcificación (40 de ellas con máscara manual), excluidas por completo de los análisis pronósticos.
- **Cohorte pronóstica (`all_adults`, `n = 5.814`, 64 UPM en 32 estratos):** 1.567 muertes totales (1.006 a 10 años), 744 circulatorias (CIE-9 390–459) y 546 del compuesto vascular (CIE-9 410–414, 430–438 y 440–448).
- **Cohorte clínica completa (`clinical_all`, `n = 4.900`, 62 UPM activas):** casos con perfil clínico ampliado (edad, edad², sexo, indicador racial de la base original, tabaquismo actual y previo, diabetes, presión arterial sistólica y diastólica, antecedente de hipertensión, colesterol total, colesterol HDL, infarto previo e ictus previo); 1.275 muertes totales, 607 circulatorias y 448 vasculares.
- **Subgrupo de cribado de 50 a 64 años sin infarto ni ictus previos:** `age_sex_50_64` (`n = 2.269`; a 10 años: 267 muertes totales, 94 circulatorias y 71 vasculares) y su subconjunto con datos clínicos completos `clinical_50_64` (`n = 1.911`; 213, 78 y 58 muertes a 10 años, respectivamente).

## Métodos

La especificación matemática completa se recoge en [docs/methods.md](docs/methods.md). En resumen:

1. **Localización y rectificación (`src/aac/vision/localizer.py`, `src/aac/geometry.py`).** Un conjunto de cinco redes ResNet-18 con decodificador piramidal predice las 20 esquinas vertebrales de L1–L5. A partir del borde anterior de L1–L4 se rectifican la banda anterior prevertebral (`448 × 160`), la banda vertebral (`448 × 160`), la placa completa (`336 × 280`) y una versión con desenfoque gaussiano (`41 × 41`, σ = 15) sobre el polígono anterior (`aorta_blurred`), además de tres controles de igual área desplazados.
2. **Representaciones y cabezal supervisado (`src/aac/vision/spatial_head.py`, `src/aac/vision/extract.py`).** Todas las vistas se codifican con EmbeddingGemma Biomed congelado (`768` dimensiones por vista). Un único cabezal convolucional con atención axial sobre la rejilla `28 × 10` (entrenado en las 348 placas de desarrollo) produce dos escalares por radiografía: evidencia focal media (`focal_score`) y extensión media (`extent_score`).
3. **Evaluación pronóstica anidada (`src/aac/prognosis/`).** Se comparan cuatro modelos sobre la misma referencia (`baseline`): `supervised_aac` (añade `focal_score` y `extent_score`), `global_embeddings` (añade brecha de edad y residuos de martingala predichos mediante regresión ridge sobre las tres vistas concatenadas, sin etiquetas de calcio) y `combined` (combina las señales supervisadas con la brecha de edad y el residuo de mortalidad total). En cada uno de los cinco pliegues exteriores de UPM, la primera etapa se reentrena desde cero mediante 15 ajustes simétricos (`5 + C(5,2)`), utilizando PRESS ponderado exacto sobre participantes únicos para evitar fugas entre copias en BRR y jackknife.
4. **Especificidad anatómica (`src/aac/specificity/residual.py`).** Se estima la edad aparente únicamente a partir de `aorta_blurred` sin utilizar mortalidad, se construyen la brecha corregida `G` y el residuo focal `R` descontando edad, sexo y edad aparente, y se evalúan su recuperabilidad espacial, su asociación con causas de muerte y su relación transversal con lesión en ECG y enfisema en radiografía de tórax.

## Resultados

### Localización y predicción de edad

El localizador ResNet-18 alcanzó `min IoU ≥ 0,5` en L1–L4 en `34/40` placas de validación (mediana `0,7686`) y `33/40` de prueba (mediana `0,7754`; [localizer_metrics.csv](results/vision/localizer_metrics.csv)). En validación cruzada `5 × 5` sobre las 40 máscaras de desarrollo, el cabezal `28 × 10` obtuvo `AP280 = 0,3291` (`ρ = 0,8259`), frente a `0,3481` en la variante de `84 × 30` ([spatial_head_ablation.csv](results/vision/spatial_head_ablation.csv)).

En predicción de edad cronológica fuera de muestra sobre los 5.814 adultos ([age_prediction.csv](results/prognosis/age_prediction.csv)), la concatenación de tres vistas alcanzó `R² = 0,689` (`MAE = 5,23` años), la placa completa `0,679` (`5,32` años), la placa con banda aórtica desenfocada `0,612` (`5,87` años), la banda anterior `0,488` (`6,78` años) y la banda vertebral `0,437` (`7,05` años).

### Supervivencia en seguimiento completo (`n = 4.900`)

En la cohorte clínica completa (`clinical_all`, modelos de Cox fuera de muestra; [survival.csv](results/prognosis/survival.csv) y [survival_refit.csv](results/prognosis/survival_refit.csv)), los incrementos del índice C con intervalos jackknife de 64 réplicas por UPM (reajuste de ambas etapas) fueron:

| Modelo | C total | ΔC total (IC 95 %) | C circulatoria | ΔC circ. (IC 95 %) | C vascular | ΔC vasc. (IC 95 %) |
|---|---:|---:|---:|---:|---:|---:|
| `baseline` (clínica) | 0,7630 | — | 0,8017 | — | 0,8067 | — |
| `supervised_aac` | 0,7668 | +0,00385 (+0,00146 a +0,00625) | 0,8052 | +0,00355 (+0,00009 a +0,00700) | 0,8118 | +0,00508 (+0,00056 a +0,00960) |
| `global_embeddings` | 0,7700 | +0,00703 (+0,00298 a +0,01109) | 0,8088 | +0,00712 (+0,00159 a +0,01265) | 0,8132 | +0,00650 (−0,00026 a +0,01326) |
| `combined` | 0,7705 | +0,00749 (+0,00360 a +0,01137) | 0,8088 | +0,00710 (+0,00183 a +0,01237) | 0,8139 | +0,00713 (+0,00033 a +0,01393) |

La diferencia de `combined` frente a `supervised_aac` fue `+0,00364` (`+0,00014` a `+0,00713`) en mortalidad total, `+0,00355` (`−0,00158` a `+0,00868`) en circulatoria y `+0,00205` (`−0,00360` a `+0,00770`) en el compuesto vascular. En la ablación por vista individual sobre `clinical_all`, el índice C vascular fue `0,8140` con `full_xray`, `0,8110` con `aorta_blurred`, `0,8089` con `anterior_band` y `0,8072` con `vertebral_band`.

### Cribado a cupo fijo del 10 % (50–64 años)

En `age_sex_50_64` (`n = 2.269`, `227` avisos repartidos por pliegue exterior; [screening.csv](results/prognosis/screening.csv) y [brr.csv](results/prognosis/brr.csv)), cada desenlace se modela por separado con regresión logística L2:

| Modelo | Muertes totales (de 267) | AUC total | Circulatorias (de 94) | AUC circ. | Compuesto vascular (de 71) | AUC vasc. |
|---|---:|---:|---:|---:|---:|---:|
| `baseline` (edad y sexo) | 53,08 | 0,6447 | 18,61 | 0,5845 | 17,61 | 0,5732 |
| `supervised_aac` | 67 | 0,6822 | 21 | 0,6229 | 13 | 0,6035 |
| `global_embeddings` | 69 | 0,6963 | 17 | 0,6671 | 13 | 0,6632 |
| `combined` | 66 | 0,7010 | 19 | 0,6665 | 9 | 0,6592 |

Los valores decimales de `baseline` proceden del promediado exacto de empates en la frontera del 10 % debido a la edad discreta. Aunque `combined` aumenta la AUC frente a edad y sexo (`+0,0563`, IC BRR `+0,0296` a `+0,0829` en total; `+0,0820`, `+0,0003` a `+0,1637` en circulatoria; `+0,0860`, `+0,0090` a `+0,1631` en vascular), los intervalos BRR de ganancia a cupo fijo del 10 % incluyen cero en los tres desenlaces (`+5,69`, IC `−0,01` a `+11,39`; `+0,17`, `−5,51` a `+5,86`; `−3,79`, `−11,55` a `+3,97` por 1.000 radiografías). En 30 particiones alternativas de UPM ([stability.csv](results/prognosis/stability.csv)), la ganancia media de `combined` al 10 % fue `+5,87` por 1.000 en mortalidad total (`30/30` positivos), `+2,33` en circulatoria (`30/30`) y `+0,10` en vascular (`15/30`).

![Diferencia de casos captados por 1.000 radiografías al 10 % en 50–64 años](docs/alerts_50_64.svg)

En `clinical_50_64` (`n = 1.911`, `191` avisos), `combined` elevó la AUC total de `0,6912` a `0,7249` (`ΔAUC +0,0336`, IC BRR `+0,0030` a `+0,0643`), pero las captaciones al 10 % pasaron de `57` a `60` en mortalidad total (`+1,57` por 1.000; IC `−5,34` a `+8,48`), de `23` a `24` en circulatoria (`+0,52`; `−3,19` a `+4,24`) y de `22` a `19` en compuesto vascular (`−1,57`; `−6,63` a `+3,49`). Ningún modelo demostró superioridad operativa al 10 % frente a la referencia clínica.

### Especificidad anatómica y carga residual

- **Dependencia espacial ([mask_recoverability.csv](results/specificity/mask_recoverability.csv)):** el `R²` fuera de muestra para recuperar `focal_score` cayó de `0,676` en `full_xray` a `0,158` en `aorta_blurred`, frente a `0,510` en `vertebral_shift`, `0,656` en `anterior_shift` y `0,663` en `random_shift`. La predicción de edad permaneció mayoritariamente intacta (`0,679` frente a `0,611`).
- **Mortalidad por causa ([jackknife_refit.csv](results/specificity/jackknife_refit.csv)):** en `n = 4.900`, una desviación estándar adicional del residuo focal `R` (ajustado por clínica y `G`, con reajuste jackknife de 64 réplicas) se asoció a `HR 1,145` (`1,051–1,247`) en compuesto vascular, `1,189` (`1,097–1,288`) en cardiopatía isquémica, `1,113` (`1,030–1,204`) en mortalidad circulatoria, `1,374` (`1,163–1,624`) en mortalidad respiratoria, `1,134` (`1,007–1,277`) en neoplasias y `1,147` (`1,093–1,204`) en mortalidad total. El cociente vascular/respiratorio fue `0,833` (`0,684–1,014`).
- **Fenotipos transversales ([phenotypes.csv](results/specificity/phenotypes.csv)):** en los `4.272` participantes con ECG y radiografía de tórax evaluables, `R` se asoció de forma comparable con lesión isquémica en ECG (`OR 1,289`, `1,114–1,492`, `p = 0,0012`) y enfisema presuntivo en tórax (`OR 1,268`, `1,128–1,425`, `p = 0,00024`), con cociente entre ambos de `1,017` (`0,852–1,214`, `p = 0,85`).
- **Valor incremental de `R` ([alerts.csv](results/specificity/alerts.csv)):** añadir `R` a clínica y `G` incrementó el índice C vascular en `+0,00387` (`−0,00053` a `+0,00827`), `AUC10` en `+0,00133` (`−0,00366` a `+0,00633`) y las captaciones en 490 avisos globales de `124` a `125` (`+0,20` por 1.000; `−5,66` a `+6,07`), frente a `125` con la clínica sola.

## Limitaciones

1. Las marcas de entrenamiento proceden de un único lector sin adjudicación radiológica independiente.
2. NHANES II es una cohorte histórica (1976–1980) sin mujeres menores de 50 años en estas placas y previa a la prevención cardiovascular contemporánea; los resultados son internos y no ponderados a población nacional.
3. Los intervalos BRR y jackknife reajustan ambas etapas estadísticas pero mantienen fijos los pliegues exteriores, el codificador congelado, el localizador y el cabezal `28 × 10`.
4. La identificación retrospectiva de fallecimientos no estima el efecto causal de una intervención clínica.

## Estructura y reproducción

```text
src/aac/
├── geometry.py          # Rectificación de banda anterior y vertebral (L1-L4)
├── survey.py            # Cox de Breslow, varianza por UPM, riesgos competitivos y métricas con empates
├── vision/              # Localizador ResNet-18, cabezal espacial 28x10, extracción y controles
├── prognosis/           # Validación anidada con PRESS ponderado exacto, cribado, BRR y supervivencia
├── specificity/         # Edad difusa, residuo focal sin mortalidad, ECG, tórax y jackknife
├── run.py               # Ejecutor completo sobre datos privados
└── verify.py            # Verificador público de tablas agregadas
```

Comprobación pública sin datos de participantes (ver detalles en [docs/reproduction.md](docs/reproduction.md)):

```bash
python -m pip install -e ".[dev]"
python -m aac
python -m aac.verify results
python -m unittest discover -s tests -v
```

El repositorio distribuye únicamente código, documentación y 16 tablas agregadas sin identificadores individuales (`results/SHA256SUMS`).

**Fuentes de datos y modelos externos:** [NHANES II](https://wwwn.cdc.gov/nchs/nhanes/nhanes2/Default.aspx) · [Radiografías lumbares NCHS](https://wwwn.cdc.gov/Nchs/data/nhanes2/NH2_Xray.htm) · [Seguimiento de mortalidad 1992](https://www.cdc.gov/nchs/data/series/sr_01/sr01_038.pdf) · [EmbeddingGemma Biomed](https://huggingface.co/google/embeddinggemma-biomed).
