# Representaciones visuales de radiografías lumbares y mortalidad en NHANES II

Español · [English](README.en.md)

## Contexto y objetivo

Este trabajo partió del objetivo de cuantificar calcificación aórtica abdominal en radiografías laterales de columna lumbar de NHANES II para estudiar su valor pronóstico. En una fase exploratoria inicial se probaron representaciones visuales auto-supervisadas de propósito general (**DINOv3**), que se descartaron y no llegaron a publicarse porque ofrecían resultados mediocres en esta tarea. Al sustituir ese codificador por un modelo de representaciones biomédico congelado (**EmbeddingGemma Biomed**), los embeddings extraídos de la radiografía mostraron una señal sustancialmente más informativa sobre el envejecimiento aparente y la mortalidad longitudinal, incluso sin utilizar etiquetas de calcificación.

A partir de esa observación, el estudio se planteó dos preguntas concretas bajo validación estrictamente anidada por unidades primarias de muestreo (UPM):

1. Qué información pronóstica y de carga de enfermedad aportan las representaciones congeladas de **EmbeddingGemma Biomed** sin ninguna anotación de calcificación aórtica, evaluadas tanto sobre la radiografía completa como sobre vistas anatómicas delimitadas mediante un localizador vertebral ResNet-18.
2. Si añadir supervisión débil de calcificación procedente de un único lector (puntuación de Kauppila 0–24 o marcas espaciales sobre la banda anterior) mejora el rendimiento discriminativo, la captación en cribado a cupo fijo o la especificidad vascular respecto a los embeddings congelados por sí solos.

Los resultados muestran que las representaciones congeladas capturan información sobre la salud y el riesgo de mortalidad que no queda absorbida por completo por las variables demográficas y clínicas registradas, aunque sin demostrar una superioridad operativa consistente en el cribado a cupo fijo del 10 % frente a un perfil clínico completo ni especificidad exclusiva para la pared aórtica. Además, añadir anotaciones de un único lector (Kauppila o marcas espaciales) no mejora de forma estadísticamente demostrable ni el índice C ni la AUC ni las captaciones al 10 %. La conclusión se limita a esa observación: las representaciones biomédicas congeladas contienen información clínica adicional que merece explorarse y validarse en cohortes contemporáneas.

## Cohorte y datos

Se utilizaron radiografías laterales lumbares de **NHANES II (1976–1980)** vinculadas al registro de mortalidad del NCHS hasta el 31 de diciembre de 1992 ([cohort_summary.csv](results/prognosis/cohort_summary.csv)).

- **Cohorte pronóstica (`all_adults`, `n = 5.814`, 64 UPM en 32 estratos):** 1.567 muertes totales (1.006 a 10 años), 744 circulatorias (CIE-9 390–459) y 546 del compuesto vascular (CIE-9 410–414, 430–438 y 440–448).
- **Cohorte clínica completa (`clinical_all`, `n = 4.900`, 62 UPM activas):** subconjunto con perfil clínico ampliado (edad, edad², sexo, indicador racial de la base original, tabaquismo actual y previo, diabetes, presión arterial sistólica y diastólica, antecedente de hipertensión, colesterol total, colesterol HDL, infarto previo e ictus previo); 1.275 muertes totales, 607 circulatorias y 448 vasculares.
- **Subgrupo de cribado de 50 a 64 años sin infarto ni ictus previos:** `age_sex_50_64` (`n = 2.269`; a 10 años: 267 muertes totales, 94 circulatorias y 71 vasculares) y su subconjunto clínico completo `clinical_50_64` (`n = 1.911`; 213, 78 y 58 muertes a 10 años).
- **Fenotipos transversales (`n = 4.272`):** participantes de `clinical_all` con lectura válida simultánea de lesión isquémica en electrocardiograma (247 positivos) y enfisema presuntivo en radiografía de tórax (318 positivos).
- **Conjunto disjunto para la ablación supervisada (`n = 348`):** radiografías aparte con anotación de un único lector (puntuación Kauppila 0–24 y marcas puntuales de posible calcificación, 40 de ellas con máscara manual), excluidas por completo de los 5.814 participantes de la cohorte pronóstica.

## Métodos

La formulación completa se detalla en [docs/methods.md](docs/methods.md). En síntesis:

1. **Localización vertebral y vistas anatómicas (`src/aac/vision/localizer.py`, `src/aac/geometry.py`).** Un conjunto de cinco redes ResNet-18 con decodificador piramidal predice las 20 esquinas vertebrales de L1–L5. A partir del borde anterior de L1–L4 se rectifican la banda anterior prevertebral (`anterior_band`, `448 × 160`), la banda vertebral (`vertebral_band`, `448 × 160`), la placa completa (`full_xray`, `336 × 280`) y una versión con desenfoque gaussiano (`41 × 41`, σ = 15) sobre el polígono prevertebral (`aorta_blurred`), además de tres controles desplazados de igual área.
2. **Representaciones congeladas sin anotaciones de calcificación (`src/aac/vision/extract.py`).** Cada vista se codifica con **EmbeddingGemma Biomed** congelado (`768` dimensiones por vista; `2.304` al concatenar placa completa, banda anterior y banda vertebral en `three_view`).
3. **Evaluación pronóstica anidada (`src/aac/prognosis/`).** En cada uno de los cinco pliegues exteriores agrupados por UPM, la primera etapa se reentrena desde cero mediante 15 ajustes simétricos (`5 + C(5,2)`), utilizando regresión ridge con `PRESS` ponderado exacto sobre participantes únicos para predecir edad cronológica (brecha de edad) y residuos de martingala de mortalidad total y circulatoria. Se evalúa también `age_gap_only`, que emplea únicamente la brecha de edad aparente (sin etiquetas de mortalidad en la primera etapa). Las métricas con umbral utilizan promediado exacto de empates y la incertidumbre emparejada se estima mediante jackknife por UPM (64 réplicas) y BRR de Hadamard (64 réplicas) reajustando ambas etapas.
4. **Especificidad anatómica sin anotaciones (`src/aac/specificity/residual.py`).** Se estima la edad aparente por separado en cada vista sin emplear mortalidad, se decorrelaciona de edad y sexo (`G_full_xray`, `G_aorta_blurred`, `G_anterior_band`, `G_vertebral_band`) y se construye el residuo de edad aparente sensible a la oclusión prevertebral (`R_prevertebral_occlusion`, residuo de `G_full_xray` sobre `G_aorta_blurred`). Se contrastan sus asociaciones con causas de muerte (`n = 4.900`) y con lesión en ECG frente a enfisema en tórax (`n = 4.272`).
5. **Ablación aditiva de supervisión débil y fusión directa (`src/aac/prognosis/ablation.py`, `src/aac/prognosis/fusion.py`).** Sobre las 348 placas disjuntas se entrenan dos predictores supervisados —regresión ridge sobre las 8 zonas aórticas para `log1p(Kauppila 0–24)` y un cabezal convolucional con atención axial sobre la rejilla `28 × 10`— y se añaden de forma estrictamente aditiva (conservando las 3 proyecciones) sobre `full_xray` y `three_view`. Por último, se compara la proyección en dos etapas (`1` y `3` dimensiones) frente a la fusión directa de las `768` dimensiones de `full_xray` mediante Cox-Ridge y logística diferenciada.

## Resultados principales (sin anotaciones de calcificación)

### Localización vertebral y predicción de edad

El localizador ResNet-18 alcanzó `min IoU ≥ 0,5` en L1–L4 en `34/40` radiografías de validación (mediana `0,7686`) y `33/40` de prueba (mediana `0,7754`; [localizer_metrics.csv](results/vision/localizer_metrics.csv)).

En predicción de edad cronológica fuera de muestra sobre los 5.814 adultos ([age_prediction.csv](results/prognosis/age_prediction.csv)), `three_view` alcanzó `R² = 0,689` (`MAE = 5,23` años), `full_xray` `0,679` (`5,32` años), `aorta_blurred` `0,612` (`5,87` años), `anterior_band` `0,488` (`6,78` años) y `vertebral_band` `0,437` (`7,05` años).

### Supervivencia en seguimiento completo (`n = 4.900`)

En la cohorte clínica completa (`clinical_all`, modelos de Cox fuera de muestra con intervalos jackknife de 64 réplicas por UPM y reajuste completo de ambas etapas; [survival_contrasts.csv](results/prognosis/survival_contrasts.csv)):

| Modelo (sin anotaciones de calcio) | C total | ΔC total (IC 95 %) | C circulatoria | ΔC circ. (IC 95 %) | C vascular | ΔC vasc. (IC 95 %) |
|---|---:|---:|---:|---:|---:|---:|
| `baseline` (clínica) | 0,7630 | — | 0,8017 | — | 0,8067 | — |
| `age_gap_only` (sin mortalidad en etapa 1) | 0,7673 | +0,00433 (+0,00070 a +0,00796) | 0,8065 | +0,00484 (−0,00022 a +0,00990) | 0,8112 | +0,00446 (−0,00115 a +0,01007) |
| `vertebral_band` | 0,7642 | +0,00121 (−0,00186 a +0,00427) | 0,8027 | +0,00096 (−0,00457 a +0,00649) | 0,8072 | +0,00046 (−0,00601 a +0,00693) |
| `anterior_band` | 0,7665 | +0,00353 (+0,00056 a +0,00650) | 0,8054 | +0,00368 (−0,00047 a +0,00783) | 0,8089 | +0,00213 (−0,00267 a +0,00693) |
| `aorta_blurred` | 0,7687 | +0,00568 (−0,00010 a +0,01147) | 0,8074 | +0,00570 (−0,00032 a +0,01172) | 0,8110 | +0,00431 (−0,00207 a +0,01069) |
| `full_xray` | 0,7699 | +0,00693 (+0,00262 a +0,01124) | 0,8086 | +0,00696 (+0,00097 a +0,01294) | 0,8140 | +0,00730 (+0,00004 a +0,01457) |
| `three_view` | 0,7700 | +0,00703 (+0,00298 a +0,01109) | 0,8088 | +0,00712 (+0,00159 a +0,01265) | 0,8132 | +0,00650 (−0,00026 a +0,01326) |

La radiografía completa (`full_xray`) y la combinación de tres vistas (`three_view`) obtienen incrementos muy próximos (`ΔC ≈ +0,007` en los tres desenlaces). Incluso la brecha de edad sola (`age_gap_only`), ajustada sin utilizar mortalidad en la primera etapa, recupera cerca de dos tercios de la ganancia total (`+0,00433` en mortalidad total). En los contrastes directos entre vistas, `full_xray` frente a `aorta_blurred` ofrece diferencias pequeñas cuyos intervalos incluyen cero (`+0,00125`, IC `−0,00260` a `+0,00510` en total; `+0,00299`, `−0,00278` a `+0,00876` en vascular), lo que indica que una parte sustancial de la señal pronóstica reside fuera del polígono aórtico.

### Cribado a cupo fijo del 10 % (50–64 años)

En `age_sex_50_64` (`n = 2.269`, `227` avisos repartidos por pliegue exterior; [screening.csv](results/prognosis/screening.csv) y [brr.csv](results/prognosis/brr.csv)):

| Modelo (sin anotaciones) | Muertes totales (de 267) | AUC total | Circulatorias (de 94) | AUC circ. | Compuesto vascular (de 71) | AUC vasc. |
|---|---:|---:|---:|---:|---:|---:|
| `baseline` (edad y sexo) | 53,08 | 0,6447 | 18,61 | 0,5845 | 17,61 | 0,5732 |
| `age_gap_only` | 58 | 0,6800 | 21 | 0,6548 | 16 | 0,6686 |
| `aorta_blurred` | 65 | 0,6923 | 23 | 0,6777 | 18 | 0,6847 |
| `full_xray` | 68 | 0,7000 | 21 | 0,6581 | 14 | 0,6727 |
| `three_view` | 69 | 0,6963 | 17 | 0,6671 | 13 | 0,6632 |

Los valores decimales de `baseline` proceden del promediado exacto de empates en la frontera del 10 % por la edad discreta. Aunque `full_xray` aumenta de forma clara la AUC frente a edad y sexo (`+0,0553`, IC BRR `+0,0207` a `+0,0898` en total; `+0,0736`, `−0,0057` a `+0,1530` en circulatoria; `+0,0995`, `+0,0125` a `+0,1865` en vascular), los intervalos BRR de ganancia de casos al cupo del 10 % cruzan cero en los tres desenlaces (`+6,57`, IC `−1,05` a `+14,20` en total; `+1,05`, `−4,71` a `+6,82` en circulatoria; `−1,59`, `−8,30` a `+5,12` en vascular por 1.000 radiografías). En 30 particiones alternativas de UPM ([stability.csv](results/prognosis/stability.csv)), la ganancia media de `full_xray` al 10 % fue `+7,02` por 1.000 en mortalidad total (`30/30` positivas), `+1,87` en circulatoria (`30/30`) y `−0,12` en vascular (`14/30`).

![Diferencia de casos captados por 1.000 radiografías al 10 % en 50–64 años](docs/alerts_50_64.svg)

En `clinical_50_64` (`n = 1.911`, `191` avisos), `full_xray` elevó la AUC total de `0,6912` a `0,7266` (`ΔAUC +0,0354`, IC BRR `+0,0094` a `+0,0614`), pero las captaciones al 10 % pasaron de `57` a `61` en mortalidad total (`+2,09` por 1.000; IC `−4,28` a `+8,47`), de `23` a `27` en circulatoria (`+2,09`; `−2,75` a `+6,94`) y de `22` a `22` en compuesto vascular (`0,00`; `−3,02` a `+3,02`). En 30 particiones alternativas, las medias fueron `+3,23` (`30/30`), `+1,34` (`25/30`) y `+0,99` (`24/30`) por 1.000. Ninguna vista demuestra una ganancia operativa robusta al 10 % sobre el perfil clínico completo.

### Simulación de prevención cardiovascular

Con un cupo del 10 %, las dos estrategias identificaron 22 de las 58 muertes vasculares, pero solo 19 figuraban en ambas listas. Con un 50 % de tratamiento adicional y un 12 % de reducción relativa asumida, el cambio estimado fue de 0,000 muertes vasculares evitadas por 1.000 (rango condicional de −0,181 a +0,181). El escenario es hipotético y no demuestra eficacia clínica.

[Simulador sin conexión](docs/simulador.html) · [Justificación, supuestos y reproducción](analysis/README.md) · [Resultados](analysis/scenarios.csv)

### Especificidad anatómica sin anotaciones ni mortalidad

Al evaluar las brechas de edad aparente ajustadas por el perfil clínico completo (sin utilizar mortalidad ni etiquetas de calcio en su construcción; [age_gap_specificity.csv](results/specificity/age_gap_specificity.csv)):

| Señal (por +1 DE) | HR vascular (`n=4.900`) | HR respiratoria (`n=4.900`) | HR total (`n=4.900`) | OR lesión ECG (`n=4.272`) | OR enfisema tórax (`n=4.272`) |
|---|---:|---:|---:|---:|---:|
| `G_full_xray` | 1,279 (1,161–1,410) | 1,628 (1,308–2,027) | 1,218 (1,135–1,306) | 1,159 (0,982–1,368) | 1,250 (1,095–1,427) |
| `G_aorta_blurred` | 1,190 (1,086–1,304) | 1,347 (1,136–1,596) | 1,149 (1,077–1,225) | 1,051 (0,913–1,211) | 1,220 (1,068–1,392) |
| `G_anterior_band` | 1,229 (1,102–1,371) | 1,407 (1,155–1,714) | 1,187 (1,113–1,266) | 1,265 (1,049–1,524) | 1,248 (1,104–1,411) |
| `G_vertebral_band` | 1,230 (1,104–1,369) | 1,456 (1,178–1,798) | 1,144 (1,063–1,230) | 1,106 (0,968–1,264) | 1,464 (1,274–1,682) |
| `R_prevertebral_occlusion` (ajust. por `G_aorta_blurred`) | 1,172 (1,067–1,288) | 1,435 (1,154–1,783) | 1,137 (1,068–1,211) | 1,194 (1,022–1,395) | 1,103 (0,976–1,246) |

La brecha de edad global (`G_full_xray`) se asocia más intensamente a mortalidad respiratoria que a vascular (cociente vascular/respiratorio `0,786`, IC `0,634–0,974`, `p = 0,029`), y la banda vertebral (`G_vertebral_band`) refleja de forma marcada el enfisema en radiografía de tórax (`OR 1,464`, `p = 3,6 × 10⁻⁶`) sin asociación clara con lesión en ECG (`OR 1,106`, `p = 0,13`; cociente `0,756`, `p = 0,003`). Al descontar la vista con oclusión prevertebral (`R_prevertebral_occlusion`), reaparece la asociación con lesión isquémica en ECG (`OR 1,194`, `p = 0,027`) y se atenúa la de enfisema (`OR 1,103`, `p = 0,11`), pero la asociación con mortalidad respiratoria continúa siendo elevada (`HR 1,435`, `p = 0,0019`). La señal capturada por la radiografía refleja por tanto carga sistémica y cardiopulmonar combinada, no enfermedad exclusivamente aórtica.

### Fusión multimodal directa (`0` vs `1` vs `3` vs `768` dimensiones)

Para comprobar si comprimir el embedding de `full_xray` a `1` o `3` dimensiones en dos etapas descarta señal pronóstica útil, se compararon cuatro grados de representación visual sobre el mismo perfil clínico (`clinical_all`, `n = 4.900`, jackknife de 64 UPM con reajuste completo; [multimodal_fusion.csv](results/prognosis/multimodal_fusion.csv)). En `direct_768d` las 14 covariables clínicas permanecen sin penalizar y las `768` dimensiones visuales se regularizan conjuntamente mediante Cox-Ridge con penalización L2 seleccionada en validación cruzada interna por UPM:

| Modelo (`full_xray`) | Dims visuales | C total | ΔC total vs clínica (IC 95 %) | C circulatoria | C vascular | ΔC vascular vs clínica (IC 95 %) |
|---|---:|---:|---:|---:|---:|---:|
| `baseline_0d` (clínica) | 0 | 0,7630 | — | 0,8017 | 0,8067 | — |
| `age_gap_1d` (solo edad aparente) | 1 | 0,7667 | +0,00372 (+0,00089 a +0,00655) | 0,8056 | 0,8103 | +0,00361 (−0,00077 a +0,00800) |
| `projected_3d` (3 proyecciones) | 3 | 0,7699 | +0,00693 (+0,00262 a +0,01124) | 0,8086 | 0,8140 | +0,00730 (+0,00004 a +0,01456) |
| `direct_768d` (Cox-Ridge directo) | 768 | 0,7687 | +0,00574 (+0,00063 a +0,01085) | 0,8078 | 0,8119 | +0,00521 (−0,00195 a +0,01238) |

La fusión directa de `768` dimensiones mejora a la clínica en mortalidad total y circulatoria (`+0,00614`, IC `+0,00047` a `+0,01180`), pero no supera a la proyección de `3` dimensiones (`direct_768d` frente a `projected_3d`: `−0,00119`, IC `−0,00378` a `+0,00140` en total; `−0,00082`, `−0,00379` a `+0,00216` en circulatoria; `−0,00209`, `−0,00574` a `+0,00155` en vascular). En el subgrupo con menos eventos (`clinical_50_64`, `n = 1.911`, 58–213 muertes; [multimodal_fusion_screening.csv](results/prognosis/multimodal_fusion_screening.csv)), la penalización directa sobre 768 variables retrocede hacia la referencia clínica (`AUC` de `0,7173`, `0,7211` y `0,7336`, frente a `0,7266`, `0,7475` y `0,7711` con `projected_3d`). Con este tamaño muestral, la proyección de baja dimensión entrenada sobre toda la cohorte (`n = 5.814`, incluida la supervisión continua de edad) retiene más señal que el ajuste directo en 768 dimensiones.

## Ablación: supervisión débil de un único lector

Para comprobar si las anotaciones manuales aportan información pronóstica adicional sobre los embeddings congelados, se entrenaron dos predictores en las 348 radiografías disjuntas de un único lector: (i) una regresión ridge sobre las 8 zonas aórticas para la puntuación **Kauppila 0–24** (`kauppila_24`; validación cruzada 5-fold en desarrollo: `R² = 0,691`, `MAE = 1,33` puntos, `ρ = 0,809`, y correlación `ρ = 0,842` con `focal_score` en `n = 5.814`; [kauppila_dev_cv.csv](results/vision/kauppila_dev_cv.csv)); y (ii) el cabezal espacial `28 × 10` con atención axial sobre las marcas puntuales y las 40 máscaras (`spatial_marks_28x10`; `AP280 = 0,329`, `ρ = 0,826`; [spatial_head_ablation.csv](results/vision/spatial_head_ablation.csv)).

### Impacto aditivo en supervivencia (`n = 4.900`) y cribado al 10 %

En seguimiento completo sobre `clinical_all` (64 réplicas jackknife con reajuste de ambas etapas, conservando de forma estrictamente aditiva las 3 proyecciones de cada vista; [ablation_weak_supervision.csv](results/prognosis/ablation_weak_supervision.csv)):

| Modelo | C total | C circulatoria | C vascular | ΔC vascular vs `baseline` (IC 95 %) |
|---|---:|---:|---:|---:|
| `baseline` (clínica) | 0,7630 | 0,8017 | 0,8067 | — |
| `kauppila_24` (solo) | 0,7668 | 0,8050 | 0,8109 | +0,00421 (+0,00052 a +0,00791) |
| `spatial_marks_28x10` (solo) | 0,7668 | 0,8052 | 0,8118 | +0,00508 (+0,00056 a +0,00960) |
| `full_xray` (sin anotaciones) | 0,7699 | 0,8086 | 0,8140 | +0,00730 (+0,00004 a +0,01456) |
| `three_view` (sin anotaciones) | 0,7700 | 0,8088 | 0,8132 | +0,00650 (−0,00026 a +0,01326) |
| `kauppila_plus_full_xray` (aditivo) | 0,7699 | 0,8082 | 0,8137 | +0,00698 (+0,00023 a +0,01372) |
| `spatial_plus_full_xray` (aditivo) | 0,7699 | 0,8084 | 0,8140 | +0,00722 (+0,00054 a +0,01391) |
| `kauppila_plus_three_view` (aditivo) | 0,7703 | 0,8087 | 0,8133 | +0,00654 (+0,00006 a +0,01302) |
| `spatial_plus_three_view` (aditivo) | 0,7703 | 0,8088 | 0,8136 | +0,00692 (+0,00066 a +0,01317) |

Las diferencias estrictamente aditivas al incorporar anotaciones sobre los embeddings congelados son prácticamente nulas y todos sus intervalos del 95 % incluyen el cero:

- Sobre `full_xray`: `+Kauppila` cambia el índice C en `−0,00002` (`−0,00101` a `+0,00097`) en total, `−0,00042` (`−0,00159` a `+0,00074`) en circulatoria y `−0,00032` (`−0,00164` a `+0,00099`) en vascular; `+marcas 28×10` lo cambia en `−0,00001`, `−0,00023` y `−0,00008`.
- Sobre `three_view`: `+Kauppila` cambia el índice C en `+0,00033` (`−0,00083` a `+0,00148`) en total, `−0,00007` (`−0,00160` a `+0,00147`) en circulatoria y `+0,00004` (`−0,00165` a `+0,00173`) en vascular; `+marcas 28×10` lo cambia en `+0,00028`, `−0,00002` y `+0,00042` (`−0,00212` a `+0,00297`).

El mismo patrón se repite en el cribado al 10 % ([ablation_screening_10pct.csv](results/prognosis/ablation_screening_10pct.csv)): en `clinical_50_64`, `full_xray` alcanza `AUC = 0,7266` (`61` captaciones en total) y `0,7711` (`22` en vascular), frente a `0,7258` (`61`) y `0,7726` (`22`) con `kauppila_plus_full_xray`, o `0,7243` (`62`) y `0,7665` (`21`) con `spatial_plus_full_xray`.

### Dependencia espacial y perfil residual comparado

Las pruebas de oclusión confirman que el cabezal espacial depende de la región prevertebral ([mask_recoverability.csv](results/specificity/mask_recoverability.csv)): el `R²` para recuperar `focal_score` cae de `0,676` en `full_xray` a `0,158` en `aorta_blurred`, frente a `0,510` en `vertebral_shift`, `0,656` en `anterior_shift` y `0,663` en `random_shift`. Sin embargo, al residualizar cada señal frente a `G_aorta_blurred` y ajustar por clínica ([residual_signal_comparison.csv](results/specificity/residual_signal_comparison.csv)), las tres presentan un perfil de asociación muy similar y no específico de causa vascular:

| Residuo (ajustado por clínica y `G_aorta_blurred`) | HR vascular (`n=4.900`) | HR respiratoria (`n=4.900`) | OR lesión ECG (`n=4.272`) | OR enfisema tórax (`n=4.272`) |
|---|---:|---:|---:|---:|
| `R_prevertebral_occlusion` (sin anotaciones) | 1,172 (1,067–1,288) | 1,435 (1,154–1,783) | 1,194 (1,022–1,395) | 1,103 (0,976–1,246) |
| `R_spatial_marks` (marcas `28 × 10`) | 1,145 (1,049–1,249) | 1,374 (1,160–1,628) | 1,289 (1,114–1,492) | 1,268 (1,128–1,425) |
| `R_kauppila_24` (Kauppila 0–24) | 1,162 (1,058–1,275) | 1,416 (1,169–1,714) | 1,362 (1,171–1,583) | 1,301 (1,139–1,487) |

En la evaluación con reajuste jackknife completo del residuo de marcas espaciales ([alerts.csv](results/specificity/alerts.csv) y [jackknife_refit.csv](results/specificity/jackknife_refit.csv)), añadir `R_spatial_marks` sobre clínica y `G_aorta_blurred` produjo `ΔC = +0,00387` (`−0,00053` a `+0,00827`) y llevó las captaciones vasculares en 490 avisos globales de `124` a `125` (igual que la clínica sola).

## Limitaciones

1. **Cohorte histórica y ausencia de validación externa:** NHANES II (1976–1980) precede a la prevención cardiovascular contemporánea, no incluye radiografías lumbares de mujeres menores de 50 años y no se ha replicado en una cohorte independiente con mortalidad y lectura radiológica estandarizada (como NHANES 2013–2014 DXA, cuyas imágenes y enlaces requieren acceso restringido).
2. **Alcance de la incertidumbre:** los intervalos BRR y jackknife reajustan las dos etapas estadísticas pero mantienen fijos los cinco pliegues exteriores, el codificador congelado, el localizador ResNet-18 y los predictores de la ablación supervisada; no se aplica corrección por comparaciones múltiples.
3. **Anotaciones de la ablación:** tanto Kauppila como las marcas espaciales sobre las 348 radiografías de desarrollo proceden de un único lector sin adjudicación radiológica independiente.
4. **Carácter descriptivo:** los análisis principales describen la muestra enlazada sin ponderación poblacional y la identificación retrospectiva de fallecimientos no estima el beneficio causal de una intervención preventiva.

## Estructura y reproducción

```text
src/aac/
├── geometry.py          # Rectificación de banda anterior y vertebral (L1-L4)
├── survey.py            # Cox de Breslow, varianza por UPM, riesgos competitivos y métricas con empates
├── vision/              # Localizador ResNet-18, extracción de vistas, controles y cabezal espacial
├── prognosis/           # Validación anidada (PRESS ponderado), cribado, BRR, supervivencia, ablación y fusión 768d
├── specificity/         # Brechas de edad por vista, oclusión prevertebral, ECG, tórax y controles
├── run.py               # Ejecutor completo sobre datos privados
└── verify.py            # Verificador público de tablas agregadas
```

Comprobación pública sin datos de participantes (detalles en [docs/reproduction.md](docs/reproduction.md)):

```bash
python -m pip install -e ".[dev]"
python -m aac
python -m aac.verify results
python -m unittest discover -s tests -v
```

El repositorio contiene únicamente código, documentación y 20 tablas agregadas sin identificadores individuales (`results/SHA256SUMS`).

**Fuentes de datos y modelos externos:** [NHANES II](https://wwwn.cdc.gov/nchs/nhanes/nhanes2/Default.aspx) · [Radiografías lumbares NCHS](https://wwwn.cdc.gov/Nchs/data/nhanes2/NH2_Xray.htm) · [Seguimiento de mortalidad 1992](https://www.cdc.gov/nchs/data/series/sr_01/sr01_038.pdf) · [EmbeddingGemma Biomed](https://huggingface.co/google/embeddinggemma-biomed).
