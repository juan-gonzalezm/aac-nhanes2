# Métodos

Español · [English](methods.en.md)

## 1. Origen del enfoque, cohorte y desenlaces

El proyecto comenzó intentando extraer señal de calcificación aórtica abdominal en radiografías laterales lumbares mediante representaciones visuales auto-supervisadas de propósito general (**DINOv3**), que se descartaron por bajo rendimiento antes de plantear cualquier publicación. El paso posterior a representaciones congeladas de **EmbeddingGemma Biomed** mostró que la radiografía contiene señal asociada a la edad biológica y a la mortalidad longitudinal sin requerir etiquetas de calcificación. Por ello, el análisis principal evalúa exclusivamente representaciones congeladas sin anotaciones de calcio, y reserva las anotaciones de un único lector (puntuación de Kauppila 0–24 y marcas espaciales) para una ablación explícita de valor añadido.

Se emplearon las radiografías laterales de columna lumbar de **NHANES II (1976–1980)** —adquiridas en varones de 25 a 74 años y mujeres de 50 a 74 años, con edades registradas hasta 75 años tras el enlace— vinculadas al seguimiento de mortalidad del NCHS hasta el 31 de diciembre de 1992. Se mantuvieron estrictamente disjuntas las 348 radiografías con anotación manual (empleadas únicamente en la ablación supervisada) y los 5.814 adultos con estado vital conocido que integran la cohorte pronóstica.

Los análisis se organizan en cuatro subconjuntos:

- **`all_adults` (`n = 5.814`, 64 UPM en 32 estratos):** cohorte pronóstica completa; referencia demográfica con edad centrada, edad al cuadrado y sexo.
- **`clinical_all` (`n = 4.900`, 62 UPM activas en 32 estratos):** casos completos con perfil clínico ampliado (edad, edad², sexo, indicador racial de la base original, tabaquismo actual y previo, diabetes, presión arterial sistólica y diastólica, antecedente de hipertensión, colesterol total, colesterol HDL, infarto previo e ictus previo).
- **`age_sex_50_64` (`n = 2.269`, 64 UPM):** adultos de 50 a 64 años sin infarto ni ictus registrados al examen; referencia demográfica con sexo, edad, edad², cambio de pendiente a los 60 años e interacciones con sexo.
- **`clinical_50_64` (`n = 1.911`):** casos completos del subgrupo de 50 a 64 años con el perfil clínico ampliado (sin infarto ni ictus previos por elegibilidad).

Los desenlaces de mortalidad se definen por causa básica CIE-9: todas las causas (`all_cause`), causa circulatoria (`circulatory`, 390–459), compuesto vascular (`vascular`, 410–414, 430–438 y 440–448; incluye cardiopatía isquémica, enfermedad cerebrovascular —incluidos ictus hemorrágicos— y enfermedad arterial periférica/aórtica), cardiopatía isquémica (`ihd`, 410–414), causa respiratoria (`respiratory`, 460–519) y neoplasias (`cancer`, 140–239). Todos los supervivientes superan los 10 años de seguimiento (día 3.652), lo que permite definir desenlaces binarios a 10 años (`all_cause_10y`, `circulatory_10y`, `vascular_10y`) tratando los fallecimientos por otras causas dentro del horizonte como ausencia del evento específico.

## 2. Localización vertebral y vistas anatómicas

Las 20 esquinas vertebrales de L1–L5 se localizan mediante un conjunto de cinco redes ResNet-18 con decodificador piramidal bilineal (`src/aac/vision/localizer.py`). Cada radiografía se redimensiona a $464 \times 384$ en tres canales (intensidad recortada a percentiles 1 y 99,5, y dos ecualizaciones adaptativas CLAHE con límites 2 y 4). La salida de $116 \times 96$ se entrena frente a mapas gaussianos con entropía cruzada binaria ponderada ($\text{pos\_weight} = 35$) enmascarando esquinas invisibles. En inferencia se promedian las probabilidades de las cinco semillas y se decodifica cada esquina mediante el centroide en una ventana $7 \times 7$ alrededor del máximo.

A partir del borde anterior interpolado de L1–L4, con anchura vertebral mediana $w$ y altura mediana $h$ (`src/aac/geometry.py`), se rectifican dos bandas de $448 \times 160$ píxeles con margen vertical de $0{,}25h$:

- **Banda anterior (`anterior_band`):** $[-1{,}35w,\; +0{,}12w]$ respecto al borde anterior.
- **Banda vertebral (`vertebral_band`):** $[+0{,}05w,\; +1{,}25w]$ sobre los cuerpos vertebrales.

Se generan además la placa completa redimensionada a $336 \times 280$ con CLAHE (`full_xray`) y una versión con oclusión gaussiana (`aorta_blurred`, núcleo $41 \times 41$, $\sigma = 15$) sobre el polígono prevertebral $[-1{,}45w,\; +0{,}05w]$. Para las pruebas de control espacial se aplican tres oclusiones de idéntica área desplazando el polígono hacia anterior (`anterior_shift`), hacia los cuerpos vertebrales (`vertebral_shift`) y hacia la posición de mínimo solapamiento entre 32 desplazamientos aleatorios (`random_shift`).

Todas las vistas se codifican con **EmbeddingGemma Biomed** congelado (revisión `a25d1dc4e8aa30d1c18f0dec5562e8fdeb08ef56`), produciendo vectores globales de 768 dimensiones por vista (`three_view` concatena `full_xray`, `anterior_band` y `vertebral_band` en 2.304 dimensiones) y activaciones espaciales sobre la banda anterior.

## 3. Validación anidada y selección de penalización

Para impedir que los desenlaces de una unidad primaria de muestreo (UPM) de prueba contaminen los predictores derivados de embeddings, todas las regresiones de primera etapa se anidan en cinco pliegues exteriores agrupados por UPM (`src/aac/prognosis/nested.py`). En cada pliegue exterior $j \in \{0,\dots,4\}$:

- Las predicciones para el pliegue de prueba $j$ se ajustan únicamente sobre $f \neq j$.
- Las variables de entrenamiento para cada pliegue interno $h \neq j$ se ajustan exclusivamente sobre $(f \neq j) \land (f \neq h)$.

Por simetría de pares excluidos, cada cohorte y réplica ejecuta $5 + \binom{5}{2} = 15$ ajustes de primera etapa. Cada ajuste recalcula desde cero: (i) los modelos de Cox basales sobre edad, edad² y sexo para obtener los residuos de martingala de mortalidad total y circulatoria; (ii) la estandarización ponderada de los embeddings de la vista evaluada; y (iii) la regresión ridge para edad cronológica ($\lambda \in \{300, 800, 2000\} \cdot p/768$) y para cada residuo de martingala ($\lambda \in \{1500, 4000, 10000\} \cdot p/768$).

**PRESS exacto sobre participantes únicos en remuestreo:** cuando BRR o jackknife asignan multiplicidades $w_i \in \{0, 1, 2, \dots\}$ por UPM, expandir filas duplicadas contaminaría la validación cruzada dejar-uno-fuera porque la copia gemela permanecería en entrenamiento. `weighted_ridge_press` resuelve el sistema ponderado sobre participantes únicos con $w_i > 0$ ($N_w = \sum_i w_i$) y evalúa el residuo exacto al omitir simultáneamente todas las copias del participante $i$:

$$e_i^{(-i)} = \frac{r_i}{1 - h_i}, \qquad h_i = \frac{w_i}{N_w} + w_i\, a_i^\top \bigl(A^\top W A + \lambda I\bigr)^{-1} a_i,$$

minimizando $\frac{1}{N_w} \sum_i w_i \bigl(e_i^{(-i)}\bigr)^2$. Esta identidad está verificada numéricamente frente al reajuste por fuerza bruta en forma primal ($m \ge p$) y dual ($m < p$) en `tests/test_press_and_nested.py`.

## 4. Evaluación pronóstica principal (sin anotaciones de calcio)

Sobre el mismo conjunto de referencia $X$ (`baseline`) se comparan vistas congeladas sin ninguna anotación de calcificación:

- **`age_gap_only`:** añade únicamente la brecha de edad ($\widehat{A} - A$) estimada en `three_view`, sin emplear etiquetas de mortalidad en la primera etapa.
- **`vertebral_band`, `anterior_band`, `aorta_blurred`, `full_xray`, `three_view`:** añaden la brecha de edad y los residuos de martingala predichos de mortalidad total y circulatoria obtenidos desde los embeddings congelados de cada vista.

**Supervivencia (`src/aac/prognosis/survival.py`):** en `clinical_all` (`n = 4.900`) se ajustan modelos de Cox por causa específica fuera de muestra y se evalúa la concordancia de Harrell con asignación de $0{,}5$ a empates exactos (`c_index`). La incertidumbre de los contrastes entre modelos y entre vistas (`full_xray` vs `aorta_blurred`, `anterior_band` vs `vertebral_band`, `three_view` vs `age_gap_only`) se estima mediante jackknife emparejado por UPM de 64 réplicas con reajuste completo de ambas etapas ($t_{0{,}975;\,32}$).

**Cribado a cupo fijo (`src/aac/prognosis/screen.py`):** en `age_sex_50_64` (`n = 2.269`) y `clinical_50_64` (`n = 1.911`), cada desenlace a 10 años se modela con regresión logística L2 ($\lambda = 2$, intercepto libre) dentro de cada pliegue exterior. En presupuestos del 5 % al 30 % (principal: 10 %), las cuotas se asignan por pliegue mediante restos mayores (Hamilton) y los casos captados se calculan con promediado analítico de empates en la frontera (`tie_averaged_hits`). La incertidumbre se estima mediante BRR ortogonal de Hadamard de 64 réplicas sobre los 32 estratos ($t_{0{,}975;\,32}$), reajustando ambas etapas, y la sensibilidad al reparto mediante 30 particiones aleatorias alternativas de las 64 UPM (`stability.csv`).

## 5. Especificidad anatómica sin anotaciones

Para analizar qué captura cada región anatómica sin utilizar etiquetas de mortalidad ni de calcificación (`src/aac/specificity/residual.py`), se estima la edad cronológica por separado en `full_xray`, `aorta_blurred`, `anterior_band` y `vertebral_band` mediante regresión ridge ($\alpha = 1.200$) con validación cruzada de 5 pliegues exteriores y 4 interiores por UPM. Sea $g_v = (\widehat{A}_v - A)/10$ y $d = (1, a, a^2, s, as)$. En cada entrenamiento se decorrelaciona la brecha de edad frente a edad y sexo:

$$G_v = g_v - d^\top \hat{\gamma}_v.$$

Con $e = (d, G_{\text{difusa}}, G_{\text{difusa}}^2, a\, G_{\text{difusa}}, s\, G_{\text{difusa}})$, se define además el residuo de edad aparente sensible a la oclusión prevertebral:

$$R_{\text{prevertebral\_occlusion}} = G_{\text{full\_xray}} - e^\top \hat{\delta}.$$

Esta magnitud cuantifica la diferencia residual entre ambas representaciones, sin atribuirla causalmente de forma exclusiva a la pared aórtica. Sobre `clinical_all` (`n = 4.900`) y sobre el subconjunto común con electrocardiograma y radiografía de tórax (`n = 4.272`, códigos de lesión en `nh2ecg.dat` posición 62 y enfisema presuntivo en `5252.txt` posición 635, códigos 2 o 4 frente a 9), se estiman HR y OR por desviación estándar ajustados por clínica con varianza por linealización de Taylor sobre los 32 estratos (`age_gap_specificity.csv`).

## 6. Fusión multimodal directa (`0` vs `1` vs `3` vs `768` dimensiones)

Para contrastar la compresión en dos etapas frente a la fusión directa del embedding completo de `full_xray` (`src/aac/prognosis/fusion.py`), se ajustan modelos de Cox-Ridge con penalización diferenciada en `clinical_all` (`n = 4.900`): las 14 covariables clínicas llevan penalización mínima ($\lambda_{\text{clínica}} = 10^{-6}$) y las 768 dimensiones visuales estandarizadas comparten una penalización L2 $\lambda \in \{300, 1.000, 3.000, 10.000, 30.000, 100.000\}$ seleccionada estrictamente dentro de cada pliegue exterior mediante validación cruzada interna por UPM maximizando la log-verosimilitud parcial de Verweij y Van Houwelingen ($\ell_{\text{tr}}(\hat{\beta}_{-k}) - \ell_{-k}(\hat{\beta}_{-k})$). La optimización emplea gradiente exacto de Breslow en $O(np)$ mediante L-BFGS-B (verificado frente al solver Newton `cox_fit` en `tests/test_survey_and_ties.py`), evaluado con el mismo jackknife de 64 UPM (`multimodal_fusion.csv`). En `clinical_50_64` (`n = 1.911`) se aplica el análogo logístico con penalización $\lambda_{\text{clínica}} = 2$ y $\lambda_{\text{visual}}$ elegida por pérdida logarítmica interna (`multimodal_fusion_screening.csv`).

## 7. Ablación estrictamente aditiva de supervisión débil

Sobre las 348 radiografías disjuntas de desarrollo se evalúan dos variantes de supervisión débil (`src/aac/prognosis/ablation.py`, `src/aac/vision/spatial_head.py`):

1. **Kauppila 0–24 (`kauppila_24`):** regresión ridge (`RidgeCV`) sobre las 8 zonas aórticas ($4 \times 2$ bloques promediados desde la rejilla $28 \times 10 \times 768$ de EmbeddingGemma Biomed, $6.144$ dimensiones) prediciendo $\log(1 + \text{Kauppila})$. Se evalúa mediante validación cruzada 5-fold en las 348 radiografías (`kauppila_dev_cv.csv`) y se infiere sobre los 5.814 adultos.
2. **Marcas espaciales (`spatial_marks_28x10`):** cabezal convolucional con atención axial por columna sobre la rejilla $28 \times 10 \times 768$ (entrenado con las marcas puntuales de 348 placas y 40 máscaras en rejilla $112 \times 40$), que produce dos escalares (`focal_score`, `extent_score`), junto con su ablación de resolución nativa $84 \times 30$ (`spatial_head_ablation.csv`).

Ambos predictores se evalúan solos y añadidos de forma estrictamente aditiva (conservando las 3 proyecciones completas) tanto sobre `full_xray` como sobre `three_view` en el mismo jackknife emparejado de 64 réplicas sobre `clinical_all` (`ablation_weak_supervision.csv`), en el cribado al 10 % en 50–64 años (`ablation_screening_10pct.csv`), en recuperabilidad bajo oclusión (`mask_recoverability.csv`, 2.000 remuestreos emparejados por UPM) y en comparación directa de residuos frente a `R_prevertebral_occlusion` (`residual_signal_comparison.csv`, `alerts.csv`, `jackknife_refit.csv`). Nota sobre geometría: el entrenamiento supervisado sobre las 348 placas de desarrollo conservó los recortes originales asociados a las etiquetas manuales para no desplazar las marcas, mientras que la inferencia sobre la cohorte pronóstica empleó el localizador ResNet-18 de cinco semillas.

## 8. Limitaciones

- NHANES II es una cohorte histórica (1976–1980) de radiografías en película digitalizada, anterior a la prevención cardiovascular actual y sin mujeres menores de 50 años en esta serie; no existe todavía validación externa con seguimiento de mortalidad.
- Los intervalos BRR y jackknife reajustan ambas etapas estadísticas pero mantienen fijos los cinco pliegues exteriores, el codificador EmbeddingGemma Biomed, el localizador ResNet-18 y los predictores entrenados en el conjunto de desarrollo; no se corrige por multiplicidad.
- Las etiquetas de Kauppila y las marcas espaciales de la ablación proceden de un único lector sin adjudicación independiente.
- Los análisis describen la muestra enlazada sin ponderación poblacional y no estiman el efecto causal de intervenciones clínicas derivadas de las alertas.
