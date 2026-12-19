# Métodos

## 1. Cohorte y desenlaces

El estudio utiliza radiografías laterales de columna lumbar de la encuesta NHANES II (1976–1980), adquiridas en varones de 25 a 74 años y mujeres de 50 a 74 años (con edades registradas hasta 75 años tras el enlace), vinculadas al seguimiento de mortalidad del NCHS hasta el 31 de diciembre de 1992. Se separaron de forma disjunta 348 radiografías utilizadas para el desarrollo supervisado de localización y detección espacial (40 de ellas con relectura mediante máscara) de las 5.814 personas con estado vital conocido que integran la cohorte pronóstica.

Los análisis se organizan en cuatro subconjuntos:

- **`all_adults` (`n = 5.814`, 64 UPM en 32 estratos):** cohorte pronóstica completa; referencia demográfica con edad centrada, edad al cuadrado y sexo.
- **`clinical_all` (`n = 4.900`, 62 UPM activas en 32 estratos):** casos completos con perfil clínico ampliado (edad, edad², sexo, indicador racial de la base original, tabaquismo actual y previo, diabetes, presión arterial sistólica y diastólica, antecedente de hipertensión, colesterol total, colesterol HDL, infarto previo e ictus previo).
- **`age_sex_50_64` (`n = 2.269`, 64 UPM):** adultos de 50 a 64 años sin infarto ni ictus registrados al examen; referencia demográfica con sexo, edad, edad², cambio de pendiente a los 60 años e interacciones con sexo.
- **`clinical_50_64` (`n = 1.911`):** casos completos del subgrupo de 50 a 64 años con el perfil clínico ampliado (sin infarto ni ictus previos por criterio de elegibilidad).

Los desenlaces de mortalidad se definen mediante la causa básica CIE-9: todas las causas (`all_cause`), causa circulatoria (`circulatory`, códigos 390–459), compuesto vascular (`vascular`, códigos 410–414, 430–438 y 440–448; incluye cardiopatía isquémica, enfermedad cerebrovascular —incluidos ictus hemorrágicos— y enfermedad arterial periférica/aórtica), cardiopatía isquémica (`ihd`, 410–414), causa respiratoria (`respiratory`, 460–519) y neoplasias (`cancer`, 140–239). Todos los participantes supervivientes superan los 10 años de seguimiento (día 3.652), lo que permite definir desenlaces binarios a 10 años (`all_cause_10y`, `circulatory_10y`, `vascular_10y`) tratando los fallecimientos por otras causas dentro del horizonte como ausencia del evento específico.

## 2. Localización vertebral y extracción de vistas

La localización de las 20 esquinas vertebrales (L1–L5) se realiza mediante un conjunto de cinco redes ResNet-18 con decodificador piramidal bilineal (`src/aac/vision/localizer.py`). Cada radiografía se redimensiona a $464 \times 384$ y se representa en tres canales (intensidad recortada a percentiles 1 y 99,5, y dos ecualizaciones adaptativas CLAHE con límites 2 y 4). La salida de $116 \times 96$ se entrena contra mapas gaussianos con pérdida de entropía cruzada binaria ponderada ($\text{pos\_weight} = 35$) enmascarando esquinas invisibles. En inferencia se promedian las probabilidades de las cinco semillas y se decodifica cada esquina mediante el centroide en una ventana $7 \times 7$ alrededor del máximo.

A partir del borde anterior interpolado de L1–L4, con anchura vertebral mediana $w$ y altura mediana $h$ (`src/aac/geometry.py`), se rectifican dos bandas de $448 \times 160$ píxeles con margen vertical de $0{,}25h$ en cada extremo:

- **Banda anterior (`anterior_band`):** $[-1{,}35w,\; +0{,}12w]$ respecto al borde anterior.
- **Banda vertebral (`vertebral_band`):** $[+0{,}05w,\; +1{,}25w]$ sobre los cuerpos vertebrales.

Adicionalmente se construye la placa completa redimensionada a $336 \times 280$ con CLAHE (`full_xray`) y una versión con oclusión gaussiana (`aorta_blurred`, núcleo $41 \times 41$, $\sigma = 15$) sobre el polígono prevertebral $[-1{,}45w,\; +0{,}05w]$. Para el análisis de especificidad espacial se generan tres perturbaciones de control con idéntica área y mismo filtro gaussiano desplazando el polígono hacia anterior (`anterior_shift`), hacia los cuerpos vertebrales (`vertebral_shift`) y hacia la posición de mínimo solapamiento entre 32 desplazamientos aleatorios (`random_shift`).

## 3. Representación visual congelada y cabezal espacial

Todas las vistas se codifican con **EmbeddingGemma Biomed** congelado (revisión `a25d1dc4e8aa30d1c18f0dec5562e8fdeb08ef56`), obteniendo un vector global de 768 dimensiones por vista y activaciones espaciales de $84 \times 30 \times 768$ en la banda anterior.

El único cabezal supervisado utilizado en el estudio (`src/aac/vision/spatial_head.py`) opera sobre la rejilla $28 \times 10 \times 768$ (promedio de bloques $3 \times 3$) mediante proyección a 64 canales, convoluciones residuales $(5 \times 3)$, coordenadas normalizadas $(y, x, y^2, x^2)$, convolución dilatada vertical y una capa de atención axial por columna. Se entrena en el conjunto de desarrollo de 348 radiografías con puntos (y 40 con máscara en rejilla $112 \times 40$) con pérdida binaria equilibrada para dos salidas: evidencia focal media (`focal_score`) y extensión media (`extent_score`). Como ablación de resolución se evalúa también la variante nativa de $84 \times 30$ sin atención axial (`results/vision/spatial_head_ablation.csv`).

Nota sobre geometría: el entrenamiento del cabezal en las 348 imágenes de desarrollo conservó los recortes originales asociados a las etiquetas manuales para no desplazar las marcas, mientras que la inferencia sobre la cohorte pronóstica de 5.814 placas empleó el localizador ResNet-18 de cinco semillas.

## 4. Validación anidada y selección de penalización

Para evitar que los desenlaces de una unidad primaria de muestreo (UPM) de prueba influyan en el aprendizaje de los predictores derivados de embeddings, todas las regresiones de primera etapa se anidan dentro de cinco pliegues exteriores agrupados por UPM (`src/aac/prognosis/nested.py`). En cada turno exterior $j \in \{0,\dots,4\}$:

- Las predicciones sobre el pliegue de prueba $j$ se obtienen ajustando con los pliegues $f \neq j$.
- Las variables de entrenamiento para cada pliegue interno $h \neq j$ se generan ajustando exclusivamente con $(f \neq j) \land (f \neq h)$.

Por simetría de pares excluidos, cada cohorte y réplica requiere $5 + \binom{5}{2} = 15$ ajustes de primera etapa. En cada ajuste se recalculan desde cero: (i) los modelos de Cox basales sobre edad, edad² y sexo para obtener los residuos de martingala de mortalidad total y circulatoria; (ii) la estandarización ponderada de los embeddings concatenados de tres vistas ($3 \times 768 = 2.304$ columnas); y (iii) la regresión ridge para edad cronológica ($\lambda \in \{300, 800, 2000\} \cdot p/768$) y para cada residuo de martingala ($\lambda \in \{1500, 4000, 10000\} \cdot p/768$).

**PRESS exacto sobre participantes únicos en remuestreo:** cuando se aplican multiplicidades $w_i \in \{0, 1, 2, \dots\}$ por UPM (BRR o jackknife), la expansión de filas duplicadas contaminaría el criterio LOO tradicional porque la copia gemela permanecería en entrenamiento. Para evitarlo, `weighted_ridge_press` resuelve el sistema ponderado únicamente sobre participantes distintos con $w_i > 0$ ($N_w = \sum_i w_i$) y evalúa el residuo exacto al omitir simultáneamente todas las copias del participante $i$:

$$e_i^{(-i)} = \frac{r_i}{1 - h_i}, \qquad h_i = \frac{w_i}{N_w} + w_i\, a_i^\top \bigl(A^\top W A + \lambda I\bigr)^{-1} a_i,$$

minimizando $\frac{1}{N_w} \sum_i w_i \bigl(e_i^{(-i)}\bigr)^2$. Esta identidad se verifica numéricamente frente al reajuste por fuerza bruta tanto en forma primal ($m \ge p$) como dual ($m < p$) en `tests/test_press_and_nested.py`.

## 5. Modelos comparados e inferencia

En cribado y supervivencia se comparan cuatro estrategias sobre el mismo conjunto de referencia $X$:

1. **`baseline`:** $X$.
2. **`supervised_aac`:** $X$, `focal_score`, `extent_score`.
3. **`global_embeddings`:** $X$, brecha de edad ($\widehat{A} - A$), residuo predicho de mortalidad total y residuo predicho de mortalidad circulatoria.
4. **`combined`:** $X$, `focal_score`, `extent_score`, brecha de edad y residuo predicho de mortalidad total.

**Cribado a cupo fijo (`src/aac/prognosis/screen.py`):** para cada desenlace a 10 años se ajusta una regresión logística con penalización L2 ($\lambda = 2$, intercepto libre) dentro de cada pliegue exterior. En los presupuestos del 5 % al 30 % (principal: 10 %) se asigna el mismo cupo por pliegue mediante reparto de restos mayores (Hamilton) y se calcula el número esperado de casos captados promediando analíticamente los empates en la frontera (`tie_averaged_hits`). La incertidumbre emparejada se estima mediante replicación equilibrada repetida (BRR) con 64 réplicas ortogonales de Hadamard sobre los 32 estratos ($t_{0{,}975;\,32}$), reajustando ambas etapas en cada réplica. Además se evalúan 30 particiones aleatorias alternativas de las 64 UPM para cuantificar la sensibilidad al reparto.

**Supervivencia (`src/aac/prognosis/survival.py`):** en seguimiento completo hasta 1992 se ajustan modelos de Cox por causa específica con incidencia acumulada a 10 años bajo riesgos competitivos (estimador discreto de Aalen–Johansen). La concordancia de Harrell (`c_index`) concede $0{,}5$ a los empates exactos. La incertidumbre de las diferencias de índice C en `clinical_all` (`n = 4.900`) se estima mediante jackknife emparejado por UPM de 64 réplicas (omitiendo una UPM y duplicando su pareja del mismo estrato) con reajuste completo de ambas etapas.

## 6. Análisis de especificidad anatómica y carga residual

Para estudiar la señal focal independientemente de las etiquetas de mortalidad (`src/aac/specificity/residual.py`), se estima la edad cronológica únicamente desde la vista desenfocada `aorta_blurred` mediante regresión ridge ($\alpha = 1.200$) con validación cruzada de 5 pliegues exteriores y 4 interiores agrupados por UPM. Sea $g = (\widehat{A}_{\text{difusa}} - A)/10$, $d = (1, a, a^2, s, as)$ y $e = (d, g, g^2, ag, sg)$. Dentro de cada entrenamiento se ajustan dos regresiones lineales sin utilizar mortalidad:

$$G = g - d^\top \hat{\gamma}, \qquad R = \text{focal\_score} - e^\top \hat{\delta}.$$

Se evalúan: (i) la recuperabilidad $R^2$ fuera de muestra de `focal_score`, `extent_score` y `age` desde las cinco vistas con 2.000 remuestreos emparejados por UPM; (ii) las razones de tasas instantáneas (HR por DE) de $R$ y $G$ ajustadas por el perfil clínico ampliado mediante linealización de Taylor en 32 estratos y mediante jackknife emparejado de 64 réplicas con reajuste completo; (iii) las razones de momios (OR por DE) transversales frente a lesión isquémica en ECG (`nh2ecg.dat`, posición 62) y enfisema presuntivo en radiografía de tórax (`5252.txt`, posición 635, códigos 2 o 4 frente a 9); y (iv) el incremento en índice C, AUC a 10 años y captación global al 10 % (con promediado exacto de empates) al añadir $R$ a clínica y $G$.

## 7. Limitaciones

- Las anotaciones espaciales proceden de un único lector sin adjudicación radiológica externa; las 40 máscaras se seleccionaron en parte por patrones y discrepancias previas.
- NHANES II es una cohorte histórica (1976–1980) con placas digitalizadas de película, práctica preventiva anterior a la era actual de estatinas y ausencia de mujeres menores de 50 años en la muestra radiográfica.
- Los intervalos BRR y jackknife reajustan las dos etapas estadísticas, pero mantienen fijos los cinco pliegues exteriores, el codificador EmbeddingGemma Biomed, los pesos del localizador, el cabezal espacial `28×10` y la selección de modelos. No se aplica corrección por comparaciones múltiples.
- Los análisis principales describen la muestra enlazada sin ponderación nacional (se incluye sensibilidad ponderada en `cause_specific_hr.csv`). Una muerte identificada retrospectivamente no equivale a una muerte evitada por una intervención clínica.
