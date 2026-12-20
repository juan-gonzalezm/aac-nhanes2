# Escenario de prevención cardiovascular

[Descargar el simulador](../docs/simulador.html) · [Selección observada](selection.csv) · [Escenarios](scenarios.csv)

Para usar el simulador sin conexión, abre el archivo HTML en GitHub, pulsa «Download raw file» y abre la copia local en el navegador. No requiere instalar software ni introducir datos de pacientes.

## Pregunta y población

Si hubiera capacidad para revisar el riesgo cardiovascular de una de cada diez personas con una radiografía lumbar ya disponible, ¿cambiaría la selección al incorporar la imagen? Se comparan el perfil clínico y ese mismo perfil más las tres variables de la placa completa, con los [modelos finales](../docs/methods.md) y predicciones fuera de muestra a diez años.

En exploraciones iniciales con un rango de edad amplio, las listas cortas concentraban hombres de edad avanzada. Se eligió de forma exploratoria la franja de 50 a 64 años para estudiar una etapa anterior y limitar la influencia de la edad. Los [datos lumbares de NHANES II](https://wwwn.cdc.gov/Nchs/data/nhanes2/NH2_Xray.htm) incluyen a ambos sexos desde los 50 años. La exclusión de infarto o ictus previos aproxima un escenario de prevención primaria, sin garantizar la ausencia de otras enfermedades vasculares.

Entre los 2.269 participantes de esa franja sin esos antecedentes, 1.911 disponían del perfil clínico completo. El cupo del 10 % representa capacidad hipotética de revisión. No corresponde a un riesgo individual del 10 % ni a una recomendación de tratamiento. Se exploraron cupos del 5 % al 30 % por pasos de cinco puntos, sin elegir el mejor a posteriori.

## Qué ocurrió al priorizar a 191 personas

Cada desenlace tiene su propio modelo. Las causas vasculares son un subconjunto de las circulatorias. Las filas no se suman.

| Mortalidad a diez años | Fallecimientos | Solo clínica | Clínica e imagen | Personas seleccionadas por ambos | Fallecidos en ambas listas | Solo al añadir la imagen | Solo con clínica |
|---|---:|---:|---:|---:|---:|---:|---:|
| Vascular | 58 | 22 | 22 | 133 | 19 | 3 | 3 |
| Circulatoria | 78 | 23 | 27 | 125 | 20 | 7 | 3 |

La igualdad de los totales vasculares oculta cambios de composición. La imagen sustituyó a 58 de las 191 personas. Las 57 frente a 61 muertes por cualquier causa descritas en el estudio corresponden a otra predicción y no se usan para simular el efecto vascular.

## Qué presupone el simulador

El escenario inicial supone que un 50 % de las personas priorizadas iniciaría y mantendría estatinas gracias a la revisión. El 12 % de reducción relativa se inspira en la estimación global de mortalidad vascular por 1 mmol/L de descenso del LDL en [CTT, Lancet 2012](https://pmc.ncbi.nlm.nih.gov/articles/PMC3437972/). Es una extrapolación a diez años. La población, el seguimiento y las definiciones de muerte difieren. El resultado circulatorio, más amplio, se ofrece como sensibilidad adicional.

Se supone el mismo efecto proporcional en ambos grupos, tratamiento adicional independiente del riesgo dentro de cada lista y ausencia de daños. NHANES II no mide la respuesta a estas alertas. No se estimó la elegibilidad para tratamiento, la adherencia ni el efecto causal de un programa.

Para cada estrategia, con H fallecidos entre A seleccionados, N participantes y f igual a la fracción adicional tratada multiplicada por la reducción relativa asumida, el promedio hipotético de muertes evitadas por 1.000 evaluados es `1000 × H × f / N`. El cambio se calcula restando la estrategia clínica. Los extremos del [intervalo BRR emparejado](../results/prognosis/brr.csv) para la diferencia en casos por 1.000 se multiplican por f. Este rango conserva solo la incertidumbre de la selección con supuestos fijos.

| Escenario del 10 % | Solo clínica | Clínica e imagen | Cambio por 1.000 | Rango condicional |
|---|---:|---:|---:|---:|
| Vascular | 0,691 | 0,691 | 0,000 | −0,181 a +0,181 |
| Circulatorio | 0,722 | 0,848 | +0,126 | −0,165 a +0,416 |

El cálculo opcional de la probabilidad de evitar al menos una muerte en el programa completo usa `1 − (1 − f × H / A)^m`, bajo independencia y probabilidad homogénea, con m revisiones por 1.000 según el cupo nominal (100 para el 10 %). Para el promedio se usa el cupo observado, sujeto a redondeo por partición. La probabilidad marginal de cada programa no identifica la probabilidad de salvar una vida adicional gracias a la imagen.

## Reproducción desde la raíz

```bash
python -m analysis.simulate
python -m unittest discover -s tests -p test_simulation.py
```

Solo se necesita la biblioteca estándar para recalcular los 60 escenarios y actualizar los datos integrados en el HTML. Los archivos originales de results permanecen intactos. El programa comprueba cada recuento frente a screening.csv y cada diferencia frente a brr.csv.

Para regenerar también los solapamientos hacen falta las [entradas privadas](../docs/reproduction.md), el paquete instalado y PyTorch. El siguiente comando recalcula la selección en cada partición y exporta únicamente recuentos agregados. Se detiene si hay empates en el límite de selección.

```bash
AAC_DATA_ROOT=/ruta/a/datos python analysis/selection.py > selection.new.csv
diff analysis/selection.csv selection.new.csv
```
