# Examen final: Grupo 2 – Minería de datos II
Este proyecto utliza el set de datos `RA_groceries.csv` para realizar un analisis de reglas de asociacion y proponer decisiones estrategicas para el negocio. Ademas, implementa un flujo de datos automatizado mediante un pipeline usando la programacion orientada a objetos.

Se utilizo la metodologia CRISP-DM, bajo la cual se propusieron los siguientes objetivos:

- Identificar los productos que se compran juntos
- Conocer los tipos de compra que hacen los clientes 
- Sugerir productos al cliente
- Proponer estrategias de ubicación en tienda

## Estructura del proyecto
```
data/                       => Archivos .csv originales y procesados
reports/                    => Graficos y hallazgos generados
.gitignore                  => Archivos que no se deben de subir al repositorio
CRISP-DM.docx               => Informe tecnico 
notebook_groceries.ipynb    => Ejecucion completa del pipeline
pipeline_groceries.py       => Flujo del EDA, Reglas de asociacion y Clustering con POO
requirements.txt            => Versiones de las librerias utlizadas
```

## Hallazgos del negocio

Los productos comestibles son los que encabezan las ventas de este supermercado, especialmente la leche entera, vegetales, panecillos y gaseosas.

Productos de dispensa y conserva poseen gran cantidad de reglas, mientras que productos de mascotas y productos congelados poseen menor cantidad de reglas, lo que demuestra el comportamiento de los clientes y como algunas categorias de productos son mas sencillas de predecir que otras.

A pesar de que el 22% de las compras son de un solo producto, se observan reglas fuertes y que aparecen frecuentemente, como la compra de vegetales y leche entera, panecillos y leche entera o yogurt y leche entera. Se recomienda utilizar el metodo `.asesor` del pipeline para poder mostrar las estrategias recomendadas, en estos casos brinda la recomendacion de situar los productos en lugares cercanos.

## Realizado por:
- Coto Guevara Roberto
- Montoya Leiva Roberto
- Poveda Sánchez Claudio David
- Rojas Navarro Víctor Hugo
- Solano Solís Kendall Josué

## Dashboard (Streamlit)
Presentación interactiva de todos los resultados (EDA, reglas, recomendador, estrategias, segmentos y evaluación):

```
pip install -r requirements.txt
streamlit run app.py
```
