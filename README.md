# Predicción del Billboard 100 con Árbol de Decisión

## Descripción
Ejercicio de Machine Learning supervisado basado en el libro *Aprende Machine Learning* de Juan Ignacio Bagnato. El objetivo es predecir si una canción alcanzará el número uno (`top = 1`) en la lista Billboard 100 a partir de sus características y de datos del artista.

## Dataset
- Archivo: `data/artists_billboard_fix3.csv`
- Registros: 635 canciones
- Variable objetivo: `top` (0 = No llegó al Nº1, 1 = Llegó al Nº1)
- Distribución: 494 canciones (No) y 141 canciones (Sí)

## Flujo de trabajo
1. Análisis Exploratorio (EDA).
2. Limpieza e ingeniería de características (`edad_en_billboard`).
3. Codificación y análisis estadístico (Spearman y Chi-cuadrado).
4. Selección de variables.
5. Modelado con Árbol de Decisión (`entropy`, `class_weight={1:3.5}`, KFold 10).

## Resultados principales
| Medida | Exactitud |
|---|---|
| Árbol, datos de entrenamiento | 64,6% |
| Árbol, validación cruzada (10 particiones) | 63,9% |
| Referencia: responder siempre "no llega al Nº1" | 77,8% |

El árbol tiene menor exactitud global que la referencia. Esto se relaciona con el desbalance de clases (141 canciones Nº1 frente a 494): se dio más peso a las canciones Nº1 (`class_weight={1:3.5}`) para detectarlas mejor, a costa de más falsas alarmas. La referencia, en cambio, no detecta ninguna.

Ejemplos de predicción:
- *Havana* (Camila Cabello): predice que llega al Nº1.
- *Believer* (Imagine Dragons): predice que no llega al Nº1.

**Próximo paso:** medir recall y precisión para la clase Nº1 con datos no usados en el entrenamiento.

## Estructura
- `data/artists_billboard_fix3.csv`
- `notebooks/Arbol_Decision.ipynb`

## Cómo ejecutar
```bash
pip install -r requirements.txt
jupyter notebook notebooks/Arbol_Decision.ipynb
```

## Autor
Autor: Paula Venegas Soto
GitHub: https://github.com/paulavsoto