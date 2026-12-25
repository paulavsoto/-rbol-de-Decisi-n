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
- Precisión en entrenamiento: 64.57%
- *Havana* (Camila Cabello) → Predicción: 1 (83.7%).
- *Believer* (Imagine Dragons) → Predicción: 0 (88.8%).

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