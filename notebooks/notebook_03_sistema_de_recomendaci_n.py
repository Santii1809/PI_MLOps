# %% [markdown]
# # Etapa 4: Sistema de Recomendación (Basado en Contenido)
# Construimos y evaluamos el modelo de recomendación utilizando TF-IDF sobre
# la descripción y los géneros (`listed_in`), calculando similitud del coseno bajo demanda.

# %%
import pandas as pd
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import linear_kernel

catalogo = pd.read_csv("../datos/catalogo_unificado.csv").reset_index(drop=True)

# Combinamos descripción y géneros
texto = catalogo["description"].fillna("") + " " + catalogo["listed_in"].fillna("")
vectorizador = TfidfVectorizer(stop_words="english")
matriz_tfidf = vectorizador.fit_transform(texto)

print(f"Forma de la matriz TF-IDF dispersa: {matriz_tfidf.shape}")

# %% [markdown]
# ## 1. Función de recomendación

# %%
def recomendar(titulo: str, top_n: int = 5) -> list:
    consulta = titulo.strip().lower()
    coincidencias = catalogo[catalogo["title"].str.strip().str.lower() == consulta]
    if coincidencias.empty:
        return []
    
    posicion = coincidencias.index[0]
    # Calculamos similitud solo contra el título consultado (ahorro de RAM para Render)
    similitudes = linear_kernel(matriz_tfidf[posicion], matriz_tfidf).flatten()
    
    resultado = []
    for i in similitudes.argsort()[::-1]:
        nombre = catalogo.at[i, "title"]
        if nombre.strip().lower() == consulta or nombre in resultado:
            continue
        resultado.append(nombre)
        if len(resultado) == top_n:
            break
    return resultado

# Prueba rápida
print("Recomendaciones para 'Toy Story':", recomendar("Toy Story"))

# %% [markdown]
# ## 2. Evaluación mínima (muestra de 200 títulos al azar vs azar puro)

# %%
def obtener_generos(valor) -> set:
    if pd.isna(valor):
        return set()
    return {g.strip().lower() for g in str(valor).split(",") if g.strip()}

catalogo["generos_set"] = catalogo["listed_in"].apply(obtener_generos)

rng = np.random.default_rng(42)
muestra_idx = rng.choice(len(catalogo), size=200, replace=False)

aciertos_modelo = 0
aciertos_azar = 0
total_recomendaciones = 0

for idx in muestra_idx:
    generos_base = catalogo.at[idx, "generos_set"]
    if not generos_base:
        continue
    
    # 1. Evaluación del modelo TF-IDF
    similitudes = linear_kernel(matriz_tfidf[idx], matriz_tfidf).flatten()
    top_indices = [i for i in similitudes.argsort()[::-1] if i != idx][:5]
    for rec_idx in top_indices:
        if generos_base & catalogo.at[rec_idx, "generos_set"]:
            aciertos_modelo += 1
            
    # 2. Evaluación de 5 títulos elegidos al azar
    azar_indices = rng.choice([i for i in range(len(catalogo)) if i != idx], size=5, replace=False)
    for rec_idx in azar_indices:
        if generos_base & catalogo.at[rec_idx, "generos_set"]:
            aciertos_azar += 1
            
    total_recomendaciones += 5

print(f"Proporción de recomendaciones que comparten al menos un género:")
print(f"  - Modelo TF-IDF (descripción + géneros): {aciertos_modelo / total_recomendaciones * 100:.1f}%")
print(f"  - Línea base al azar:                    {aciertos_azar / total_recomendaciones * 100:.1f}%")