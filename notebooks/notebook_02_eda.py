# %% [markdown]
# # Etapa 2: Análisis Exploratorio de Datos (EDA)
# Exploramos el catálogo unificado para detectar nulos por plataforma, duplicados,
# valores atípicos en duración y analizar críticamente la distribución de valoraciones.

# %%
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from wordcloud import WordCloud

sns.set_theme(style="whitegrid")
catalogo = pd.read_csv("../datos/catalogo_unificado.csv")

print(f"Dimensiones del dataset: {catalogo.shape}")
catalogo.info()

# %% [markdown]
# ## 1. Porcentaje de valores nulos por plataforma

# %%
nulos_plataforma = catalogo.groupby("plataforma").apply(lambda df: df.isna().mean() * 100)
display(nulos_plataforma[["director", "cast", "country", "date_added", "rating", "duration"]].round(1))

plt.figure(figsize=(10, 4))
sns.heatmap(nulos_plataforma[["director", "cast", "country", "date_added", "rating", "duration"]],
            annot=True, fmt=".1f", cmap="YlOrRd")
plt.title("Porcentaje de valores nulos por plataforma (%)")
plt.tight_layout()
plt.show()

# %% [markdown]
# **Conclusión:** Amazon Prime carece casi por completo de `date_added` (98,4%) y `country` (93,0%),
# mientras que Hulu no registra `cast` (100%) ni `director` (99,9%). Esto impacta directamente
# en los endpoints de fechas, actores y directores.

# %% [markdown]
# ## 2. Duplicados y composición del catálogo

# %%
dup_internos = catalogo.duplicated(subset=["plataforma", "title"]).sum()
dup_globales = catalogo.duplicated(subset=["title"]).sum()
print(f"Títulos repetidos dentro de la misma plataforma: {dup_internos}")
print(f"Títulos repetidos en el catálogo global (entre plataformas): {dup_globales}")

fig, axes = plt.subplots(1, 2, figsize=(12, 4))
sns.countplot(data=catalogo, x="plataforma", hue="type", ax=axes[0])
axes[0].set_title("Cantidad de títulos por plataforma y tipo")

sns.histplot(catalogo["release_year"].dropna(), bins=30, ax=axes[1], color="steelblue")
axes[1].set_title("Distribución por año de estreno")
plt.tight_layout()
plt.show()

# %% [markdown]
# ## 3. Duración de las películas y valores atípicos

# %%
peliculas = catalogo[catalogo["duration_type"] == "min"]["duration_int"].dropna()
print(peliculas.describe())

plt.figure(figsize=(10, 3))
sns.boxplot(x=peliculas, color="coral")
plt.title("Distribución y valores atípicos de duración de películas (minutos)")
plt.xlabel("Duración (minutos)")
plt.tight_layout()
plt.show()

# %% [markdown]
# ## 4. Valoraciones y análisis crítico de los promedios

# %%
print("Resumen de cantidad de valoraciones por título:")
print(catalogo["cantidad_valoraciones"].describe())

# Umbral de 100 valoraciones para votos_titulo
superan_100 = (catalogo["cantidad_valoraciones"] >= 100).sum()
print(f"Títulos con >= 100 valoraciones: {superan_100} ({superan_100/len(catalogo)*100:.1f}%)")

# Análisis crítico: dispersión observada vs dispersión esperada por azar
std_observada = catalogo["score_promedio"].std()
# Desviación estándar global de valoraciones individuales ≈ 1.0652
n_promedio = catalogo["cantidad_valoraciones"].mean()
std_esperada_azar = 1.0652 / np.sqrt(n_promedio)

print(f"Desviación estándar observada de score_promedio: {std_observada:.4f}")
print(f"Desviación estándar esperada por azar (sigma/sqrt(n)): {std_esperada_azar:.4f}")

fig, axes = plt.subplots(1, 2, figsize=(12, 4))
sns.histplot(catalogo["cantidad_valoraciones"], bins=30, ax=axes[0], color="teal")
axes[0].axvline(100, color="red", linestyle="--", label="Umbral = 100")
axes[0].set_title("Cantidad de valoraciones por título")
axes[0].legend()

sns.histplot(catalogo["score_promedio"], bins=30, ax=axes[1], color="purple")
axes[1].set_title("Distribución del score promedio por título")
plt.tight_layout()
plt.show()

# %% [markdown]
# **Conclusión crítica:** La dispersión observada (0,1144) es prácticamente idéntica a la esperada
# por puro azar (0,1142). Por lo tanto, el `score_promedio` no permite distinguir de forma fiable
# si un título es mejor valorado que otro; debe interpretarse con cautela en `score_titulo` y `votos_titulo`.

# %% [markdown]
# ## 5. Nube de palabras sobre las descripciones

# %%
texto_descripciones = " ".join(catalogo["description"].dropna().astype(str))
wc = WordCloud(width=800, height=400, background_color="white", max_words=100).generate(texto_descripciones)

plt.figure(figsize=(10, 5))
plt.imshow(wc, interpolation="bilinear")
plt.axis("off")
plt.title("Palabras más frecuentes en las descripciones del catálogo")
plt.show()