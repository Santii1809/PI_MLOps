# %% [markdown]
# # Etapa 1: Extracción, Transformación y Carga (ETL)
# En este notebook unificamos los catálogos de Netflix, Amazon Prime, Hulu y Disney+,
# corregimos inconsistencias, depuramos más de 2 millones de valoraciones y generamos
# un único archivo liviano (`catalogo_unificado.csv`) listo para ser consumido por la API.

# %%
import pandas as pd
import numpy as np
import re
import os

# Crear carpeta de salida si no existe
os.makedirs("../datos", exist_ok=True)

# %% [markdown]
# ## 1. Carga y unificación de los 4 catálogos

# %%
archivos = {
    "netflix": ("../datos_crudos/netflix_titles.csv", "n"),
    "amazon_prime": ("../datos_crudos/amazon_prime_titles.csv", "a"),
    "hulu": ("../datos_crudos/hulu_titles.csv", "h"),
    "disney_plus": ("../datos_crudos/disney_plus_titles.csv", "d"),
}

dfs = []
for plataforma, (ruta, prefijo) in archivos.items():
    df_temp = pd.read_csv(ruta)
    df_temp["plataforma"] = plataforma
    # Creamos la clave única 'id' con el mismo formato que 'movieId' (ej. ns1, ds781)
    df_temp["id"] = prefijo + df_temp["show_id"].astype(str)
    dfs.append(df_temp)

catalogo = pd.concat(dfs, ignore_index=True)
print(f"Total de títulos unificados: {len(catalogo):,}")
assert len(catalogo) == 22998, "El total debe ser 22.998 títulos según referencia."

# %% [markdown]
# ## 2. Corrección de inconsistencias (duración cargada en `rating`)

# %%
# Detectamos registros donde 'rating' contiene 'min' o 'Season' y 'duration' es nulo
patron_duracion = re.compile(r"^\d+\s*(min|Season|Seasons)$", re.IGNORECASE)
mask_error = catalogo["rating"].astype(str).str.match(patron_duracion) & catalogo["duration"].isna()

print(f"Registros con duración en 'rating' detectados: {mask_error.sum()}")
print(catalogo.loc[mask_error, "plataforma"].value_counts())

# Movemos el valor a 'duration' y dejamos 'rating' como NaN (sin inventar datos)
catalogo.loc[mask_error, "duration"] = catalogo.loc[mask_error, "rating"]
catalogo.loc[mask_error, "rating"] = np.nan

# %% [markdown]
# ## 3. Interpretación de la duración (`duration_int` y `duration_type`)

# %%
dur_split = catalogo["duration"].astype(str).str.extract(r"(\d+)\s*(\w+)")
catalogo["duration_int"] = pd.to_numeric(dur_split[0], errors="coerce").astype("Int64")
catalogo["duration_type"] = (
    dur_split[1]
    .str.lower()
    .str.replace("seasons", "season", regex=False)
)

# %% [markdown]
# ## 4. Normalización de fechas (`date_added` y `release_year`)

# %%
catalogo["date_added"] = pd.to_datetime(catalogo["date_added"].str.strip(), errors="coerce")
catalogo["release_year"] = pd.to_numeric(catalogo["release_year"], errors="coerce").astype("Int64")

# Derivamos mes y día de la semana en español y sin tildes para la API
meses_es = {
    1: "enero", 2: "febrero", 3: "marzo", 4: "abril", 5: "mayo", 6: "junio",
    7: "julio", 8: "agosto", 9: "septiembre", 10: "octubre", 11: "noviembre", 12: "diciembre"
}
dias_es = {
    0: "lunes", 1: "martes", 2: "miercoles", 3: "jueves",
    4: "viernes", 5: "sabado", 6: "domingo"
}

catalogo["mes_added"] = catalogo["date_added"].dt.month.map(meses_es)
catalogo["dia_added"] = catalogo["date_added"].dt.dayofweek.map(dias_es)

# Guardamos date_added en formato AAAA-MM-DD (manteniendo nulos)
catalogo["date_added"] = catalogo["date_added"].dt.strftime("%Y-%m-%d")

# %% [markdown]
# ## 5. Unión, depuración y agregación de valoraciones

# %%
r1 = pd.read_csv("../datos_crudos/rating1.csv")
r2 = pd.read_csv("../datos_crudos/rating2.csv")
ratings = pd.concat([r1, r2], ignore_index=True)

print(f"Total de valoraciones crudas: {len(ratings):,}")
assert len(ratings) == 2024289, "El total crudo debe ser 2.024.289 registros."

# Validamos correspondencia de movieId con el catálogo
ids_catalogo = set(catalogo["id"])
sin_match = set(ratings["movieId"]) - ids_catalogo
print(f"movieId sin correspondencia en el catálogo: {len(sin_match)}")

# Eliminamos duplicados (mismo usuario y mismo título), conservando la valoración más reciente
ratings = ratings.sort_values("timestamp").drop_duplicates(subset=["userId", "movieId"], keep="last")
print(f"Valoraciones luego de depurar duplicados: {len(ratings):,}")

# Agregamos por título
agg_ratings = ratings.groupby("movieId").agg(
    score_promedio=("rating", "mean"),
    cantidad_valoraciones=("rating", "count")
).reset_index()
agg_ratings["score_promedio"] = agg_ratings["score_promedio"].round(2)

# Unimos al catálogo
catalogo = catalogo.merge(agg_ratings, left_on="id", right_on="movieId", how="left").drop(columns=["movieId"])
print(f"Títulos sin valoraciones: {catalogo['cantidad_valoraciones'].isna().sum()}")

# %% [markdown]
# ## 6. Guardado del dataset procesado

# %%
columnas_finales = [
    "id", "plataforma", "type", "title", "director", "cast", "country",
    "date_added", "release_year", "rating", "duration", "duration_int",
    "duration_type", "listed_in", "description", "mes_added", "dia_added",
    "score_promedio", "cantidad_valoraciones"
]
catalogo = catalogo[columnas_finales]
catalogo.to_csv("../datos/catalogo_unificado.csv", index=False)
print("Archivo '../datos/catalogo_unificado.csv' guardado con éxito.")