# API FastAPI - Proyecto Final MLOps
from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse
from pathlib import Path
import pandas as pd
import unicodedata
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import linear_kernel

app = FastAPI(
    title="API de Streaming y Recomendación de Películas",
    description="Proyecto Final de Ingeniería de Datos (ETL, EDA, FastAPI y Sistema de Recomendación)",
    version="1.0.0"
)

# --- FUNCIONES AUXILIARES ---
def normalizar_texto(texto: str) -> str:
    """Convierte a minúsculas, quita tildes y espacios en los extremos."""
    if not isinstance(texto, str):
        return ""
    texto = texto.strip().lower()
    texto = unicodedata.normalize("NFD", texto)
    texto = "".join(c for c in texto if unicodedata.category(c) != "Mn")
    return texto

def dividir_campo(valor) -> list:
    """Separa campos multivalor (cast, director) en lista normalizada."""
    if pd.isna(valor):
        return []
    return [normalizar_texto(item) for item in str(valor).split(",") if item.strip()]

# --- CARGA DE DATOS AL INICIAR LA API (UNA SOLA VEZ) ---
catalogo = pd.read_csv("datos/catalogo_unificado.csv")
catalogo["title_norm"] = catalogo["title"].apply(normalizar_texto)
catalogo["cast_list"] = catalogo["cast"].apply(dividir_campo)
catalogo["director_list"] = catalogo["director"].apply(dividir_campo)

# Matriz TF-IDF para el sistema de recomendación (dispersa, bajo consumo de RAM)
texto_rec = catalogo["description"].fillna("") + " " + catalogo["listed_in"].fillna("")
vectorizador = TfidfVectorizer(stop_words="english")
matriz_tfidf = vectorizador.fit_transform(texto_rec)

# Umbral justificado en el EDA (distribución de valoraciones: min=54, mediana=87, max=125)
UMBRAL_VOTOS = 100

@app.get("/", response_class=HTMLResponse, include_in_schema=False)
def raiz():
    html_path = Path(__file__).parent / "index.html"
    if html_path.exists():
        return HTMLResponse(content=html_path.read_text(encoding="utf-8"))
    return HTMLResponse(content="<h1>API de películas en funcionamiento</h1><p>Visita <a href='/docs'>/docs</a></p>")

@app.get("/cantidad_filmaciones_mes/{mes}")
def cantidad_filmaciones_mes(mes: str):
    mes_norm = normalizar_texto(mes)
    meses_validos = [
        "enero", "febrero", "marzo", "abril", "mayo", "junio",
        "julio", "agosto", "septiembre", "octubre", "noviembre", "diciembre"
    ]
    if mes_norm not in meses_validos:
        raise HTTPException(status_code=404, detail=f"Mes '{mes}' no válido. Ingresa un mes en español (ej. enero).")
    
    cantidad = int((catalogo["mes_added"] == mes_norm).sum())
    return {
        "mensaje": f"{cantidad} cantidad de títulos fueron incorporados al catálogo en el mes de {mes_norm}",
        "mes": mes_norm,
        "cantidad": cantidad,
        "nota": "Calculado únicamente sobre títulos con fecha de incorporación (date_added) registrada."
    }

@app.get("/cantidad_filmaciones_dia/{dia}")
def cantidad_filmaciones_dia(dia: str):
    dia_norm = normalizar_texto(dia)
    dias_validos = ["lunes", "martes", "miercoles", "jueves", "viernes", "sabado", "domingo"]
    if dia_norm not in dias_validos:
        raise HTTPException(status_code=404, detail=f"Día '{dia}' no válido. Ingresa un día de la semana (ej. lunes).")
    
    cantidad = int((catalogo["dia_added"] == dia_norm).sum())
    return {
        "mensaje": f"{cantidad} cantidad de títulos fueron incorporados al catálogo en los días {dia_norm}",
        "dia": dia_norm,
        "cantidad": cantidad,
        "nota": "Calculado únicamente sobre títulos con fecha de incorporación (date_added) registrada."
    }

@app.get("/score_titulo/{titulo}")
def score_titulo(titulo: str):
    titulo_norm = normalizar_texto(titulo)
    coincidencias = catalogo[catalogo["title_norm"] == titulo_norm]
    if coincidencias.empty:
        raise HTTPException(status_code=404, detail=f"No se encontró el título '{titulo}'.")
    
    resultados = []
    for _, row in coincidencias.iterrows():
        resultados.append({
            "mensaje": f"El título {row['title']} (plataforma {row['plataforma']}) fue estrenado en el año {int(row['release_year'])} con un score promedio de {row['score_promedio']}",
            "titulo": row["title"],
            "plataforma": row["plataforma"],
            "anio_estreno": int(row["release_year"]),
            "score": float(row["score_promedio"])
        })
    return resultados[0] if len(resultados) == 1 else {"mensaje": f"Se encontraron {len(resultados)} coincidencias para '{titulo}'.", "coincidencias": resultados}

@app.get("/votos_titulo/{titulo}")
def votos_titulo(titulo: str):
    titulo_norm = normalizar_texto(titulo)
    coincidencias = catalogo[catalogo["title_norm"] == titulo_norm]
    if coincidencias.empty:
        raise HTTPException(status_code=404, detail=f"No se encontró el título '{titulo}'.")
    
    resultados = []
    for _, row in coincidencias.iterrows():
        votos = int(row["cantidad_valoraciones"])
        if votos < UMBRAL_VOTOS:
            resultados.append({
                "mensaje": f"El título {row['title']} ({row['plataforma']}, {int(row['release_year'])}) no cumple con el mínimo de {UMBRAL_VOTOS} valoraciones."
            })
        else:
            resultados.append({
                "mensaje": f"El título {row['title']} fue estrenado en el año {int(row['release_year'])}. El mismo cuenta con un total de {votos} valoraciones, con un promedio de {row['score_promedio']}",
                "titulo": row["title"],
                "plataforma": row["plataforma"],
                "anio_estreno": int(row["release_year"]),
                "cantidad_valoraciones": votos,
                "score": float(row["score_promedio"])
            })
    return resultados[0] if len(resultados) == 1 else {"mensaje": f"Se encontraron {len(resultados)} coincidencias para '{titulo}'.", "coincidencias": resultados}

@app.get("/get_actor/{nombre_actor}")
def get_actor(nombre_actor: str):
    actor_norm = normalizar_texto(nombre_actor)
    mask = catalogo["cast_list"].apply(lambda lista: actor_norm in lista)
    coincidencias = catalogo[mask]
    if coincidencias.empty:
        raise HTTPException(status_code=404, detail=f"No se encontró al actor '{nombre_actor}' en el catálogo.")
    
    cantidad = int(len(coincidencias))
    score_prom = round(float(coincidencias["score_promedio"].mean()), 2)
    return {
        "mensaje": f"El actor {nombre_actor} ha participado en {cantidad} títulos, con un score promedio de {score_prom} por título",
        "actor": nombre_actor,
        "cantidad_titulos": cantidad,
        "score_promedio": score_prom,
        "nota": "Solo considera la columna cast. Plataformas como Hulu no registran elenco (100% nulos)."
    }

@app.get("/get_director/{nombre_director}")
def get_director(nombre_director: str):
    dir_norm = normalizar_texto(nombre_director)
    mask = catalogo["director_list"].apply(lambda lista: dir_norm in lista)
    coincidencias = catalogo[mask]
    if coincidencias.empty:
        raise HTTPException(status_code=404, detail=f"No se encontró al director '{nombre_director}' en el catálogo.")
    
    cantidad = int(len(coincidencias))
    score_prom = round(float(coincidencias["score_promedio"].mean()), 2)
    titulos = []
    for _, row in coincidencias.iterrows():
        titulos.append({
            "titulo": row["title"],
            "anio_estreno": int(row["release_year"]) if pd.notna(row["release_year"]) else None,
            "plataforma": row["plataforma"],
            "tipo": row["type"],
            "duracion": row["duration"] if pd.notna(row["duration"]) else None,
            "score": float(row["score_promedio"]) if pd.notna(row["score_promedio"]) else None
        })
    return {
        "mensaje": f"El director {nombre_director} ha dirigido {cantidad} títulos, con un score promedio de {score_prom}",
        "director": nombre_director,
        "cantidad_titulos": cantidad,
        "score_promedio": score_prom,
        "titulos": titulos
    }

@app.get("/recomendacion/{titulo}")
def recomendacion(titulo: str):
    titulo_norm = normalizar_texto(titulo)
    coincidencias = catalogo[catalogo["title_norm"] == titulo_norm]
    if coincidencias.empty:
        raise HTTPException(status_code=404, detail=f"No se encontró el título '{titulo}' para generar recomendaciones.")
    
    posicion = coincidencias.index[0]
    similitudes = linear_kernel(matriz_tfidf[posicion], matriz_tfidf).flatten()
    
    resultado = []
    for i in similitudes.argsort()[::-1]:
        nombre = catalogo.at[i, "title"]
        if normalizar_texto(nombre) == titulo_norm or nombre in resultado:
            continue
        resultado.append(nombre)
        if len(resultado) == 5:
            break
            
    return {
        "mensaje": f"Recomendaciones similares a '{coincidencias.iloc[0]['title']}'",
        "titulo_consultado": coincidencias.iloc[0]["title"],
        "recomendaciones": resultado
    }
