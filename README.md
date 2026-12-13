# 🎬 Proyecto Final: Ingeniería de Datos y Sistema de Recomendación (MLOps)

Este proyecto simula el flujo completo de trabajo de un **MLOps Engineer** para una plataforma agregadora de servicios de streaming (**Netflix, Amazon Prime, Hulu y Disney+**). A partir de datos crudos y más de 2 millones de valoraciones de usuarios, se construyó un pipeline de **ETL**, un **Análisis Exploratorio de Datos (EDA)**, una **API pública con FastAPI** y un **Sistema de Recomendación** basado en similitud de contenido, desplegado en la nube.

---

## 🌐 Enlace a la API desplegada

* **API en Render:** `[PEGAR AQUÍ TU ENLACE DE RENDER, ej. https://tu-api.onrender.com]`
* **Documentación interactiva (Swagger UI):** `[PEGAR AQUÍ TU ENLACE DE RENDER]/docs`

*(Nota: Al estar alojada en el plan gratuito de Render, la primera consulta tras un período de inactividad puede demorar unos segundos mientras el servidor se reactiva).*

---

## 🛠️ Tecnologías utilizadas

* **Lenguaje:** Python 3.9+
* **Procesamiento de datos (ETL):** `pandas`, `numpy`
* **Análisis Exploratorio (EDA):** `matplotlib`, `seaborn`, `wordcloud`
* **Machine Learning / Recomendación:** `scikit-learn` (`TfidfVectorizer`, `linear_kernel`)
* **Desarrollo de API:** `FastAPI`, `Uvicorn`
* **Control de versiones y Deployment:** Git, GitHub y Render

---

## 📁 Estructura del repositorio

```text
PI_MLOps/
├── datos/
│   └── catalogo_unificado.csv       # Dataset limpio y agregado (9,3 MB)
├── notebooks/
│   ├── 01_ETL.ipynb                 # Limpieza, unificación y agregación de valoraciones
│   ├── 02_EDA.ipynb                 # Análisis exploratorio, gráficos y conclusiones
│   └── 03_recomendacion.ipynb       # Prototipado y evaluación del sistema de recomendación
├── main.py                          # Código de la API en FastAPI
├── requirements.txt                 # Dependencias del proyecto
├── .gitignore                       # Exclusión de archivos pesados y entornos virtuales
└── README.md                        # Documentación del proyecto
```

*(Los archivos originales `rating1.csv` y `rating2.csv` no se incluyen en el repositorio por superar el límite de tamaño de GitHub y no ser necesarios en producción).*

---

## ⚙️ Etapas del proyecto y decisiones tomadas

### 1. ETL (`01_ETL.ipynb`)
* **Unificación de catálogos:** Se integraron los 4 catálogos en un único dataset de **22.998 títulos**, generando una clave única `id` con prefijo de plataforma (`ns`, `as`, `hs`, `ds`) para vincularla con `movieId` (100% de correspondencia).
* **Corrección de anomalías:** Se detectaron **295 registros** (292 en Hulu y 3 en Netflix) donde la duración estaba cargada en la columna `rating`. Se trasladaron a `duration` y se dejó `rating` como nulo (`NaN`) para no imputar datos ficticios.
* **Normalización:** Se separó `duration` en `duration_int` y `duration_type` (`min` / `season`). Se convirtió `date_added` a formato `AAAA-MM-DD` (sin imputar nulos) y se derivaron `mes_added` y `dia_added` en español y sin tildes.
* **Depuración de valoraciones:** De los **2.024.289** registros originales, se eliminaron **22.612 duplicados** del mismo usuario para el mismo título (conservando la valoración más reciente según `timestamp`), resultando en **2.001.677** valoraciones limpias que se agregaron por título (`score_promedio` y `cantidad_valoraciones`).

### 2. EDA (`02_EDA.ipynb`)
* **Valores nulos críticos:**
  * **Amazon Prime** presenta **98,4%** de nulos en `date_added` y **93,0%** en `country`.
  * **Hulu** presenta **100%** de nulos en `cast` y **99,9%** en `director`.
* **Distribución de valoraciones:** Todos los títulos cuentan con valoraciones (mínimo 54, mediana 87, promedio 87,04, máximo 125). Se adoptó el umbral de **100 valoraciones** para el endpoint `votos_titulo`, el cual es superado por **2.085 títulos** (~9% del catálogo).
* **Análisis crítico de los puntajes:** La desviación estándar observada de `score_promedio` entre títulos es **0,1144**, prácticamente idéntica a la esperada por puro azar ($\sigma / \sqrt{\bar{n}} = 1,0652 / \sqrt{87,04} = 0,1142$). Esto indica que el promedio de valoraciones se comporta como ruido aleatorio alrededor de 3,54 y no permite discriminar de forma significativa la calidad entre títulos.

### 3. Sistema de Recomendación (`03_recomendacion.ipynb`)
* Se implementó un enfoque **basado en contenido** utilizando `TfidfVectorizer` (en inglés, eliminando *stop words*) sobre la combinación de `description` y `listed_in` (géneros).
* Para respetar el límite de memoria RAM de Render (512 MB), **no se precalcula la matriz de similitud completa** ($22.998 \times 22.998$), sino que se calcula la similitud del coseno (`linear_kernel`) únicamente entre el título consultado y el resto del catálogo al momento de la petición.
* **Evaluación (muestra de 200 títulos al azar):** El modelo alcanza un **53,6%** de recomendaciones que comparten al menos un género con el título consultado, frente a un **12,9%** obtenido eligiendo títulos al azar.

---

## 💻 Ejecución en entorno local

1. Clonar el repositorio:
   ```bash
   git clone https://github.com/tu-usuario/PI_MLOps.git
   cd PI_MLOps
   ```
2. Crear y activar un entorno virtual:
   ```bash
   python -m venv venv
   # En Windows:
   venv\Scripts\activate
   # En Mac/Linux:
   source venv/bin/activate
   ```
3. Instalar dependencias:
   ```bash
   pip install -r requirements.txt
   ```
4. Iniciar el servidor local:
   ```bash
   uvicorn main:app --reload
   ```
5. Abrir en el navegador `http://127.0.0.1:8000/docs`.

---

## 🧪 Ejemplos de consulta a los endpoints

| Endpoint | Ejemplo de consulta | Respuesta esperada (JSON) |
| :--- | :--- | :--- |
| `GET /cantidad_filmaciones_mes/{mes}` | `/cantidad_filmaciones_mes/enero` | `{"mensaje": "1163 cantidad de títulos fueron incorporados al catálogo en el mes de enero", ...}` |
| `GET /cantidad_filmaciones_dia/{dia}` | `/cantidad_filmaciones_dia/miércoles` | `{"mensaje": "1668 cantidad de títulos fueron incorporados al catálogo en los días miercoles", ...}` |
| `GET /score_titulo/{titulo}` | `/score_titulo/toy story` | `{"mensaje": "El título Toy Story (plataforma disney_plus) fue estrenado en el año 1995 con un score promedio de 3.58", ...}` |
| `GET /votos_titulo/{titulo}` | `/votos_titulo/toy story` | Devuelve cantidad de valoraciones y promedio si supera las 100; de lo contrario, informa que no cumple la condición. |
| `GET /get_actor/{nombre_actor}` | `/get_actor/tom hanks` | `{"mensaje": "El actor tom hanks ha participado en X títulos, con un score promedio de X por título", ...}` |
| `GET /get_director/{nombre_director}` | `/get_director/steven spielberg` | Devuelve el score promedio del director y el listado detallado de todos sus títulos. |
| `GET /recomendacion/{titulo}` | `/recomendacion/toy story` | `{"mensaje": "Recomendaciones similares a 'Toy Story'", "recomendaciones": [...]}` |

---

## ⚠️ Limitaciones conocidas

* Las consultas por mes y día (`cantidad_filmaciones_mes` y `cantidad_filmaciones_dia`) se calculan únicamente sobre registros con `date_added` no nulo, por lo que excluyen casi la totalidad del catálogo de Amazon Prime.
* Las consultas por actor y director (`get_actor` y `get_director`) no reflejan el catálogo de Hulu debido a que dicha plataforma no provee esos campos.

[https://pi-mlops-918s.onrender.com/docs](https://pi-mlops-918s.onrender.com/docs)