# TP3 - Large Language Models

El presente trabajo implementa un sistema basado en Retrieval-Augmented Generation (RAG) que corrige dependencias alucinadas o deprecadas en código Python, desarrollado en el marco de la materia Large Language Models del Instituto Tecnológico de Buenos Aires. Dado un script `.py`, el sistema detecta los imports problemáticos, busca un reemplazo en la documentación de 100 librerías populares y de la biblioteca estándar, y devuelve el script corregido junto con un reporte en JSON. El objetivo es obtener reemplazos respaldados por documentación real, e indicar que no hay un reemplazo confiable cuando la confianza no alcanza.

Las funcionalidades incluidas son las siguientes:

- <b>Validador de Dependencias</b>: Extrae los imports con `ast` y los clasifica como `stdlib`, `ok`, `deprecated`, `not_found` o `unknown`, a partir de la API de PyPI y de una lista propia de paquetes deprecados.
- <b>Construcción del Corpus</b>: Descarga la documentación de los repositorios oficiales, la normaliza a Markdown desde distintos formatos (reStructuredText, MkDocs, MyST, notebooks y docstrings) y la divide en chunks que mantienen unidos cada explicación y su código.
- <b>Recuperación con Reranking</b>: Busca 50 candidatos en Chroma con embeddings locales de código, reordena los 30 primeros con `Qwen3-Reranker-0.6B` y aplica un umbral de confianza calibrado en desarrollo.
- <b>Generación con Post-validación</b>: Solicita la corrección a un modelo de OpenAI, verifica el resultado, realiza un reintento si encuentra problemas y se abstiene si persisten.
- <b>Evaluación y Ablación</b>: Compara splitters, embedders, hiperparámetros, rerankers y variantes del generador sobre un dataset propio de 241 scripts, con intervalos de confianza por bootstrap.
- <b>Análisis de Costo</b>: Registra tokens, tiempos y gasto de API, con caché en disco para no pagar dos veces la misma consulta.
- <b>Interfaz Web</b>: Permite pegar o subir un script en una aplicación de Streamlit y obtener los cambios, el script corregido y el reporte.

<details>
  <summary>Contenidos</summary>
  <ol>
    <li><a href="#instalación">Instalación</a></li>
    <li><a href="#instrucciones">Instrucciones</a></li>
    <li><a href="#manual-de-usuario">Manual de Usuario</a></li>
    <li><a href="#resultados">Resultados</a></li>
    <li><a href="#estructura">Estructura</a></li>
    <li><a href="#integrantes">Integrantes</a></li>
  </ol>
</details>

## Instalación

Clonar el repositorio:

- HTTPS:
  ```sh
  git clone https://github.com/ipedemonteb/llms-tp3.git
  ```
- SSH:
  ```sh
  git clone git@github.com:ipedemonteb/llms-tp3.git
  ```

Instalar las dependencias con `uv`, incluyendo los modelos locales, la interfaz y los gráficos:

```sh
cd llms-tp3
uv sync --all-groups
```

Crear el archivo de configuración y completar `OPENAI_API_KEY` en `.env`:

```sh
cp .env.example .env
```

> **Requisitos**: Python 3.11+, `uv`, Git y conexión a internet. La API key de OpenAI solo se necesita para generar correcciones, para el juez y para los embeddings `e1` y `e2`. Los modelos locales se descargan de Hugging Face en el primer uso.

<p align="right">(<a href="#tp3---large-language-models">Volver</a>)</p>

## Instrucciones

Todos los comandos deben ejecutarse desde la raíz del repositorio. La documentación y el índice no se versionan, por lo que primero se debe construir el corpus, en este orden:

- Descargar la documentación, seleccionar las librerías y agregar los archivos que las páginas incluyen:
  ```sh
  uv run python src/scripts/fetch_raw_docs.py
  uv run python src/scripts/select_and_verify.py
  uv run python src/scripts/fetch_raw_docs.py --add-included
  ```
- Normalizar la documentación y dividirla en chunks:
  ```sh
  uv run python src/scripts/normalize_docs.py
  uv run python src/scripts/split_docs.py --splitters s3
  ```
- Construir el índice con el embedder local (sin costo de API):
  ```sh
  uv run --group local python src/scripts/build_index.py --chunks s3-1024 --model e4 --warm-batch 200
  ```

> **Importante**: `fetch_raw_docs.py` descarga la versión actual de cada repositorio y reemplaza los `manifest.json` versionados, que registran los commits usados en el trabajo. Un corpus reconstruido puede diferir del original y, por lo tanto, dar otros resultados.

Una vez construido el índice:

- Iniciar la interfaz web:
  ```sh
  uv run --group local --group ui streamlit run src/scripts/app.py
  ```
- Corregir un script desde la terminal:
  ```sh
  uv run --group local python src/scripts/fix_script.py mi_script.py
  ```

Las siguientes acciones no necesitan el índice:

- Validar los imports de un script:
  ```sh
  uv run python src/scripts/validate_deps.py mi_script.py
  ```
- Ejecutar los tests:
  ```sh
  uv run --all-groups pytest
  ```

<p align="right">(<a href="#tp3---large-language-models">Volver</a>)</p>

## Manual de Usuario

A continuación se detallan los componentes principales. Cada script documenta su uso completo en el encabezado del archivo, y sus parámetros se pueden consultar con `--help`.

### Interfaz Web

1. Pegar el código en el panel izquierdo o subir un archivo `.py` en el derecho. Si se completan ambos, se usa el archivo.
2. Presionar **Corregir**.
3. Revisar los cambios, el script corregido y el reporte con la decisión tomada para cada import problemático.
4. Descargar el script corregido y el reporte en JSON.

La interfaz usa la configuración final del sistema y no tiene opciones. Cada corrección consulta a la API de OpenAI, salvo que ningún import problemático supere el umbral de confianza.

> **Nota**: El reranker demora unos 16 segundos por import problemático en una Mac M3, y alrededor de un minuto en CPU.

### Corrección desde la Terminal

```sh
uv run --group local python src/scripts/fix_script.py <script>
```

Parámetros:
- `script`: archivo de Python a corregir.

Archivos generados, en la misma carpeta que el script:
- `<nombre>.fixed.py`: script corregido, o igual al original si no hubo cambios.
- `<nombre>.report.json`: estado, decisión, paquete de reemplazo, motivo y fuentes de cada import.

Este comando usa la misma configuración que la interfaz, definida en `src/tprag/generate/system.py`. A diferencia de ella, guarda las respuestas del modelo en caché, por lo que repetir una corrección no tiene costo.

### Validador

```sh
uv run python src/scripts/validate_deps.py <script> [--offline] [--years <N>]
```

Parámetros:
- `--offline` (opcional): usa solo el caché de PyPI. Los paquetes que no están en el caché quedan como `unknown`.
- `--years` (opcional): antigüedad de la última versión a partir de la cual se agrega una advertencia.

El resultado se imprime en JSON. Los imports `deprecated` y `not_found` se listan en `to_rag`.

### Construcción del Corpus y del Índice

| **Script** | **Función** | **Salida** |
|------------|-------------|------------|
| `fetch_raw_docs.py` | Descarga la documentación y el README de cada librería candidata. | `data/raw/` |
| `select_and_verify.py` | Elige las 100 librerías finales por calidad, categoría y popularidad, y borra las descartadas. | `data/raw/` |
| `normalize_docs.py` | Convierte la documentación a Markdown. | `data/normalized/` |
| `split_docs.py` | Divide los documentos con los splitters `s0` a `s3`, `char` y `tok`. | `data/processed/` |
| `build_index.py` | Calcula los embeddings y arma la colección de Chroma. | `data/index/` y `results/index/` |

Para estimar los tokens y el costo del índice antes de construirlo, se puede agregar `--dry-run` a `build_index.py`. Si el costo supera `--max-usd` (`0.50` por defecto), el script se detiene.

### Evaluación

El dataset se encuentra en `data/eval/` y está separado en dev, para elegir y calibrar, y test, para el reporte final:

| **Tipo** | **Contenido** | **Dev** | **Test** |
|----------|---------------|---------|----------|
| Sintéticos | Ejemplos de la documentación reescritos con una librería inventada. | 91 | 100 |
| Deprecados reales | Scripts con librerías deprecadas, como PyPDF2 o nose. | 15 | 16 |
| Negativos | Tareas que ninguna librería del corpus resuelve. | 9 | 10 |

Para evaluar el retrieval y el generador final en dev:

```sh
uv run --group local python src/scripts/eval_retrieval.py --model e4
uv run --group local python src/scripts/eval_generation.py --model e4 --rerank k1-rr30 \
  --llm gpt-4.1-mini --first-format script --retry-format script --first-prompt v3 \
  --tag <nombre> --dry-run
```

Parámetros de `eval_generation.py`:
- `--split` (opcional): `dev` (por defecto) o `test`.
- `--tag`: sufijo de los archivos de salida, obligatorio para las variantes iteradas.
- `--dry-run` (opcional): estima el costo sin llamar a la API. Se debe quitar para correr la evaluación.
- `--max-usd` (opcional): costo máximo permitido (`0.10` por defecto). La corrida final en dev costó 0,33 USD, por lo que se debe aumentar para repetirla.

Los resultados se guardan en `results/eval/` y `results/eval/gen/`.

### Estudios y Análisis

| **Estudio** | **Ejecución** | **Análisis** |
|-------------|---------------|--------------|
| Splitters y embedders | `run_splitter_study.py` | `analyze_splitters.py`, `plot_embedders.py` |
| Hiperparámetros del índice | `run_hyperparam_study.py` | `analyze_hyperparams.py` |
| Rerankers | `run_rerank_study.py` | `analyze_rerank.py` |
| Generador | `eval_generation.py`, `judge_generation.py` | `analyze_generation.py`, `diagnose_generation.py`, `plots_generation.py`, `plots_slides.py` |
| Costo | - | `analyze_cost.py` |

Los tres scripts `run_*` aceptan `--dry-run` para ver qué falta calcular. Las tablas y los análisis se guardan en `results/study/`.

Las corridas versionadas se pueden analizar sin índice ni API. Por ejemplo, para la corrida final en test:

```sh
uv run python src/scripts/analyze_generation.py \
  s3-1024__e4__r1__cap150__qA__k1-rr30__gpt-4.1-mini__test__iter7 \
  --threshold -4.515625 --print-only
```

<p align="right">(<a href="#tp3---large-language-models">Volver</a>)</p>

## Resultados

La configuración final utiliza el splitter `s3` con chunks de hasta 1024 tokens, el embedder `jina-embeddings-v2-base-code`, un tope de 150 casos de uso por librería y el reranker `k1-rr30`.

En retrieval, Package Hit@1 mide si el primer resultado es de una librería correcta, y Span Hit@2000, si el fragmento buscado entra en los primeros 2000 tokens:

| **Métrica** | **Dev, sin reranker** | **Dev, con reranker** | **Test, sin reranker** | **Test, con reranker** |
|-------------|-----------------------|-----------------------|------------------------|------------------------|
| Package Hit@1 | 0,593 | 0,743 | 0,467 | 0,500 |
| Span Hit@2000 | 0,460 | 0,637 | 0,377 | 0,484 |

En generación, se compara el sistema antes y después de iterar, ambos con reranker y sobre test:

| **Métrica** | **Sin iterar** | **Versión final** |
|-------------|----------------|-------------------|
| Éxito automático | 0,180 (22/122) | 0,361 (44/122) |
| Éxito confirmado por Claude Opus 5.5 | 0,033 (4/122) | 0,180 (22/122) |
| Precisión | 0,367 | 0,786 |
| Negative Rejection | 0,900 | 0,900 |

La iteración duplicó el éxito automático, aunque los chequeos automáticos resultan optimistas frente a un juez más exigente. En test, la principal causa de falla es el retrieval: 40 de los 78 imports no corregidos quedan por debajo del umbral y no llegan al modelo.

<p align="right">(<a href="#tp3---large-language-models">Volver</a>)</p>

## Estructura

El proyecto se estructura de la siguiente manera. Las carpetas de datos intermedios (`data/normalized/`, `data/processed/`, `data/index/`) se generan localmente y no se versionan.

```
.
├── data
│   ├── eval            # Dataset de evaluación y prompts de los casos sintéticos
│   ├── raw             # Manifiestos de la documentación de cada librería
│   └── top_pypi.json   # Ranking de descargas de PyPI
├── docs                # Consigna, propuesta y diagrama de arquitectura preliminar
├── results
│   ├── eval            # Resultados por ítem de retrieval, reranking y generación
│   ├── index           # Reportes de indexado (tokens, costo y tiempo)
│   └── study           # Tablas y análisis de los estudios
├── src
│   ├── scripts         # Puntos de entrada: corpus, índice, evaluación e interfaz
│   └── tprag
│       ├── eval        # Métricas, análisis estadístico y gráficos
│       ├── generate    # Contexto, prompts, llamada al LLM y post-validación
│       ├── index       # Embeddings, colección de Chroma y rerankers
│       ├── normalize   # Conversión de la documentación a Markdown
│       ├── split       # Splitters y selección de casos de uso
│       ├── ui          # Motor y vistas de la interfaz
│       └── validate    # Análisis de imports y consulta a PyPI
├── tests               # Tests unitarios, organizados por módulo
├── pyproject.toml
└── uv.lock
```

<p align="right">(<a href="#tp3---large-language-models">Volver</a>)</p>

## Integrantes

Martín Alejandro Barnatán (64463) - mbarnatan@itba.edu.ar

Juan Ignacio Cantarella (64509) - jcantarella@itba.edu.ar

Ignacio Pedemonte Berthoud (64908) - ipedemonteberthoud@itba.edu.ar

<p align="right">(<a href="#tp3---large-language-models">Volver</a>)</p>
