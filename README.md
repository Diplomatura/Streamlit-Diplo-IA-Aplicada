## Demos con Streamlit + uv ☝️🤓

Este repo tiene dos mini‑apps hechas con Streamlit. Las corrés con uv (gestiona Python y dependencias por vos) y se abren en el navegador.

- **`demo_st_facerec`**: cargás una URL de imagen, detecta y recorta caras. Si le ponés tu API key de OpenAI, además intenta estimar emoción, sexo aparente y grupo etario.
- **`demo_st_llm`**: chat simple contra la API de DeepSeek, con respuestas en streaming y controles básicos (modelo, temperatura, etc.).

![imagen](assets/app_solo_python.png)

## Requisitos

- **uv** instalado. Si no lo tenés, revisá en la página oficial de uv (https://docs.astral.sh/uv/getting-started/installation/) cómo instalarlo según tu sistema operativo.

uv te descarga la versión de Python que haga falta y crea el entorno automáticamente.

## Cómo ejecutar cada demo

### 1) demo_st_facerec

```bash
cd demo_st_facerec
uv sync
uv run streamlit run app.py
```

- Se abre Streamlit en `http://localhost:8501` (o el puerto que muestre la consola).
- La API key de OpenAI es **opcional**: la podés pegar en el sidebar para habilitar el análisis de cada cara.

### 2) demo_st_llm

```bash
cd demo_st_llm
uv sync
uv run streamlit run app.py
```

- Necesitás `DEEPSEEK_API_KEY`. Podés:
  - Pegarla en el sidebar, o
  - Crear un archivo `.env` en esa carpeta con:

```bash
DEEPSEEK_API_KEY=tu_api_key
DEEPSEEK_BASE_URL=https://api.deepseek.com/v1
```

## ¿Qué es Streamlit? (muy corto)

Streamlit te deja levantar apps web de datos/ML con Python puro. Corrés `streamlit run ...` y listo: UI en el navegador sin hacer front‑end.

## ¿Qué es uv? (muy corto)

uv administra entornos y dependencias rápido. Entra a cada carpeta y corré `uv sync` (instala) y `uv run ...` (ejecuta) sin pelearte con `venv` ni `pip`.

## Tips

- Para frenar la app: `Ctrl + C` en la terminal.
- Si algo falta, volvé a correr `uv sync` en la carpeta de la demo.

## No dudes en preguntar

Si tenés dudas, no dudés en preguntarme o pasarle este mismo contenido a tu LLM de confianza para que te desglose con paciencia y a tu ritmo. 😊

# Streamlit de reconocimiento facial

Una de las apps la hice para imitar el comportamiento de una aplicación que vi en un bazar chino en el centro de Córdoba, en el cual al entrar al local hay un cámara y un programa que recorta las caras de todos y analiza las expresiones.

Acá una imagen para mostrar la inspiración original.

![bazarchino](assets/bazar2.jpeg)
