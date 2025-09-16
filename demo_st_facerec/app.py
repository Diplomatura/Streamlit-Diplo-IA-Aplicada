import io
import re
import json
import base64
import requests
import numpy as np
from PIL import Image
import streamlit as st
import face_recognition
from openai import OpenAI


st.set_page_config(page_title="Analizador de Caras", layout="centered")
st.title("Analizador de Caras")


st.sidebar.header("Configuración de OpenAI")
OPENAI_API_KEY = st.sidebar.text_input("Ingresa tu API Key de OpenAI:", type="password")


def encode_image_to_base64(image: Image.Image) -> str:
    buffered = io.BytesIO()
    image.save(buffered, format="JPEG")
    return base64.b64encode(buffered.getvalue()).decode("utf-8")


def load_image_from_url(url: str) -> Image.Image:
    resp = requests.get(url, timeout=20)
    resp.raise_for_status()
    return Image.open(io.BytesIO(resp.content)).convert("RGB")


def detect_faces(image: Image.Image):
    img_array = np.array(image)
    return face_recognition.face_locations(img_array)


def crop_face(image: Image.Image, face_loc, pad: int = 8) -> Image.Image:
    top, right, bottom, left = face_loc
    w, h = image.size
    top = max(0, top - pad)
    left = max(0, left - pad)
    right = min(w, right + pad)
    bottom = min(h, bottom + pad)
    return image.crop((left, top, right, bottom))


def parse_json_robusto(s: str) -> dict:
    s = (s or "").strip()
    if not s:
        raise ValueError("Respuesta vacía del modelo")
    try:
        return json.loads(s)
    except Exception:
        pass
    start = s.find("{")
    end = s.rfind("}")
    if start != -1 and end != -1 and end > start:
        cand = s[start : end + 1]
        return json.loads(cand)
    m = re.search(r"\{.*\}", s, re.DOTALL)
    if m:
        return json.loads(m.group(0))
    raise ValueError("No se pudo parsear JSON de la respuesta")


def build_face_prompt(idx: int | None = None) -> str:
    prefix = f"Esta es la cara #{idx}. " if idx else ""
    return (
        prefix + "Devuelve SOLO un JSON válido con estas claves:\n"
        "{\n"
        '  "emocion": "<feliz|triste|enojado|sorprendido|asustado|neutral>",\n'
        '  "sexo_aparente": "<masculino|femenino|indeterminado>",\n'
        '  "grupo_edad": "<infancia|adolescencia|joven|adulto|adulto_mayor>"\n'
        "}\n"
        "No escribas nada fuera del JSON."
    )


def analyze_face(
    image: Image.Image, api_key: str, face_index: int | None = None
) -> dict:
    if not api_key:
        return {"error": "API Key no configurada"}

    try:
        img_b64 = encode_image_to_base64(image)
        client = OpenAI(api_key=api_key)

        response = client.responses.create(
            model="gpt-4o-mini",
            temperature=0,
            input=[
                {
                    "role": "user",
                    "content": [
                        {"type": "input_text", "text": build_face_prompt(face_index)},
                        {
                            "type": "input_image",
                            "image_url": f"data:image/jpeg;base64,{img_b64}",
                        },
                    ],
                }  # type: ignore
            ],
        )

        raw_text = (response.output_text or "").strip()
        data = parse_json_robusto(raw_text)

        emocion = str(data.get("emocion", "neutral")).strip().lower()
        sexo = str(data.get("sexo_aparente", "indeterminado")).strip().lower()
        grupo = str(data.get("grupo_edad", "adulto")).strip().lower()

        return {
            "emocion": emocion,
            "sexo_aparente": sexo,
            "grupo_edad": grupo,
            "raw": raw_text,
        }

    except Exception as e:
        return {"error": f"Error analizando la cara: {str(e)}"}


def process_image(url: str, api_key: str):
    try:
        img = load_image_from_url(url)
    except Exception as e:
        st.error(f"No se pudo cargar la imagen: {str(e)}")
        return

    st.subheader("Imagen original")
    st.image(img, use_container_width=True)

    if not st.button("Identificar y analizar caras", type="primary"):
        st.stop()

    with st.spinner("Detectando caras..."):
        face_locations = detect_faces(img)

    if not face_locations:
        st.warning("No se encontraron caras en la imagen.")
        return

    st.success(f"Se encontraron {len(face_locations)} cara(s).")

    for idx, face_loc in enumerate(face_locations, start=1):
        face_img = crop_face(img, face_loc, pad=8)
        c1, c2 = st.columns([1, 2], vertical_alignment="top")

        with c1:
            st.image(face_img, caption=f"Cara {idx}", use_container_width=True)

        with c2:
            if api_key:
                with st.spinner(f"Analizando cara {idx}..."):
                    result = analyze_face(face_img, api_key, face_index=idx)
                if "error" in result:
                    st.error(result["error"])
                else:
                    st.markdown(
                        f"""
                        **Emoción:** {result["emocion"]}  
                        **Sexo aparente:** {result["sexo_aparente"]}  
                        **Grupo etario:** {result["grupo_edad"]}
                        """
                    )
                    with st.expander("Ver salida JSON"):
                        st.code(result.get("raw") or result, language="json")
            else:
                st.info(
                    "Ingresa tu API Key de OpenAI en el sidebar para analizar las caras."
                )


def main():
    st.caption("Nota: las estimaciones son **aparentes** y pueden ser inexactas.")
    url = st.text_input("Ingresa la URL de la imagen:")
    if url:
        process_image(url, OPENAI_API_KEY)


if __name__ == "__main__":
    main()
