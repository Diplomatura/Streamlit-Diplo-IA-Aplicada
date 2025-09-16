import os
import json
import httpx
import streamlit as st
from dotenv import load_dotenv

load_dotenv()

st.set_page_config(page_title="DeepSeek Chat", page_icon="💬", layout="centered")
st.title("💬 DeepSeek Chat en Streamlit")

with st.sidebar:
    st.header("Ajustes")
    api_key = st.text_input(
        "DEEPSEEK_API_KEY",
        type="password",
        value=os.getenv("DEEPSEEK_API_KEY") or st.secrets.get("DEEPSEEK_API_KEY", ""),
    )
    base_url = st.text_input(
        "Base URL", value=os.getenv("DEEPSEEK_BASE_URL", "https://api.deepseek.com/v1")
    )
    model = st.selectbox(
        "Modelo", options=["deepseek-chat", "deepseek-reasoner"], index=0
    )
    temperature = st.slider("temperature", 0.0, 2.0, 0.7, 0.1)
    top_p = st.slider("top_p", 0.0, 1.0, 1.0, 0.05)
    max_tokens = st.number_input("max_tokens", min_value=0, value=0, step=50)
    sys_prompt = st.text_area(
        "System prompt",
        value="Sos un asistente útil, preciso y conciso. Responde en español argentino por defecto.",
    )

if "messages" not in st.session_state:
    st.session_state.messages = []
if "usage" not in st.session_state:
    st.session_state.usage = {
        "prompt_tokens": 0,
        "completion_tokens": 0,
        "total_tokens": 0,
    }

HEADERS = lambda key: {
    "Authorization": f"Bearer {key}",
    "Content-Type": "application/json",
}


def build_payload(user_message: str):
    msgs = []
    if sys_prompt.strip():
        msgs.append({"role": "system", "content": sys_prompt.strip()})
    msgs.extend(st.session_state.messages)
    msgs.append({"role": "user", "content": user_message})
    payload = {
        "model": model,
        "messages": msgs,
        "temperature": temperature,
        "top_p": top_p,
        "stream": True,
    }
    if max_tokens > 0:
        payload["max_tokens"] = int(max_tokens)
    return payload


def stream_chat_completion(client: httpx.Client, payload: dict):
    url = f"{base_url.rstrip('/')}/chat/completions"
    text_out = []
    usage = None

    with client.stream(
        "POST", url, headers=HEADERS(api_key), json=payload, timeout=None
    ) as r:
        r.raise_for_status()
        for line in r.iter_lines():
            if not line:
                continue
            if isinstance(line, bytes):
                line = line.decode("utf-8", errors="ignore")
            if line.startswith("data: "):
                data = line[len("data: ") :].strip()
                if data == "[DONE]":
                    break
                try:
                    event = json.loads(data)
                except:
                    continue
                choices = event.get("choices", [])
                if choices:
                    delta = choices[0].get("delta", {})
                    if "content" in delta and delta["content"] is not None:
                        text_out.append(delta["content"])
                        yield ("chunk", delta["content"])
                if "usage" in event and event["usage"]:
                    usage = event["usage"]
    yield ("done", ("".join(text_out), usage))


def format_usage(u):
    if not u:
        return None
    parts = []
    if "prompt_tokens" in u:
        parts.append(f"prompt: {u['prompt_tokens']}")
    if "completion_tokens" in u:
        parts.append(f"completion: {u['completion_tokens']}")
    if "total_tokens" in u:
        parts.append(f"total: {u['total_tokens']}")
    return " · ".join(parts) if parts else None


for m in st.session_state.messages:
    with st.chat_message(m["role"]):
        st.markdown(m["content"])

prompt = st.chat_input("Escribe tu mensaje…")
if prompt:
    if not api_key:
        st.warning("Falta DEEPSEEK_API_KEY. Cárgala en la barra lateral.")
        st.stop()

    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        placeholder = st.empty()
        running_text = ""
        payload = build_payload(prompt)

        try:
            with httpx.Client(timeout=None) as client:
                for kind, data in stream_chat_completion(client, payload):
                    if kind == "chunk":
                        running_text += data # type: ignore
                        placeholder.markdown(running_text)
                    elif kind == "done":
                        full_text, usage = data
                        placeholder.markdown(full_text)
                        st.session_state.messages.append(
                            {"role": "assistant", "content": full_text}
                        )
                        if usage:
                            st.session_state.usage = usage
        except httpx.HTTPStatusError as e:
            st.error(f"Error HTTP {e.response.status_code}: {e.response.text}")
        except Exception as e:
            st.error(f"Error: {e}")

usage_str = format_usage(st.session_state.get("usage"))
if usage_str:
    st.caption(f"Uso de tokens: {usage_str}")
