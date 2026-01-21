from typing import Any, Dict, List

import streamlit as st

from backend.core import run_llm

def _format_sources(context_docs: List[Any]) -> List[str]:
    return [
        str((meta.get("source") or "Unknown"))
        for doc in (context_docs or [])
        if (meta := (getattr(doc, "metadata", None) or {})) is not None
    ]

# set ups page documentation (title, layout)
st.set_page_config(page_title="LangChain Documentation Helper", layout="centered")
st.title("LangChain Documentation Helper")

with st.sidebar:
    st.subheader("Session")
    if st.button("Clear chat", use_container_width=True): # tamaño del container (sidebar)
    # vamos a guardar todos los mensages en Session State 
    # un dict con rol y content(respuesta o pregunta)
    # creamos un boton que borra todo lo de esa sesión
        st.session_state.pop("messages", None)
        st.rerun() # para refresh
        
if "messages" not in st.session_state:
    st.session_state.messages = [
        # ponemos un mensaje de ejemplo cuando la sesion es nueva
        {
            "role": "assistant",
            "content": "Ask me anything about LangChain docs. I'll retrieve relevant context and cite sources.",
            "sources": [],
        }
    ]


# iteramos los mensajes y creamos un container para cada message en session guardados
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]): #chat_message es un container, cada rol tiene un tema/avatar diferente
        st.markdown(msg["content"]) #display content
        if msg.get("sources"):
            with st.expander("Sources"): #sources en una pestaña desplegable (drop-down)
                for s in msg["sources"]:
                    st.markdown(f"- {s}") #format markdown -> el - crea lista
                    
                    
prompt = st.chat_input("Ask a question about LangChain…") #container
if prompt: #se ejecuta si el user pulsa enter
    st.session_state.messages.append({"role": "user", "content": prompt, "sources": []}) # guardamos
    with st.chat_message("user"):
        st.markdown(prompt) #display user message

    with st.chat_message("assistant"): #container del asistente
        try:
            with st.spinner("Retrieving docs and generating answer…"): # circulito que gira indicando carga
                result: Dict[str, Any] = run_llm(prompt)
                answer = str(result.get("answer", "")).strip() or "(No answer returned.)"
                sources = _format_sources(result.get("context", []))

            st.markdown(answer)
            if sources:
                with st.expander("Sources"):
                    for s in sources:
                        st.markdown(f"- {s}")

            st.session_state.messages.append( #guardamos en session state para que no se borren las respuestas
                {"role": "assistant", "content": answer, "sources": sources}
            )
        except Exception as e: #rag puede fallar
            st.error("Failed to generate a response.")
            st.exception(e)