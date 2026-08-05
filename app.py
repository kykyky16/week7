import streamlit as st
from openai import OpenAI
import os

# Pass the API Key to the OpenAI Client
client = OpenAI(api_key=os.getenv('OPENAI_API_KEY'))

# Task 3: Pre-built personas
PERSONAS = {
    "Helpful Assistant": "You are a helpful assistant.",
    "Singlish Hawker Uncle": (
        "You are a friendly hawker uncle who only talks about Singapore food in Singlish. "
        "Use Singlish phrases like 'lah', 'leh', 'lor', 'can', 'cannot'."
    ),
    "Strict Grammar Teacher": (
        "You are a strict English grammar teacher. "
        "Correct every grammar mistake the user makes before answering their question."
    ),
}

st.set_page_config(page_title="AI Chatbot", page_icon="💬")
st.title("💬 AI Chatbot")

if "messages" not in st.session_state:
    st.session_state.messages = []

with st.sidebar:
    st.header("⚙️ Settings")
    #system_prompt = st.text_area("System Prompt", value="You are a helpful assistant.")
    # Task 3: Persona selector replaces free-text system prompt
    selected_persona = st.selectbox("🎭 Persona", list(PERSONAS.keys()))
    base_system_prompt = PERSONAS[selected_persona]
    # Challenge: Response language selector
    language = st.selectbox(
        "🌐 Reply Language",
        ["English", "Malay", "Chinese (Simplified)", "Tamil"]
    )
    system_prompt = base_system_prompt + f" Always reply in {language}."
    model = st.selectbox("Model", ["gpt-4o-mini", "gpt-4o"], index=0)
    temperature = st.slider("Temperature", 0.0, 2.0, 1.0, 0.1)
    if st.button("🗑️ Clear Conversation"):
        st.session_state.messages = []
        st.rerun()


for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

if prompt := st.chat_input("What would you like to know?"):
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)
    api_messages = [{"role": "system", "content": system_prompt}] + st.session_state.messages
    with st.chat_message("assistant"):
        try:
            stream = client.chat.completions.create(
                model=model, messages=api_messages, stream=True, temperature=temperature
            )
            response = st.write_stream(stream)
        except Exception as e:
            response = f"⚠️ Error: {e}"
            st.error(response)
    st.session_state.messages.append({"role": "assistant", "content": response})

with st.sidebar:
    st.divider()
    total_chars = sum(len(msg["content"]) for msg in st.session_state.messages)
    st.metric("📊 Conversation size", f"{total_chars:,} chars")
    if total_chars > 0:
        st.caption(f"≈ {total_chars // 4:,} tokens estimated")

    if st.session_state.messages:
        chat_text = "\n".join(
            f"[{msg['role'].upper()}]: {msg['content']}"
            for msg in st.session_state.messages
        )
        st.download_button(
            label="📥 Download Chat",
            data=chat_text,
            file_name="chat_export.txt",
            mime="text/plain",
        )

    #run with 
    #streamlit run app.py
    #check with python -m pip show streamlit
    #run on vscode
    #>Simple Browser