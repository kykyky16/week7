import streamlit as st
from openai import OpenAI
import os

# Pass the API Key to the OpenAI Client
client = OpenAI(api_key=os.getenv('OPENAI_API_KEY'))

st.set_page_config(page_title="AI Chatbot", page_icon="💬")
st.title("💬 AI Chatbot")

client = OpenAI(api_key=os.environ["OPENAI_API_KEY"])

if "messages" not in st.session_state:
    st.session_state.messages = []

with st.sidebar:
    st.header("⚙️ Settings")
    system_prompt = st.text_area("System Prompt", value="You are a helpful assistant.")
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

    #run with 
    #streamlit run app.py
    #check with python -m pip show streamlit
    #run on vscode
    #>Simple Browser