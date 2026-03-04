# main.py
import streamlit as st
import openai

# Set your OpenAI API key here or in Streamlit secrets
openai.api_key = st.secrets["OPENAI_API_KEY"] if "OPENAI_API_KEY" in st.secrets else ""

st.set_page_config(page_title="ChatGPT Streamlit", page_icon="💬", layout="centered")
st.title("💬 ChatGPT Chatbot")
st.write("Ask anything! Powered by OpenAI GPT-3.5")

# Initialize chat history
if "messages" not in st.session_state:
    st.session_state.messages = []

# Input from user
user_input = st.text_input("Your message:", key="input")

# Function to generate OpenAI response
def generate_response(prompt):
    if not openai.api_key:
        return "❌ API Key not set! Add your OpenAI API key in Streamlit secrets."
    try:
        response = openai.ChatCompletion.create(
            model="gpt-3.5-turbo",
            messages=[{"role": "user", "content": prompt}],
            max_tokens=300,
            temperature=0.7,
        )
        return response.choices[0].message.content.strip()
    except Exception as e:
        return f"❌ Error: {e}"

# Update chat
if user_input:
    st.session_state.messages.append({"role": "user", "content": user_input})
    response = generate_response(user_input)
    st.session_state.messages.append({"role": "assistant", "content": response})

# Display chat
for msg in st.session_state.messages:
    if msg["role"] == "user":
        st.markdown(f"**You:** {msg['content']}")
    else:
        st.markdown(f"**Bot:** {msg['content']}")
