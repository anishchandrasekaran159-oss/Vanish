import streamlit as st
from groq import Groq
from dotenv import load_dotenv
from PIL import Image
import base64
import io
import os

load_dotenv()
groq_client = Groq(api_key=os.getenv("GROQ_API_KEY"))

# ---- PAGE CONFIG ----
st.set_page_config(page_title="AI Doubt Solver", page_icon="🧠", layout="centered")

st.title("AI Doubt Solver 🧠")
st.write("Type your problem OR upload a photo — I'll solve it step by step.")

# ---- SUBJECT SELECTOR ----
subject = st.selectbox("Select Subject", ["Math", "Physics", "Chemistry", "Biology", "CS"])

# ---- INPUT ----
problem_text = st.text_area("Type your problem here (optional if uploading image)")
uploaded_image = st.file_uploader("Or upload a photo of your problem", type=["jpg", "jpeg", "png"])

# Show uploaded image preview
if uploaded_image:
    st.image(uploaded_image, caption="Your uploaded problem", use_column_width=True)

# ---- SESSION STATE ----
if "messages" not in st.session_state:
    st.session_state.messages = []
if "chat_history" not in st.session_state:
    st.session_state.chat_history = []

# ---- BUTTONS ROW ----
col1, col2 = st.columns([1, 1])
with col1:
    solve_clicked = st.button("🔍 Solve it", use_container_width=True)
with col2:
    if st.button("🔄 Clear", use_container_width=True):
        st.session_state.messages = []
        st.session_state.chat_history = []
        st.rerun()

# ---- SOLVE LOGIC ----
if solve_clicked:
    if problem_text.strip() == "" and uploaded_image is None:
        st.warning("Please type a problem or upload an image.")
    else:
        with st.spinner("Thinking..."):

            # IMAGE PATH — Groq vision
            if uploaded_image:
                image = Image.open(uploaded_image)
                buffer = io.BytesIO()
                image.save(buffer, format="PNG")
                image_data = base64.b64encode(buffer.getvalue()).decode("utf-8")

                st.session_state.messages = [
                    {
                        "role": "system",
                        "content": f"You are an expert {subject} tutor for Indian high school students. Solve problems step by step. Explain WHY each step works. Use simple language. Format with numbered steps."
                    },
                    {
                        "role": "user",
                        "content": [
                            {
                                "type": "image_url",
                                "image_url": {"url": f"data:image/png;base64,{image_data}"}
                            },
                            {
                                "type": "text",
                                "text": problem_text if problem_text.strip() else "Solve this problem step by step and explain why each step works."
                            }
                        ]
                    }
                ]
                response = groq_client.chat.completions.create(
                    model="meta-llama/llama-4-scout-17b-16e-instruct",
                    messages=st.session_state.messages,
                    max_tokens=1024
                )

            # TEXT PATH — Groq text
            else:
                st.session_state.messages = [
                    {
                        "role": "system",
                        "content": f"You are an expert {subject} tutor for Indian high school students. Solve problems step by step. Explain WHY each step works. Use simple language. Format with numbered steps."
                    },
                    {
                        "role": "user",
                        "content": problem_text
                    }
                ]
                response = groq_client.chat.completions.create(
                    model="llama-3.3-70b-versatile",
                    messages=st.session_state.messages,
                    max_tokens=1024
                )

            answer = response.choices[0].message.content
            st.session_state.messages.append({"role": "assistant", "content": answer})
            st.session_state.chat_history = [
                ("🧠 Problem", problem_text if problem_text.strip() else "📷 Image uploaded"),
                ("✅ Solution", answer)
            ]

# ---- DISPLAY CONVERSATION ----
for role, content in st.session_state.chat_history:
    st.markdown(f"**{role}:**")
    st.markdown(content)
    st.divider()

# ---- FOLLOW UP ----
if st.session_state.chat_history:
    followup = st.text_input("💬 Got a follow-up question?")
    if st.button("Ask"):
        if followup.strip():
            st.session_state.messages.append({"role": "user", "content": followup})
            with st.spinner("Thinking..."):
                response = groq_client.chat.completions.create(
                    model="llama-3.3-70b-versatile",
                    messages=st.session_state.messages,
                    max_tokens=1024
                )
                followup_answer = response.choices[0].message.content
                st.session_state.messages.append({"role": "assistant", "content": followup_answer})
                st.session_state.chat_history.append(("💬 You", followup))
                st.session_state.chat_history.append(("🤖 Answer", followup_answer))
                st.rerun()