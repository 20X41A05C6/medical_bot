import streamlit as st
from connect_memory_with_llm import qa_chain  # import your LangChain chain

# ----------------------- #
# Custom Page Styling
# ----------------------- #
st.set_page_config(page_title="Medical Chatbot 🩺", page_icon="🧠", layout="wide")

# Inject CSS for styling
st.markdown("""
    <style>
    .stChatMessage[data-testid="stChatMessage-user"] {
        background-color: #e6f7ff;
        border-radius: 12px;
        padding: 10px;
    }
    .stChatMessage[data-testid="stChatMessage-assistant"] {
        background-color: #f6ffed;
        border-radius: 12px;
        padding: 10px;
    }
    .stApp {
        background: linear-gradient(120deg, #fdfbfb 0%, #ebedee 100%);
    }
    </style>
""", unsafe_allow_html=True)

# ----------------------- #
# Sidebar
# ----------------------- #
with st.sidebar:
    st.title("⚙️ Settings")
    st.markdown("This is your **Medical AI Chatbot** powered by LangChain + Groq LLM + FAISS.")
    st.markdown("💡 Ask health-related questions based on your knowledge base.")
    
    if st.button("🗑️ Clear Chat"):
        st.session_state.messages = []
        st.rerun()


    st.divider()
    st.subheader("📌 Model Info")
    st.markdown("""
    - **Model:** LLaMA 3 (8B) via Groq  
    - **Embedding:** Sentence-Transformers MiniLM  
    - **Database:** FAISS Vectorstore  
    """)

# ----------------------- #
# Main Chatbot Function
# ----------------------- #
def main():
    st.title("🧠 Medical Assistant Chatbot 🩺")
    st.caption("Ask me anything about health, medicine, or related topics.")

    # Initialize session state for chat history
    if "messages" not in st.session_state:
        st.session_state.messages = []

    # Display previous messages
    for message in st.session_state.messages:
        with st.chat_message(message["role"], avatar="🧑" if message["role"]=="user" else "🤖"):
            st.markdown(message["content"])

    # User input
    prompt = st.chat_input("Type your medical query here...")

    if prompt:
        # Store user message
        st.session_state.messages.append({"role": "user", "content": prompt})
        with st.chat_message("user", avatar="🧑"):
            st.markdown(prompt)

        # Get response from QA Chain
        with st.chat_message("assistant", avatar="🤖"):
            with st.spinner("Thinking... 🧠"):
                response = qa_chain.invoke({"question": prompt, "chat_history": []})
                answer = response["answer"]

                st.markdown(answer)

                # Show sources if available
                if "source_documents" in response:
                    with st.expander("📚 View Sources"):
                        for i, doc in enumerate(response["source_documents"], 1):
                            st.markdown(f"**Source {i}:** {doc.page_content[:300]}...")

        # Store assistant message
        st.session_state.messages.append({"role": "assistant", "content": answer})

# ----------------------- #
# Run App
# ----------------------- #
if __name__ == "__main__":
    main()

