import streamlit as st

from Step4_1_RAGPipeline import answer_question, load_resources

#AI Chatbot sample (streamlit)
# Step 1 (run command on terminal) : streamlit run Step4_0_AI_ChatBot_Streamlit.py



st.set_page_config(page_title="Medical Q&A Chatbot", page_icon="⚕️")
st.title("🏥 Health Support (Medical Chatbot)")
st.markdown("Focused on **Cardiovascular** diseases and **Mosquito-borne** viruses.")


@st.cache_resource
def load_cached_resources():
    return load_resources()


try:
    index, metadata, embed_model, llm_pipeline = load_cached_resources()
except Exception as e:
    st.error(f"Error loading resources: {e}. Please ensure Step 3 was run successfully.")
    st.stop()


if "messages" not in st.session_state:
    st.session_state.messages = []

if "retrieved_contexts" not in st.session_state:
    st.session_state.retrieved_contexts = []


for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])


if prompt := st.chat_input("Please enter your medical question..."):
    st.session_state.messages.append({"role": "user", "content": prompt})

    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        with st.spinner("Searching our knowledge base and generating answer..."):
            response, context, latency = answer_question(
                prompt,
                index,
                metadata,
                embed_model,
                llm_pipeline,
            )

        st.markdown(response)
        st.caption(f"⏱️ Response Time: {latency}s")

        if context:
            with st.expander("Retrieved source rows"):
                for item in context:
                    st.markdown(f"**Question:** {item['input']}")
                    st.markdown(f"**Answer:** {item['output']}")
                    st.markdown(f"**Complete Document:** {item['main_output']}")
                    st.caption(f"FAISS distance: {item['retrieval_distance']:.4f}")
                    st.divider()

    st.session_state.messages.append({"role": "assistant", "content": response})
    st.session_state.retrieved_contexts.append(context)
