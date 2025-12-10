import streamlit as st
from langchain.prompts import PromptTemplate
from langchain.llms import CTransformers

st.set_page_config(
    page_title="Generate Blogs",
    page_icon="📝",
    layout="wide"
)

st.header("Generate Blogs")

input_text = st.text_input("Enter the blog topic")

def getLLAMARESPONSE(input_text, no_words, blog_style):
    llm = CTransformers(
        model='llama-2-7b-chat.ggmlv3.q4_K_S.bin',
        model_type='llama',
        config={'max_new_tokens': 256, 'temperature': 0.01}
    )

    template = """Write a blog for {blog_style} job profile on the topic "{input_text}" within {no_words} words."""

    prompt = PromptTemplate(
        input_variables=["blog_style", "input_text", "no_words"],
        template=template
    )

    response = llm(
        prompt.format(
            blog_style=blog_style,
            input_text=input_text,
            no_words=no_words
        )
    )

    return response


col1, col2 = st.columns(2)

with col1:
    no_words = st.text_input("Number of Words")

with col2:
    blog_style = st.selectbox(
        "Writing the blog for",
        ("Researchers", "Data Scientists", "Common People")
    )

submit = st.button("Generate")

if submit:
    if input_text and no_words:
        st.write(getLLAMARESPONSE(input_text, no_words, blog_style))
    else:
        st.warning("Please fill all inputs")
