import json

import streamlit as st

from extractor import SCHEMA, SCHEMA_HELP, extract_invoice, read_pdf
from validator import validate_json

st.set_page_config(page_title="Information Extraction System")

st.title("LLM-Based Information Extraction System")

st.markdown(
    "This app extracts structured invoice data from PDF files, text files, or pasted text. "
    "It uses an LLM extraction prompt and validates output against a fixed invoice schema."
)

with st.sidebar:
    st.header("Invoice Schema")
    st.json(SCHEMA)
    st.markdown(SCHEMA_HELP)
    st.markdown("---")
    st.markdown(
        "**How to use**:\n"
        "1. Upload a PDF or text invoice, or paste text.\n"
        "2. Click Extract Information.\n"
        "3. Review structured JSON and download the result."
    )

option = st.radio("Choose Input Type", ["PDF", "Text File", "Paste Text"])

if "document_text" not in st.session_state:
    st.session_state["document_text"] = ""

# Layout: two columns — uploader/controls on the left, raw text on the right
col1, col2 = st.columns([1, 1])

with col1:
    if option == "PDF":
        uploaded_file = st.file_uploader("Upload PDF", type=["pdf"])
        if uploaded_file:
            try:
                text = read_pdf(uploaded_file)
            except Exception as e:
                st.error(f"PDF read error: {e}")
                text = ""

            st.session_state["document_text"] = text
            st.success(f"Successfully loaded {getattr(uploaded_file, 'name', 'file')}!")

    elif option == "Text File":
        uploaded_file = st.file_uploader("Upload Text File", type=["txt"])
        if uploaded_file:
            text = uploaded_file.read().decode("utf-8")
            st.session_state["document_text"] = text
            st.success(f"Successfully loaded {getattr(uploaded_file, 'name', 'file')}!")

    else:
        pasted = st.text_area("Or paste document text here", height=120)
        if pasted is not None:
            st.session_state["document_text"] = pasted

    # Provide an extract button in the controls column for discoverability
    if st.button("Extract Now"):
        # use persisted document text (upload/paste)
        text = st.session_state.get("document_text", "")
        if not text.strip():
            st.warning("Please input or upload a document first.")
        else:
            with st.spinner("Processing..."):
                data = extract_invoice(text)
                errors = validate_json(data)

            st.subheader("Structured JSON Output")
            st.code(json.dumps(data, indent=4), language="json")

            if errors:
                st.subheader("Validation Errors")
                for error in errors:
                    st.error(error)
            else:
                st.success("Validation Passed")

            if data.get("_note"):
                st.info(data["_note"])

            json_data = json.dumps(data, indent=4)
            st.download_button(
                label="Download JSON",
                data=json_data,
                file_name="extracted_data.json",
                mime="application/json",
            )

with col2:
    # show the persisted raw document text in the right column
    raw = st.session_state.get("document_text", "")
    st.subheader("Raw textual data input")
    st.text_area(
        "",
        value=st.session_state.get("document_text", ""),
        height=250,
        key="document_text",
    )

if st.button("Extract Information"):
    # use persisted document text (upload/paste)
    text = st.session_state.get("document_text", "")
    if not text.strip():
        st.warning("Please input or upload a document first.")
    else:
        with st.spinner("Processing..."):
            data = extract_invoice(text)
            errors = validate_json(data)

        st.subheader("Structured JSON Output")
        st.code(json.dumps(data, indent=4), language="json")

        if errors:
            st.subheader("Validation Errors")
            for error in errors:
                st.error(error)
        else:
            st.success("Validation Passed")

        if data.get("_note"):
            st.info(data["_note"])

        json_data = json.dumps(data, indent=4)
        st.download_button(
            label="Download JSON",
            data=json_data,
            file_name="extracted_data.json",
            mime="application/json",
        )
