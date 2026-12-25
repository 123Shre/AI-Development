import streamlit as st
from search import load_model, build_index, search

st.set_page_config(page_title="Semantic Search")
st.title("Search your documents by meaning")


@st.cache_resource
def get_model():
    return load_model()


@st.cache_data(show_spinner="Indexing your files...")
def get_index(files):
    return build_index(get_model(), files)


uploads = st.file_uploader("Upload files", type=["pdf", "txt", "md"],
                           accept_multiple_files=True)
k = st.sidebar.slider("Results to show", 1, 10, 5)
min_score = st.sidebar.slider("Minimum score", 0.0, 1.0, 0.0, 0.05)

if not uploads:
    st.info("Upload at least one file to start.")
    st.stop()

records, vecs = get_index([(f.name, f.getvalue()) for f in uploads])
if not records:
    st.error("No text found. Scanned PDFs need OCR first.")
    st.stop()
st.caption(f"{len(records)} chunks from {len(uploads)} files")

query = st.text_input("Ask a question")
if query.strip():
    results = search(get_model(), records, vecs, query, k, min_score)
    if not results:
        st.warning("Nothing scored high enough. Lower the minimum score.")
    for score, r in results:
        with st.container(border=True):
            st.markdown(f"**{r['source']}**, chunk {r['chunk_id']}, score {score:.3f}")
            st.text(r["text"])