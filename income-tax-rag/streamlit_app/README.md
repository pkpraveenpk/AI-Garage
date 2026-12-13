# Income-tax Act RAG Assistant

A Streamlit question-answering app over the Income-tax Act, 2025. It retrieves relevant passages from the MongoDB Atlas Vector Search index created by the notebooks and asks Gemini or Groq to answer with section and PDF-page references.

The app does not parse the PDF or create the full index at runtime. It embeds each question with the same 384-dimensional model used by the indexing notebook, searches Atlas, then sends retrieved text to the selected LLM.

## Run locally

From this folder:

```powershell
uv sync
uv run streamlit run app.py
```

The app loads the existing `.env` from the parent `Income Tax Rag App` project folder. It expects `MONGODB_URI`, and whichever model key you use (`GOOGLE_API_KEY` or `GROQ_API_KEY`). The Atlas database, collection, and vector index defaults match notebook 07. The `.streamlit/secrets.toml.example` file shows the format for Streamlit Cloud; never commit the filled `secrets.toml` or the project `.env`.

## Project layout

- `../00_setup_and_roadmap.ipynb` through `../07_optional_mongodb_atlas.ipynb`: learning and indexing workflow
- `../Income_Tax_Act_FY25-26.pdf`: source document
- `app.py`: Streamlit user interface and retrieval flow
- `pyproject.toml` and `uv.lock`: app-specific Python dependencies

For Streamlit Cloud, the GitHub repository must contain this folder and its dependency files. Set the app entry point to `streamlit_app/app.py` if the repository root is the parent `Income Tax Rag App` folder, and enter credentials through Streamlit's Secrets settings.