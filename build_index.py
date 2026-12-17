"""
STEP 1b + 2 - Load PDFs and the Google Sheet, turn them into text chunks,
embed them and save them in a FAISS vector database.

Run:  python build_index.py
"""
import re

import pandas as pd
from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from pypdf import PdfReader

import config


# ---------------------------------------------------------------- PDFs
def load_pdfs() -> list[Document]:
    """Read every PDF and return one Document per file (all pages joined)."""
    docs = []
    for path in sorted(config.PDF_DIR.glob("*.pdf")):
        reader = PdfReader(path)
        text = "\n".join(page.extract_text() or "" for page in reader.pages)
        text = re.sub(r"[ \t]+", " ", text)                    # justified text -> single spaces
        title = path.stem.replace("_", " ")                    # "2014 FIFA World Cup"
        docs.append(Document(page_content=text,
                             metadata={"source": path.name, "type": "pdf", "title": title,
                                       "year": int(title[:4])}))
    return docs


def split_pdfs(docs: list[Document]) -> list[Document]:
    """Cut each PDF into overlapping chunks.
    Every chunk starts with its tournament name, so a chunk that only says
    'the final was played in Rio' still tells the search engine which year it is about."""
    splitter = RecursiveCharacterTextSplitter(chunk_size=config.CHUNK_SIZE,
                                              chunk_overlap=config.CHUNK_OVERLAP)
    chunks = splitter.split_documents(docs)
    for i, chunk in enumerate(chunks):
        chunk.page_content = f"[{chunk.metadata['title']}]\n{chunk.page_content}"
        chunk.metadata["chunk_id"] = i
    return chunks


# ---------------------------------------------------------------- Google Sheet
def google_sheet_csv_url(url: str) -> str:
    """Turn a normal Google Sheets link into its CSV-download link."""
    sheet_id = re.search(r"/d/([a-zA-Z0-9-_]+)", url).group(1)
    gid = re.search(r"[#&?]gid=(\d+)", url)
    return (f"https://docs.google.com/spreadsheets/d/{sheet_id}/export?format=csv"
            + (f"&gid={gid.group(1)}" if gid else ""))


def load_sheet() -> tuple[pd.DataFrame, str]:
    if config.GOOGLE_SHEET_URL:
        return pd.read_csv(google_sheet_csv_url(config.GOOGLE_SHEET_URL)), "Google Sheets"
    print("  ! GOOGLE_SHEET_URL is not set in .env - using the local CSV instead")
    return pd.read_csv(config.SHEET_CSV), config.SHEET_CSV.name


def sheet_to_documents(df: pd.DataFrame, source: str) -> list[Document]:
    """Convert every row into one short sentence-like text, plus one document
    with the whole table (useful for 'how many times...' questions)."""
    df = df.fillna("").astype(str)
    docs = []
    for _, row in df.iterrows():
        text = (f"FIFA World Cup {row['Year']} results (hosted by {row['Host']}): "
                + "; ".join(f"{col}: {val}" for col, val in row.items() if val))
        docs.append(Document(page_content=text,
                             metadata={"source": source, "type": "sheet",
                                       "title": f"{row['Year']} results row", "year": int(row["Year"])}))
    docs.append(Document(page_content="Table of every FIFA World Cup final and top scorer:\n"
                                      + df.to_csv(index=False),
                         metadata={"source": source, "type": "sheet",
                                   "title": "Full results table", "year": 0}))
    return docs


# ---------------------------------------------------------------- main
def get_embeddings() -> HuggingFaceEmbeddings:
    return HuggingFaceEmbeddings(model_name=config.EMBEDDING_MODEL,
                                 encode_kwargs={"normalize_embeddings": True})


def main():
    print("1) Loading PDFs ...")
    pdf_docs = load_pdfs()
    pdf_chunks = split_pdfs(pdf_docs)
    print(f"   {len(pdf_docs)} PDFs -> {len(pdf_chunks)} chunks")

    print("2) Loading the results sheet ...")
    df, source = load_sheet()
    sheet_docs = sheet_to_documents(df, source)
    print(f"   {len(df)} rows from {source} -> {len(sheet_docs)} documents")

    all_docs = pdf_chunks + sheet_docs
    print(f"3) Embedding {len(all_docs)} documents with {config.EMBEDDING_MODEL} ...")
    store = FAISS.from_documents(all_docs, get_embeddings())

    store.save_local(str(config.INDEX_DIR))
    print(f"4) Saved FAISS index -> {config.INDEX_DIR}")


if __name__ == "__main__":
    main()
