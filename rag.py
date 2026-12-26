"""RAG pipeline: chunk the knowledge manuals, embed them into a local
vector store, and expose search as a tool the agent can call."""

import os
from pathlib import Path

from dotenv import load_dotenv
from langchain_core.tools import tool
from llama_index.core import (
    SimpleDirectoryReader,
    StorageContext,
    VectorStoreIndex,
    load_index_from_storage,
)
from llama_index.core.node_parser import SentenceSplitter
from llama_index.embeddings.ollama import OllamaEmbedding

load_dotenv()

MANUALS_DIR = Path(__file__).parent / "knowledge" / "manuals"
INDEX_DIR = Path(__file__).parent / "knowledge" / "index"

EMBED_MODEL = os.getenv("EMBED_MODEL", "nomic-embed-text")


def build_index() -> VectorStoreIndex:
    embed_model = OllamaEmbedding(model_name=EMBED_MODEL, base_url=os.getenv("OLLAMA_HOST", "http://localhost:11434"))

    # reuse the saved index if we already built it, saves re-embedding
    if (INDEX_DIR / "docstore.json").exists():
        storage = StorageContext.from_defaults(persist_dir=str(INDEX_DIR))
        return load_index_from_storage(storage, embed_model=embed_model)

    documents = SimpleDirectoryReader(str(MANUALS_DIR)).load_data()

    # split on sentence boundaries so chunks stay readable
    splitter = SentenceSplitter(chunk_size=400, chunk_overlap=60)
    nodes = splitter.get_nodes_from_documents(documents)

    index = VectorStoreIndex(nodes, embed_model=embed_model)
    index.storage_context.persist(persist_dir=str(INDEX_DIR))
    return index


def get_knowledge_tool(index: VectorStoreIndex):
    retriever = index.as_retriever(similarity_top_k=3)

    @tool
    def search_knowledge(query: str) -> str:
        """Search the AfyaPlus knowledge base of insurance guidelines,
        clinical routing rules and medication reference.

        Use this for questions about insurance cover, pre-authorisation,
        claims, triage categories or standard medication doses.
        Always quote which guideline the answer came from.
        """
        try:
            nodes = retriever.retrieve(query)
        except Exception as exc:
            return f"Knowledge search failed: {exc}"

        if not nodes:
            return "No relevant guideline found in the knowledge base."

        chunks = []
        for node in nodes:
            source = node.node.metadata.get("file_name", "unknown")
            chunks.append(f"[{source}] {node.node.get_content().strip()}")
        return "\n\n".join(chunks)

    return search_knowledge
