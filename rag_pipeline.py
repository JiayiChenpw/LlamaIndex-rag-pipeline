"""
Flexible RAG Pipeline Module

A simple, configurable RAG pipeline for experimentation and framework comparison.

Quick Start:
    from rag_pipeline import RAGConfig, RAGPipeline
    from key import GEMINI_API_KEY
    
    config = RAGConfig(api_key=GEMINI_API_KEY)
    pipeline = RAGPipeline(config)
    pipeline.load_documents(["doc1.txt", "doc2.txt"])
    pipeline.build_index()
    result = pipeline.query("What is the main topic?")
"""

import os
os.environ['PYTHONWARNINGS'] = 'ignore'

import warnings
warnings.filterwarnings("ignore")

import logging
logging.disable(logging.INFO)

import time
from dataclasses import dataclass
from typing import List, Dict, Optional, Any

from llama_index.core import SimpleDirectoryReader, VectorStoreIndex, Document, Settings
from llama_index.llms.google_genai import GoogleGenAI
from llama_index.embeddings.google_genai import GoogleGenAIEmbedding
from llama_index.embeddings.huggingface import HuggingFaceEmbedding


@dataclass
class RAGConfig:
    """Configuration for RAG pipeline.
    
    Args:
        backend: Framework backend (currently only 'llamaindex' supported)
        llm_provider: LLM provider name (currently only 'google' supported)
        llm_model: Model name for the LLM
        llm_temperature: Temperature for text generation
        embed_provider: Embedding provider ('google' or 'huggingface')
        embed_model: Embedding model name
        chunk_size: Size of document chunks
        chunk_overlap: Overlap between chunks
        similarity_top_k: Number of chunks to retrieve
        api_key: API key for providers
    """
    
    backend: str = "llamaindex"
    
    llm_provider: str = "google"
    llm_model: str = "gemini-2.5-flash"
    llm_temperature: float = 0.7
    
    embed_provider: str = "google"
    embed_model: str = "text-embedding-004"
    
    chunk_size: int = 1024
    chunk_overlap: int = 200
    
    similarity_top_k: int = 3
    
    api_key: Optional[str] = None
    
    def __post_init__(self):
        if self.embed_provider == "huggingface" and self.embed_model not in [
            "all-MiniLM-L12-v2", 
            "all-mpnet-base-v2"
        ]:
            raise ValueError(f"Unsupported HuggingFace model: {self.embed_model}")
        
        if self.backend != "llamaindex":
            raise NotImplementedError(
                f"Backend '{self.backend}' not yet supported. "
                f"Currently only 'llamaindex' is available."
            )
        
        if self.api_key is None:
            raise ValueError(
                "API key required. Import from key.py: "
                "from key import GEMINI_API_KEY"
            )


class RAGPipeline:
    """RAG Pipeline for document retrieval and question answering.
    
    Example:
        >>> from key import GEMINI_API_KEY
        >>> config = RAGConfig(api_key=GEMINI_API_KEY)
        >>> pipeline = RAGPipeline(config)
        >>> pipeline.load_documents(["doc1.txt", "doc2.txt"])
        >>> pipeline.build_index()
        >>> answer = pipeline.query("What is the main topic?")
    """
    
    def __init__(self, config: RAGConfig):
        self.config = config
        self.llm = None
        self.embed_model = None
        self.documents = []
        self.index = None
        self.query_engine = None
        
        self.stats = {
            "num_queries": 0,
            "total_query_time": 0,
            "num_documents": 0,
            "index_build_time": 0
        }
        
        self.init_llm()
        self.init_embeddings()
    
    def init_llm(self):
        if self.config.llm_provider == "google":
            self.llm = GoogleGenAI(
                model=self.config.llm_model,
                api_key=self.config.api_key,
                temperature=self.config.llm_temperature
            )
            Settings.llm = self.llm
        else:
            raise ValueError(f"Unsupported LLM provider: {self.config.llm_provider}")
    
    def init_embeddings(self):
        if self.config.embed_provider == "google":
            self.embed_model = GoogleGenAIEmbedding(
                model_name=self.config.embed_model,
                api_key=self.config.api_key
            )
            Settings.embed_model = self.embed_model
        elif self.config.embed_provider == "huggingface":
            self.embed_model = HuggingFaceEmbedding(
                model_name=f"sentence-transformers/{self.config.embed_model}"
            )
            Settings.embed_model = self.embed_model
        else:
            raise ValueError(f"Unsupported embed provider: {self.config.embed_provider}")
    
    def load_documents(
        self, 
        file_paths: List[str] = None, 
        directory: str = None, 
        documents: List[Document] = None
    ):
        """Load documents from files, directory, or Document objects."""
        if documents:
            self.documents = documents
        elif file_paths:
            reader = SimpleDirectoryReader(input_files=file_paths)
            self.documents = reader.load_data()
        elif directory:
            reader = SimpleDirectoryReader(input_dir=directory)
            self.documents = reader.load_data()
        else:
            raise ValueError("Must provide file_paths, directory, or documents")
        
        self.stats["num_documents"] = len(self.documents)
    
    def build_index(self):
        """Build vector index from loaded documents."""
        if not self.documents:
            raise ValueError("No documents loaded. Call load_documents() first.")
        
        start_time = time.time()
        
        self.index = VectorStoreIndex.from_documents(
            self.documents,
            show_progress=False
        )
        
        self.query_engine = self.index.as_query_engine(
            similarity_top_k=self.config.similarity_top_k
        )
        
        self.stats["index_build_time"] = time.time() - start_time
    
    def query(self, question: str) -> str:
        """Query the RAG system."""
        if not self.query_engine:
            raise ValueError("Index not built. Call build_index() first.")
        
        start_time = time.time()
        response = self.query_engine.query(question)
        query_time = time.time() - start_time
        
        self.stats["num_queries"] += 1
        self.stats["total_query_time"] += query_time
        
        return str(response)
    
    def get_stats(self) -> Dict[str, Any]:
        """Get pipeline statistics."""
        avg_query_time = (
            self.stats["total_query_time"] / self.stats["num_queries"]
            if self.stats["num_queries"] > 0 else 0
        )
        
        return {
            "num_documents": self.stats["num_documents"],
            "index_build_time": f"{self.stats['index_build_time']:.2f}s",
            "num_queries": self.stats["num_queries"],
            "avg_query_time": f"{avg_query_time:.2f}s"
        }


def compare_configs(
    config1: RAGConfig, 
    config2: RAGConfig, 
    documents: List[Document], 
    question: str
) -> List[Dict[str, Any]]:
    """Compare two configurations on the same query."""
    results = []
    
    for i, config in enumerate([config1, config2], 1):
        pipeline = RAGPipeline(config)
        pipeline.load_documents(documents=documents)
        pipeline.build_index()
        answer = pipeline.query(question)
        
        results.append({
            "config_name": f"Config {i}",
            "llm_model": config.llm_model,
            "embed_provider": config.embed_provider,
            "embed_model": config.embed_model,
            "chunk_size": config.chunk_size,
            "similarity_top_k": config.similarity_top_k,
            "answer": answer,
            "stats": pipeline.get_stats()
        })
    
    return results


if __name__ == "__main__":
    """
    Basic self-test to verify core module functionality.
    For more comprehensive examples, run: python rag_example.py
    """
    try:
        from key import GEMINI_API_KEY
    except ImportError:
        print("Error: key.py not found")
        print("Add your API key to key.py and try again")
        exit(1)
    
    config = RAGConfig(api_key=GEMINI_API_KEY)
    pipeline = RAGPipeline(config)
    
    pipeline.load_documents(file_paths=["doc1.txt", "doc2.txt"])
    pipeline.build_index()
    
    question = "What was the largest donation amount and who donated it?"
    answer = pipeline.query(question)
    
    print(f"Question: {question}")
    print(f"Answer: {answer}")
    print(f"Stats: {pipeline.get_stats()}")