# RAG Pipeline Module

A flexible RAG pipeline currently built on **LlamaIndex**.

The architecture is designed to support multiple backends in the future (LangChain, custom implementations, etc.), but currently only LlamaIndex is implemented.

## Setup

### 1. Install dependencies
```bash
pip install -r requirements.txt
```

### 2. Configure API key
```bash
# Edit key.py and replace the placeholder with your Gemini API key
# GEMINI_API_KEY = "your-actual-api-key-here"
```

## Quick Start

```python
from rag_pipeline import RAGConfig, RAGPipeline, Document
from key import GEMINI_API_KEY

# Create documents
doc = Document(text="Your document content here...")

# Initialize pipeline
config = RAGConfig(api_key=GEMINI_API_KEY)
pipeline = RAGPipeline(config)

# Load, build, and query
pipeline.load_documents(documents=[doc])
pipeline.build_index()
answer = pipeline.query("Your question?")
print(answer)
```

## Usage

### Load documents (3 ways)

```python
# From file paths
pipeline.load_documents(file_paths=["doc1.txt", "doc2.txt"])

# From directory
pipeline.load_documents(directory="./documents")

# From Document objects
docs = [Document(text="Content...")]
pipeline.load_documents(documents=docs)
```

### Custom configuration

```python
config = RAGConfig(
    api_key=GEMINI_API_KEY,
    llm_model="gemini-2.5-flash",
    embed_provider="huggingface",
    embed_model="all-MiniLM-L12-v2",
    chunk_size=512,
    similarity_top_k=5
)
```

### Compare configurations

```python
from rag_pipeline import compare_configs

config1 = RAGConfig(api_key=GEMINI_API_KEY, chunk_size=1024)
config2 = RAGConfig(api_key=GEMINI_API_KEY, chunk_size=512)

results = compare_configs(config1, config2, documents, "Your question?")
```

## Configuration Options

| Parameter | Default | Description |
|-----------|---------|-------------|
| `api_key` | None | Gemini API key (required) |
| `llm_model` | "gemini-2.5-flash" | LLM model name |
| `llm_temperature` | 0.7 | Generation temperature |
| `embed_provider` | "google" | Embedding provider (google/huggingface) |
| `embed_model` | "text-embedding-004" | Embedding model name |
| `chunk_size` | 1024 | Document chunk size |
| `chunk_overlap` | 200 | Chunk overlap size |
| `similarity_top_k` | 3 | Number of chunks to retrieve |

## Supported Models

**LLM (Google):**
- gemini-2.5-flash
- gemini-2.5-pro

**Embeddings (Google):**
- text-embedding-004

**Embeddings (HuggingFace):**
- all-MiniLM-L12-v2
- all-mpnet-base-v2

## Examples

Run the basic self-test:
```bash
python rag_pipeline.py
```

Run all usage examples:
```bash
python rag_example.py
```

The example script demonstrates:
- Basic usage with file loading
- Custom configuration
- Comparing different configurations
- Multiple queries on the same index
- Error handling
- Comparing embedding models (Google vs HuggingFace)

## File Structure

```
project/
├── rag_pipeline.py      # Core module
├── rag_example.py       # Usage examples
├── requirements.txt     # Dependencies
├── key.py              # Your API key configuration
├── doc1.txt            # Sample document (donor report)
├── doc2.txt            # Sample document (research summary)
└── README.md           # This file
```

**Note:** `doc1.txt` and `doc2.txt` are sample documents used in examples. You can replace them with your own documents or use different file paths.

## Security

**Important:** Before sharing or committing to Git, replace your real API key in `key.py` with a placeholder.

Example `key.py` for sharing:
```python
GEMINI_API_KEY = "replace-this-with-your-key"
```

## Troubleshooting

**Error: key.py not found**
- Make sure `key.py` exists in your project directory

**Error: API key invalid**
- Replace the placeholder in `key.py` with your real API key

**Error: API key required**
- Make sure you imported: `from key import GEMINI_API_KEY`
- Pass it to config: `RAGConfig(api_key=GEMINI_API_KEY)`

**Error: No documents loaded**
- Call `load_documents()` before `build_index()`