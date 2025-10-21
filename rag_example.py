"""
Example usage of the RAG Pipeline module
"""

import os
os.environ['PYTHONWARNINGS'] = 'ignore'

import warnings
warnings.filterwarnings("ignore")

import logging
logging.disable(logging.INFO)

from rag_pipeline import RAGConfig, RAGPipeline, compare_configs, Document

try:
    from key import GEMINI_API_KEY
except ImportError:
    print("Error: key.py not found")
    print("Copy key_template.py to key.py and add your API key")
    exit(1)


def example_1_basic_usage():
    """Basic usage with default settings"""
    print("=" * 70)
    print("Example 1: Basic Usage")
    print("=" * 70)
    
    config = RAGConfig(api_key=GEMINI_API_KEY)
    pipeline = RAGPipeline(config)
    
    pipeline.load_documents(file_paths=["doc1.txt", "doc2.txt"])
    pipeline.build_index()
    
    question = "What was the largest donation amount?"
    answer = pipeline.query(question)
    
    print(f"\nQuestion: {question}")
    print(f"Answer: {answer}")
    print(f"Stats: {pipeline.get_stats()}\n")


def example_2_custom_config():
    """Using custom configuration"""
    print("=" * 70)
    print("Example 2: Custom Configuration")
    print("=" * 70)
    
    config = RAGConfig(
        api_key=GEMINI_API_KEY,
        llm_model="gemini-2.5-flash",
        embed_provider="huggingface",
        embed_model="all-MiniLM-L12-v2",
        chunk_size=512,
        similarity_top_k=5
    )
    
    print(f"Configuration: {config.embed_provider}/{config.embed_model}")
    print(f"Chunk size: {config.chunk_size}, Top-k: {config.similarity_top_k}\n")


def example_3_compare_configs():
    """Comparing different configurations"""
    print("=" * 70)
    print("Example 3: Comparing Configurations")
    print("=" * 70)
    
    doc1 = Document(text="""
    UAV surveys are 3x more cost-effective than traditional ground surveys.
    Real-time UAV monitoring reduced deforestation detection time from 30 days to 7 days.
    """)
    
    doc2 = Document(text="""
    The largest donation of $75,000 came from EcoTech Industries.
    Total donations this quarter: $250,000 from 145 individual donors and 3 corporate sponsors.
    """)
    
    config1 = RAGConfig(
        api_key=GEMINI_API_KEY,
        chunk_size=1024,
        similarity_top_k=3
    )
    
    config2 = RAGConfig(
        api_key=GEMINI_API_KEY,
        chunk_size=512,
        similarity_top_k=5
    )
    
    question = "How effective are UAV surveys?"
    results = compare_configs(config1, config2, [doc1, doc2], question)
    
    for result in results:
        print(f"\n{result['config_name']}: chunk_size={result['chunk_size']}, top_k={result['similarity_top_k']}")
        print(f"Answer: {result['answer']}")
        print(f"Stats: {result['stats']}")
    
    print()


def example_4_multiple_queries():
    """Running multiple queries on the same index"""
    print("=" * 70)
    print("Example 4: Multiple Queries")
    print("=" * 70)
    
    doc1 = Document(text="""
    Green Earth Foundation received $250,000 in Q3 2024.
    Donations came from 145 individual donors and 3 corporate sponsors.
    EcoTech Industries contributed $75,000 for UAV forest monitoring.
    Fund allocation: 60% field operations, 25% equipment, 15% education.
    """)
    
    config = RAGConfig(api_key=GEMINI_API_KEY)
    pipeline = RAGPipeline(config)
    pipeline.load_documents(documents=[doc1])
    pipeline.build_index()
    
    questions = [
        "How much money was received?",
        "Who was the largest donor?",
        "How were funds allocated?"
    ]
    
    for i, question in enumerate(questions, 1):
        answer = pipeline.query(question)
        print(f"\nQ{i}: {question}")
        print(f"A{i}: {answer}")
    
    print(f"\nFinal Stats: {pipeline.get_stats()}\n")


def example_5_error_handling():
    """Demonstrating error handling"""
    print("=" * 70)
    print("Example 5: Error Handling")
    print("=" * 70)
    
    config = RAGConfig(api_key=GEMINI_API_KEY)
    pipeline = RAGPipeline(config)
    
    try:
        pipeline.query("test question")
    except ValueError as e:
        print(f"\nExpected error: {e}")
    
    try:
        pipeline.build_index()
    except ValueError as e:
        print(f"Expected error: {e}")
    
    print("\nError handling working correctly\n")


def example_6_compare_embeddings():
    """Comparing different embedding models"""
    print("=" * 70)
    print("Example 6: Comparing Embedding Models")
    print("=" * 70)
    
    config_google = RAGConfig(
        api_key=GEMINI_API_KEY,
        embed_provider="google",
        embed_model="text-embedding-004",
        chunk_size=512,
        similarity_top_k=5
    )
    
    config_hf = RAGConfig(
        api_key=GEMINI_API_KEY,
        embed_provider="huggingface",
        embed_model="all-MiniLM-L12-v2",
        chunk_size=512,
        similarity_top_k=5
    )
    
    question = "What was the largest donation amount and who donated it?"
    
    pipeline_google = RAGPipeline(config_google)
    pipeline_google.load_documents(file_paths=["doc1.txt", "doc2.txt"])
    pipeline_google.build_index()
    answer_google = pipeline_google.query(question)
    
    pipeline_hf = RAGPipeline(config_hf)
    pipeline_hf.load_documents(file_paths=["doc1.txt", "doc2.txt"])
    pipeline_hf.build_index()
    answer_hf = pipeline_hf.query(question)
    
    print(f"\n{config_google.embed_provider}/{config_google.embed_model}")
    print(f"Answer: {answer_google}")
    print(f"Stats: {pipeline_google.get_stats()}")
    
    print(f"\n{config_hf.embed_provider}/{config_hf.embed_model}")
    print(f"Answer: {answer_hf}")
    print(f"Stats: {pipeline_hf.get_stats()}")
    
    print(f"\nComparison:")
    print(f"Google embedding query time: {pipeline_google.get_stats()['avg_query_time']}")
    print(f"HuggingFace embedding query time: {pipeline_hf.get_stats()['avg_query_time']}")
    
    print()


if __name__ == "__main__":
    try:
        example_1_basic_usage()
        example_2_custom_config()
        example_3_compare_configs()
        example_4_multiple_queries()
        example_5_error_handling()
        example_6_compare_embeddings()
        
    except Exception as e:
        print(f"\nError: {e}")
        print("Install required packages: pip install -r requirements.txt")