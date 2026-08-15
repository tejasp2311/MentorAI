#!/usr/bin/env python3
"""
Fast Vector Database Creation - Avoids deprecation warnings
"""

import logging
import os
from pathlib import Path
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

def create_vector_database():
    """Create FAISS vector database from documents"""
    
    logger.info("="*60)
    logger.info("100% LOCAL: Using Sentence Transformers for embeddings!")
    logger.info("100% LOCAL: Using Ollama for chat!")
    logger.info("="*60)
    
    # Load documents
    data_path = "data/sample_notes.txt"
    logger.info(f"Loading documents from: {data_path}")
    
    with open(data_path, 'r') as f:
        text = f.read()
    
    logger.info("Loaded document")
    
    # Split text into chunks
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=200,
        separators=["\n\n", "\n", ". ", " ", ""]
    )
    
    chunks = splitter.split_text(text)
    logger.info(f"Created {len(chunks)} text chunks")
    
    # Create embeddings
    logger.info("Initializing local Sentence Transformers embeddings...")
    logger.info("Using model: all-MiniLM-L6-v2 (runs on your machine)")
    
    embeddings = HuggingFaceEmbeddings(
        model_name="all-MiniLM-L6-v2",
        model_kwargs={'device': 'cpu'},
        encode_kwargs={'normalize_embeddings': True}
    )
    logger.info("Downloaded embeddings model (first run, ~50MB)")
    
    # Create FAISS index
    logger.info(f"Creating FAISS index with {len(chunks)} chunks...")
    vectorstore = FAISS.from_texts(chunks, embeddings)
    
    # Save to disk
    index_path = "vectorstore/faiss_index"
    os.makedirs(index_path, exist_ok=True)
    
    vectorstore.save_local(index_path)
    logger.info(f"✅ Vector Database Created Successfully at {index_path}!")
    logger.info(f"✅ Ready to use with app.py!")

if __name__ == "__main__":
    create_vector_database()
