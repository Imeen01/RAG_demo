# backend/src/vector_store.py
import chromadb
from chromadb.config import Settings
from typing import List, Dict, Any
import uuid
from pathlib import Path

from .config import Config
from .models import DocumentChunk
from .embeddings import EmbeddingGenerator

class VectorStore:
    """Manages vector storage with ChromaDB"""

    def __init__(self, collection_name: str = "documents"): # cree collection nommée document 
        """
        Initialize ChromaDB
        
        Args:
            collection_name
        """
        # Create the folder for ChromaDB
        Config.VECTOR_STORE_DIR.mkdir(exist_ok=True, parents=True)
        
        print(f" Initialisation ChromaDB: {Config.VECTOR_STORE_DIR}")
        
        # Client ChromaDB with persistance
        self.client = chromadb.PersistentClient(
            path=str(Config.VECTOR_STORE_DIR),
            settings=Settings(anonymized_telemetry=False)
        )
        
        # Create or get the collection
        self.collection = self.client.get_or_create_collection(
            name=collection_name,
            metadata={"description": "Store RAG documents"}
        )
        
        # Initialize embedding's generator
        self.embedding_generator = EmbeddingGenerator()
        
        print(f" Collection '{collection_name}' ready")
        print(f"   Documents in collection: {self.collection.count()}")
    
    def add_document_chunks(self, chunks: List[DocumentChunk]) -> int:
        """
        Adds document chunks to the vector database
        
        Args:
            chunks: Liste of chunks to add
            
        Returns:
            chunks number added
        """
        if not chunks:
            print("There is no chunk to add")
            return 0
        
        print(f"\n Add {len(chunks)} chunks in ChromaDB...")
        
        # Prepare data
        ids = []
        texts = []
        metadatas = []
        
        for chunk in chunks:
            # Generate a unique ID
            chunk_id = str(uuid.uuid4())
            ids.append(chunk_id)
            
            # chunk text
            texts.append(chunk.text)
            
            # Enriched metadata
            metadata = chunk.metadata.copy()
            metadata["chunk_id_original"] = chunk.chunk_id
            metadata["embedding_model"] = "all-MiniLM-L6-v2"
            metadatas.append(metadata)
        
        # Generate embeddings
        embeddings = self.embedding_generator.generate_embeddings_batch(texts)
        
        # Add to ChromaDB
        self.collection.add(
            ids=ids,
            embeddings=embeddings,
            metadatas=metadatas,
            documents=texts
        )
        
        print(f" {len(chunks)} chunks added succesfully")
        return len(chunks)
    
    def search_similar(self, query: str, n_results: int = 3) -> List[Dict[str, Any]]:
        """
        Searches for chunks most similar to a query
        Args:
            query : user query string
            n_results: Nombre de résultats à retourner
        Returns:
            List of results with scores
        """

        print(f"\n Search: '{query[:50]}...'")
        
        # Generate query embedding
        query_embedding = self.embedding_generator.generate_embedding(query)# transformation de query
        
        # Search for relevant results in ChromaDB
        results = self.collection.query(
            query_embeddings=[query_embedding],
            n_results=n_results,
            include=["documents", "metadatas", "distances"]
        )
        
        # Format the results
        formatted_results = []
        
        if results["documents"]:
            for i in range(len(results["documents"][0])):
                result = {
                    "text": results["documents"][0][i],
                    "metadata": results["metadatas"][0][i],
                    "distance": results["distances"][0][i],
                    "score": 1 - results["distances"][0][i]  # Convertir distance → score
                }
                formatted_results.append(result)
                
                print(f"   {i+1}. Score: {result['score']:.3f} | "
                      f"Folder: {result['metadata']['file_name']}")
        
        return formatted_results
    
    def get_all_documents(self) -> List[Dict[str, Any]]:
        """Retrieves all documents from the collection"""
        results = self.collection.get()
        
        documents = []
        if results["ids"]:
            for i in range(len(results["ids"])):
                doc = {
                    "id": results["ids"][i],
                    "text": results["documents"][i],
                    "metadata": results["metadatas"][i]
                }
                documents.append(doc)
        
        return documents
    
    def clear_collection(self):
        """Clears the collection"""
        self.client.delete_collection(self.collection.name)
        print(" Empty collection done")
    
    def get_stats(self) -> Dict[str, Any]:
        """Returns the collection statistics"""
        count = self.collection.count()
        metadata = self.collection.metadata or {}
        
        return {
            "total_documents": count,
            "collection_name": self.collection.name,
            "metadata": metadata,
            "storage_path": str(Config.VECTOR_STORE_DIR)
        }