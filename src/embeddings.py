from sentence_transformers import SentenceTransformer
import numpy as np
from typing import List
import time

class EmbeddingGenerator:
    """Generates embeddings for text"""
    
    def __init__(self, model_name: str = "all-MiniLM-L6-v2"):
        """
        Initialize the embedding model

        Args:
        model_name: Name of the Sentence Transformers model
        - "all-MiniLM-L6-v2": 384 dimensions, fast
        - "paraphrase-multilingual-MiniLM-L12-v2": multilingual
        """
        print(f" Loading the embedding model: {model_name}")
        start_time = time.time()
        
        try:
            self.model = SentenceTransformer(model_name)
            load_time = time.time() - start_time
            print(f" Model loaded in {load_time:.2f}s")
            print(f"   Dimensions: {self.model.get_sentence_embedding_dimension()}")
        except Exception as e:
            print(f" Model loading error: {e}")
            raise
    
    def generate_embedding(self, text: str) -> List[float]:
        """Generates an embedding for a single text"""
        embedding = self.model.encode(text)
        return embedding.tolist()  # Convert numpy array -> Python list 
    
    def generate_embeddings_batch(self, texts: List[str]) -> List[List[float]]:
        """Generates embeddings for a list of texts (more efficient)"""
        if not texts:
            return []
        
        print(f" Generate {len(texts)} embeddings...") # show embedded vector numbers
        embeddings = self.model.encode(texts, show_progress_bar=True)
        return embeddings.tolist()
    
    def test_similarity(self, text1: str, text2: str) -> float:
        """Calculates the cosine similarity between two texts"""
        from sklearn.metrics.pairwise import cosine_similarity
        
        emb1 = self.generate_embedding(text1).reshape(1, -1) # reshape to 2d instead of 1 dimension
        emb2 = self.generate_embedding(text2).reshape(1, -1)
        
        similarity = cosine_similarity(emb1, emb2)[0][0] 
        return float(similarity)
    
        """
        0.95-1.0 → Textes quasi-identiques
        0.75-0.95 → Très similaires (même sujet)
        0.5-0.75 → Modérément similaires
        0.0-0.5 → Peu similaires ou différents
        0.0 → Complètement opposés
        """
    