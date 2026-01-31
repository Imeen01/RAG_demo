import os
from pathlib import Path

class Config:
    """Configuration de base du projet"""
    
    # Chemins
    BASE_DIR = Path(__file__).parent.parent.parent
    DATA_DIR = BASE_DIR / "backend" / "data"
    VECTOR_STORE_DIR = BASE_DIR / "backend" / "vector_store"
    
    # Chunks configuration 
    CHUNK_SIZE = 500
    CHUNK_OVERLAP = 50
    
    # Supported Extensions 
    SUPPORTED_EXTENSIONS = ['.pdf', '.txt']
    
    @classmethod
    def ensure_directories(cls):
        """Create the necessary directories"""
        cls.DATA_DIR.mkdir(exist_ok=True, parents=True)
        cls.VECTOR_STORE_DIR.mkdir(exist_ok=True, parents=True)