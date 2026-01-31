from dataclasses import dataclass
from typing import List, Dict, Any


@dataclass
class DocumentChunk:
    """Represents a document chunk with metadata"""
    text: str
    metadata: Dict[str, Any]
    chunk_id: str
    
    def to_dict(self) -> Dict[str, Any]:
        """Converts to dictionary for storage"""
        return {
            "text": self.text,
            "metadata": self.metadata,
            "chunk_id": self.chunk_id
        }

@dataclass
class Document:
    """Represents a complete document"""
    file_path: str
    content: str
    metadata: Dict[str, Any]
    chunks: List[DocumentChunk] = None
    
    def __post_init__(self):
        if self.chunks is None:
            self.chunks = []