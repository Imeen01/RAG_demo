import os
import hashlib
from pathlib import Path
from typing import List, Optional
import PyPDF2
from langchain_text_splitters import RecursiveCharacterTextSplitter


from .config import Config
from .models import Document, DocumentChunk

class DocumentProcessor:
    """Load and process the documents."""
    
    def __init__(self):
        Config.ensure_directories()
        self.text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=Config.CHUNK_SIZE,
            chunk_overlap=Config.CHUNK_OVERLAP,
            separators=["\n\n", "\n", " ", ""]
        )
    
    def load_documents(self) -> List[Document]:
        """Load all documents from the data folder."""
        documents = []
        
        for file_path in Config.DATA_DIR.iterdir():
            if file_path.suffix.lower() in Config.SUPPORTED_EXTENSIONS:
                doc = self._load_single_document(file_path)
                if doc:
                    documents.append(doc) 
        
        return documents
    
    def _load_single_document(self, file_path: Path) -> Optional[Document]:
        """Load a single document"""
        try:
            content = ""
            
            if file_path.suffix.lower() == '.pdf':
                content = self._read_pdf(file_path)
            elif file_path.suffix.lower() == '.txt':
                content = self._read_txt(file_path)
            
            if not content.strip():
                return None
            
            metadata = self._create_metadata(file_path, content)
            return Document(
                file_path=str(file_path),
                content=content,
                metadata=metadata
            )
            
        except Exception as e:
            print(f"Error while loading {file_path}: {e}")
            return None
    
    def _read_pdf(self, file_path: Path) -> str:
        """Read a PDF file"""
        content = ""
        with open(file_path, 'rb') as file:
            pdf_reader = PyPDF2.PdfReader(file)
            for page in pdf_reader.pages:
                content += page.extract_text() + "\n"
        return content
    
    def _read_txt(self, file_path: Path) -> str:
        """Read a text file"""
        with open(file_path, 'r', encoding='utf-8') as file:
            return file.read()
    
    def _create_metadata(self, file_path: Path, content: str) -> dict:
        """Creates the document metadata"""
        file_hash = hashlib.md5(content.encode()).hexdigest()[:10]
        
        return {
            "file_name": file_path.name,
            "file_path": str(file_path),
            "file_size": os.path.getsize(file_path),
            "file_hash": file_hash,
            "file_type": file_path.suffix.lower()
        }
    
    def split_document(self, document: Document) -> List[DocumentChunk]:
        """Splits a document into chunks"""
        chunks = self.text_splitter.split_text(document.content)
        
        document_chunks = []
        for i, chunk_text in enumerate(chunks):
            chunk_metadata = document.metadata.copy() # chaque chunk hérite des métadonnées du document parent
            chunk_metadata.update({
                "chunk_index": i,
                "total_chunks": len(chunks)
            })
            
            chunk_id = f"{document.metadata['file_hash']}_{i}" 
            
            document_chunks.append(
                DocumentChunk(
                    text=chunk_text,
                    metadata=chunk_metadata,
                    chunk_id=chunk_id
                )
            )
        
        document.chunks = document_chunks
        return document_chunks
    
    def process_all_documents(self) -> List[DocumentChunk]:
        """Process all documents and return all chunks"""
        all_chunks = []
        
        documents = self.load_documents()
        for doc in documents:
            chunks = self.split_document(doc)
            all_chunks.extend(chunks)
        
        
        return all_chunks