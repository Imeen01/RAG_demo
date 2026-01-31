import sys
from pathlib import Path
import time

sys.path.append(str(Path(__file__).parent / "src"))

from src.document_loader import DocumentProcessor
from src.vector_store import VectorStore
from src.rag_pipeline import RAGPipeline

print("=" * 60)
print(" HR ASSISTANT demo - RAG with Phi-2 (Document-based)")
print("=" * 60)
   
class DocumentRAG:
    """RAG system that extracts answers from backend/data documents"""
    
    def __init__(self, model="phi:2.7b"):
        self.model = model
        print(f"\n Loading documents from backend/data/...")
        
        # Step 1: Load and process documents
        processor = DocumentProcessor()
        chunks = processor.process_all_documents()
        
        if not chunks:
            print(" No documents found!")
            raise Exception("No documents to process")
        
        print(f" Loaded {len(chunks)} chunks from documents")
        
        # Step 2: Initialize vector store
        print(f"\n Initializing ChromaDB vector store...")
        self.vector_store = VectorStore()
        
        # Clear and add chunks
        self.vector_store.clear_collection()
        self.vector_store = VectorStore()
        self.vector_store.add_document_chunks(chunks)
        
        print(f" Stored {len(chunks)} chunks in vector database")
        
        # Step 3: Initialize RAG pipeline
        print(f"\n Initializing RAG Pipeline...")
        self.rag_pipeline = RAGPipeline(
            vector_store=self.vector_store,
            model_name=model,
            num_context_chunks=3
        )
        
        print(f" RAG Pipeline ready with {model}")
    
    def ask(self, question: str) -> dict:
        """Ask a question and get answer from documents"""
        import requests
        import json
        
        start_time = time.time()
        
        # Step 1: Search documents for relevant context
        print(f"    Searching documents...")
        context_chunks = self.vector_store.search_similar(question, n_results=3)
        
        if not context_chunks:
            return {
                "success": False,
                "answer": "No relevant information found in documents",
                "sources": 0,
                "time": time.time() - start_time
            }
        
        # Step 2: Build context from retrieved chunks
        context_text = "\n\n".join([
            f"[{chunk['metadata']['file_name']}]\n{chunk['text']}"
            for chunk in context_chunks
        ])
        
        # Step 3: Create prompt with context
        prompt = f"""You are an HR Assistant. Answer the question based ONLY on the provided context from HR documents.

CONTEXT FROM DOCUMENTS:
{context_text}

QUESTION: {question}

INSTRUCTIONS:
- Answer based only on the context provided
- If the answer is not in the context, say "This information is not available in the documents"
- Be concise and specific
- Cite which document you're referring to

ANSWER:"""
        
        # Step 4: Generate answer with Phi-2
        try:
            payload = {
                "model": self.model,
                "prompt": prompt,
                "stream": False,
                "options": {
                    "num_predict": 200,
                    "temperature": 0.2,
                    "top_p": 0.9
                }
            }
            
            response = requests.post(
                "http://localhost:11434/api/generate",
                json=payload,
                timeout=120
            )
            
            if response.status_code == 200:
                answer = response.json().get('response', '').strip()
                return {
                    "success": True,
                    "answer": answer,
                    "sources": len(context_chunks),
                    "source_files": [c['metadata']['file_name'] for c in context_chunks],
                    "time": time.time() - start_time
                }
            else:
                return {
                    "success": False,
                    "answer": f"HTTP Error {response.status_code}",
                    "sources": 0,
                    "time": time.time() - start_time
                }
        except requests.exceptions.Timeout:
            return {
                "success": False,
                "answer": "Request timed out. Ollama may be slow.",
                "sources": 0,
                "time": time.time() - start_time
            }
        except Exception as e:
            return {
                "success": False,
                "answer": f"Error: {str(e)}",
                "sources": 0,
                "time": time.time() - start_time
            }

def main():
    """Main HR Assistant with document-based RAG"""
    try:
        # Initialize RAG system
        rag = DocumentRAG()
        
        print("\n HR Assistant Ready!")
        print("Ask questions about company policies, benefits, and procedures")
        print("Type 'exit' to quit")
        print("-" * 60)
        
        while True:
            question = input("\n👤 Question: ").strip()
            
            if question.lower() in ['exit', 'quit', 'bye']:
                print(" Goodbye!")
                break
            
            if not question:
                continue
            
            print(" Thinking...")
            result = rag.ask(question)
            
            if result['success']:
                print(f"\nAnswer:\n{result['answer']}")
                print(f"\n Sources: {', '.join(result['source_files'])}")
                print(f" Time: {result['time']:.1f}s")
            else:
                print(f"\n Error: {result['answer']}")
                print(f" Time: {result['time']:.1f}s")
    
    except Exception as e:
        print(f"\n Failed to initialize: {str(e)}")
        print("Make sure:")
        print("  1. Documents exist in backend/data/")
        print("  2. Ollama is running ('ollama serve')")
        print(f"  3. Model phi:2.7b is installed ('ollama pull phi:2.7b')")

if __name__ == "__main__":
    main()