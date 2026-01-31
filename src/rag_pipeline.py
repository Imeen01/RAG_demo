# backend/src/rag_pipeline.py
from typing import List, Dict, Any, Optional, Union, Generator
import time
from .vector_store import VectorStore

class RAGPipeline:
    """Complete RAG pipeline with search and generation"""
    
    def __init__(self, 
                 vector_store: Optional[VectorStore] = None,
                 model_name: str = "llama2:7b",
                 num_context_chunks: int = 3):
        """
        Initialize RAG pipeline
        
        Args:
            vector_store: Instance of VectorStore (if None, creates a new one)
    model_name: Name of the Ollama model (llama2, mistral, etc.)
    num_context_chunks: Number of contextual chunks to use
        """
        print(f" Initialisation of RAG pipeline ...")
        print(f"   Model: {model_name}")
        print(f"   Context chunks: {num_context_chunks}")
        
        # Initialize the vector store if necessary
        self.vector_store = vector_store or VectorStore()
        
        # Configuration
        self.model_name = model_name
        self.num_context_chunks = num_context_chunks
        
        # Test Ollama connexion
        self._test_ollama_connection()
        
        print(f" Pipeline RAG ready")
    
    def _test_ollama_connection(self):
        """Test connection to Ollama"""
        print(f"\n Ollama connection test...")
        
        try:
            import requests
            response = requests.get("http://localhost:11434/api/tags")
            
            if response.status_code == 200:
                models = response.json().get("models", [])
                print(f" Ollama is running")
                print(f" Available models:")
                
                for model in models:
                    model_name = model.get("name", "").replace(":latest", "")
                    size_gb = model.get("size", 0) / 1_000_000_000
                    print(f"      - {model_name} ({size_gb:.1f} GB)")
                
                # Check if our model is available
                if any(self.model_name in m.get("name", "") for m in models):
                    print(f"    Model '{self.model_name}' found")
                else:
                    print(f"     Model '{self.model_name}' not found")
                    print(f"    Run: ollama pull {self.model_name}")
            
            else:
                print(f" Ollama is not responding (code: {response.status_code})")
                print(f" Start Ollama: ollama serve")
                
        except Exception as e:
            print(f" Ollama connection error: {e}")
            print(f" Ensure Ollama is installed and started")
    
    def _create_prompt(self, question: str, context_chunks: List[Dict[str, Any]]) -> str:
        """Creates a structured prompt for the LLM"""
        
        # Build the context
        context_text = "\n\n".join([
            f"[Document {i+1} - Source: {chunk['metadata']['file_name']} - Score: {chunk['score']:.3f}]\n"
            f"{chunk['text']}"
            for i, chunk in enumerate(context_chunks)
        ])
        
        # Prompt in english adapated for ollama
        prompt = f"""You are an expert AI HR assistant. You answer questions using ONLY the provided context.

        CONTEXT (document exerpts):
        {context_text}

        QUESTION: {question}

        INSTRUCTIONS:
        1. Answer ONLY using the information from the context
        2. If the context does not contain the information, clearly state "I cannot find this information in the provided documents"
        3. Be concise and precise
        4. Cite your sources (document numbers)
        5. Respond in English

        RESPONSE:"""
        
        return prompt
    
    def _generate_with_ollama(self, prompt: str, stream: bool = False) -> Union[str, Generator[str, None, None]]:
        """Generate a response with Ollama API"""
        try:
            import requests
            import json
            
            url = "http://localhost:11434/api/generate"
            
            payload = {
                "model": self.model_name,
                "prompt": prompt,
                "stream": stream,
                "options": {
                    "temperature": 0.2,  # low for more precision
                    "top_p": 0.9,
                    "num_predict": 1000  # Tokens max
                }
            }
            
            if stream:
                # for the streaming used in the interface ( interactive mode ) 
                response = requests.post(url, json=payload, stream=True, timeout=120)
                response.raise_for_status()
                
                result_text = ""
                for line in response.iter_lines():
                    if line:
                        try:
                            data = json.loads(line.decode('utf-8'))
                            if 'response' in data:
                                result_text += data['response']
                            if data.get('done', False):
                                break
                        except:
                            continue
                return result_text
            
            else:
                # For complete response
                response = requests.post(url, json=payload, timeout=120)
                response.raise_for_status()
                
                result = response.json()
                return result.get('response', '').strip()
                
        except requests.exceptions.ConnectionError:
            return " Error: Ollama is not started. Run 'ollama serve' in a terminal."
        except Exception as e:
            return f" Generation error : {str(e)}"
    
    def ask_question(self, question: str, stream: bool = False) -> Union[Dict[str, Any], Dict[str, Generator]]:
        """
        Ask a question to the RAG system
        
        Args:
            question: User question String
            stream: if True, return a generator for streaming
            
        Returns:
            Dictionary with response and metadata
        """
        print(f"\n QUESTION: {question}")
        start_time = time.time()
        
        # Step 1: Semantic search
        search_start = time.time()
        context_chunks = self.vector_store.search_similar(
            question, 
            n_results=self.num_context_chunks
        )
        search_time = time.time() - search_start
        
        if not context_chunks:
            return {
                "answer": "I did not find any relevant documents to answer your question.",
                "context_chunks": [],
                "search_time": search_time,
                "generation_time": 0,
                "total_time": time.time() - start_time
            }
        
        print(f"    Search: {len(context_chunks)} results ({search_time:.2f}s)")
        for i, chunk in enumerate(context_chunks):
            print(f"      {i+1}. {chunk['metadata']['file_name']} (score: {chunk['score']:.3f})")
        
        # Step 2: Prompt construction
        prompt = self._create_prompt(question, context_chunks)
        
        # Step 3: Generation with Ollama
        gen_start = time.time()
        
        if stream:
            # For streaming, return a generator
            def stream_generator():
                full_response = ""
                
                # Send metadata first
                yield {
                    "type": "metadata",
                    "search_time": search_time,
                    "context_chunks": context_chunks
                }
                
                # Then stream the response
                for chunk in self._generate_with_ollama(prompt, stream=True):
                    full_response += chunk
                    yield {
                        "type": "chunk",
                        "chunk": chunk,
                        "full_response": full_response
                    }
                
                # Finally, the statistics
                gen_time = time.time() - gen_start
                yield {
                    "type": "stats",
                    "generation_time": gen_time,
                    "total_time": time.time() - start_time
                }
            
            return {"stream": stream_generator()}
        
        else:
            # Complete answer
            answer = self._generate_with_ollama(prompt, stream=False)
            gen_time = time.time() - gen_start
            total_time = time.time() - start_time
            
            print(f" Génération: {gen_time:.2f}s")
            print(f" Total: {total_time:.2f}s")
            
            return {
                "answer": answer,
                "context_chunks": context_chunks,
                "search_time": search_time,
                "generation_time": gen_time,
                "total_time": total_time,
                "prompt_length": len(prompt)
            }
    
    def test_system(self, test_questions: List[str] = None):
        """Test the complete system with questions"""
        
        if test_questions is None:
            test_questions = [
                "What is the main topic of the documents?",
                "Can you summarize the important information for me?",
                "What are the mentioned limitations?"
            ]
        
        print(f"\n TEST RAG SYSTEM")
        print("=" * 50)
        
        for i, question in enumerate(test_questions):
            print(f"\nTest {i+1}/{len(test_questions)}")
            print(f"Q: {question}")
            
            result = self.ask_question(question)
            
            print(f"A: {result['answer'][:200]}...")
            print(f"   Temps: {result['total_time']:.2f}s")
            print(f"   Sources: {len(result['context_chunks'])}")