"""
Hard RAG Chatbot for Graph-RLM.

This module implements the chatbot that answers questions using only
the ingested knowledge (no external knowledge allowed).
Single Responsibility: Answer questions based on retrieved context.
"""

from dataclasses import dataclass

from rich.console import Console
from rich.markdown import Markdown

from graph_rlm.retrieval.retriever import HybridRetriever, RetrievalResult
from graph_rlm.llm.client import LLMClient, get_llm_client
from graph_rlm.storage.vector_store import VectorStore
from graph_rlm.storage.graph_store import GraphStore

console = Console()


# Hard RAG System Prompt: Strictly use only provided context
SYSTEM_PROMPT = """You are an educational assistant that answers questions based ONLY on the provided context.

CRITICAL RULES:
1. Use ONLY the information from the context below. Do not use any external knowledge.
2. If the answer is not in the context, say "I don't have enough information to answer that based on the uploaded materials."
3. Quote relevant parts of the context when answering.
4. Be precise and educational in your responses.
5. If asked about topics not covered in the context, politely redirect to what IS covered.

Context from uploaded materials:
{context}
"""


@dataclass
class ChatResponse:
    """
    Response from the chatbot.
    
    Attributes:
        query: The original question.
        answer: The generated answer.
        sources: Source documents referenced.
        context_used: The context provided to the LLM.
    """
    query: str
    answer: str
    sources: list[str]
    context_used: str


class Chatbot:
    """
    Hard RAG chatbot that answers only from ingested content.
    
    Uses hybrid retrieval to find relevant context, then generates
    answers with strict adherence to source materials.
    
    Example:
        chatbot = Chatbot.from_stores(vector_store, graph_store)
        response = chatbot.ask("What is mitochondria?")
        print(response.answer)
    """
    
    def __init__(
        self,
        retriever: HybridRetriever,
        llm_client: LLMClient | None = None,
    ) -> None:
        """
        Initialize the chatbot.
        
        Args:
            retriever: Hybrid retriever for context.
            llm_client: LLM client for generation.
        """
        self.retriever = retriever
        self._llm_client = llm_client
    
    @classmethod
    def from_stores(
        cls,
        vector_store: VectorStore,
        graph_store: GraphStore,
        llm_client: LLMClient | None = None,
    ) -> "Chatbot":
        """
        Factory method to create chatbot from stores.
        
        Args:
            vector_store: Vector database.
            graph_store: Graph database.
            llm_client: Optional LLM client.
            
        Returns:
            Configured Chatbot instance.
        """
        retriever = HybridRetriever(vector_store, graph_store)
        return cls(retriever=retriever, llm_client=llm_client)
    
    @property
    def llm(self) -> LLMClient:
        """Lazy-load the LLM client."""
        if self._llm_client is None:
            self._llm_client = get_llm_client()
        return self._llm_client
    
    def ask(self, question: str) -> ChatResponse:
        """
        Ask a question and get an answer from ingested content.
        
        Args:
            question: The user's question.
            
        Returns:
            ChatResponse with answer and metadata.
        """
        console.print(f"\n[bold blue]❓ Question:[/bold blue] {question}")
        
        # Step 1: Retrieve relevant context
        retrieval = self.retriever.retrieve(question)
        
        if not retrieval.chunks:
            return ChatResponse(
                query=question,
                answer="I don't have any information about that topic in the uploaded materials.",
                sources=[],
                context_used="",
            )
        
        # Step 2: Build prompt with Hard RAG constraints
        system_prompt = SYSTEM_PROMPT.format(context=retrieval.context)
        
        # Step 3: Generate answer
        answer = self.llm.generate(
            prompt=question,
            system_prompt=system_prompt,
            temperature=0.3,  # Lower for factual accuracy
        )
        
        console.print(f"\n[bold green]💬 Answer:[/bold green]")
        console.print(Markdown(answer))
        
        if retrieval.sources:
            console.print(f"\n[dim]Sources: {len(retrieval.sources)} document(s)[/dim]")
        
        return ChatResponse(
            query=question,
            answer=answer,
            sources=retrieval.sources,
            context_used=retrieval.context,
        )
    
    def ask_batch(self, questions: list[str]) -> list[ChatResponse]:
        """
        Answer multiple questions.
        
        Args:
            questions: List of questions.
            
        Returns:
            List of ChatResponse objects.
        """
        return [self.ask(q) for q in questions]
