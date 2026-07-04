import sys
import os

# Add project root to path
sys.path.append(os.getcwd())

from graph_rlm.storage.vector_store import VectorStore
from graph_rlm.storage.graph_store import GraphStore
from graph_rlm.retrieval.chatbot import Chatbot

def verify_system():
    print("--- Verifying Graph-RLM Phase 1 ---")
    
    # 1. Verify Storage Loading
    try:
        v_store = VectorStore()
        g_store = GraphStore()
        print(f"Vector Store: {v_store.count} chunks")
        print(f"Graph Store:  {g_store.node_count} nodes, {g_store.edge_count} edges")
        
        if v_store.count == 0:
            print("FAILURE: No data in Vector Store. Ingestion failed?")
            return
            
    except Exception as e:
        print(f"FAILURE: Could not load stores. {e}")
        return

    # 2. Verify Retrieval
    chatbot = Chatbot.from_stores(v_store, g_store)
    
    test_questions = [
        "What is a Recursive Language Model?",
        "How is RLM different from Transformer-XL?",
        "What is the publication date of the paper?"
    ]
    
    for q in test_questions:
        print(f"\nQuery: {q}")
        try:
            response = chatbot.ask(q)
            # The chatbot prints to console, but we can also check the object
            if not response.answer or "I don't have enough information" in response.answer:
                 print(f"WARNING: Weak or empty answer for '{q}'")
            else:
                 print("SUCCESS: Received answer.")
        except Exception as e:
            print(f"ERROR: Retrieval failed. {e}")

if __name__ == "__main__":
    verify_system()
