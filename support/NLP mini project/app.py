import gradio as gr
from modules.pdf_loader import extract_text_from_pdf
from modules.text_embedder import chunk_text, embed_chunks, model
from modules.clustering import recursive_hdbscan
from modules.knowledge_graph import build_knowledge_graph
from modules.chatbot import query_knowledge_graph
from modules.utils import save_graph

def process_pdf(pdf_path):
    text = extract_text_from_pdf(pdf_path)
    chunks = chunk_text(text)
    embeddings = embed_chunks(chunks)
    clusters = recursive_hdbscan(embeddings)
    graph = build_knowledge_graph(chunks, embeddings, clusters)
    save_graph(graph)
    return chunks, embeddings, graph

chunks, embeddings, graph = None, None, None

def upload_and_process(pdf):
    global chunks, embeddings, graph
    chunks, embeddings, graph = process_pdf(pdf.name)
    return "PDF processed and knowledge graph created successfully!"

def chatbot(query):
    global chunks, embeddings, graph
    if not chunks:
        return "Please upload and process a PDF first."
    return query_knowledge_graph(query, model, embeddings, chunks, graph)

with gr.Blocks() as demo:
    gr.Markdown("# 🧠 Local AI Knowledge Graph Chatbot")
    pdf_input = gr.File(label="Upload PDF")
    process_btn = gr.Button("Process PDF")
    status = gr.Textbox(label="Status")
    chat_input = gr.Textbox(label="Ask a question")
    chat_output = gr.Textbox(label="Answer")

    process_btn.click(upload_and_process, inputs=pdf_input, outputs=status)
    chat_input.submit(chatbot, inputs=chat_input, outputs=chat_output)

demo.launch()
