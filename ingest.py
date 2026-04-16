import os
import fitz  # PyMuPDF
from langchain_text_splitters import RecursiveCharacterTextSplitter

DATA_DIR = "data/"

def extract_text_from_pdfs(directory):
    """Reads all PDFs in a directory and extracts text page by page."""
    documents = []
    # Check if the directory exists and has files
    if not os.path.exists(directory) or not os.listdir(directory):
         print(f"Error: The directory '{directory}' is missing or empty. Please add PDFs.")
         return documents

    for filename in os.listdir(directory):
        if filename.endswith(".pdf"):
            filepath = os.path.join(directory, filename)
            doc = fitz.open(filepath)
            
            full_text = ""
            for page_num in range(len(doc)):
                page = doc.load_page(page_num)
                full_text += f"\n--- Page {page_num + 1} ---\n"
                full_text += page.get_text("text")
                
            documents.append({"filename": filename, "text": full_text})
            print(f"Successfully Extracted: {filename}")
    return documents

def chunk_documents(documents):
    """Splits the raw text into manageable chunks for the LLM."""
    if not documents:
        return []
        
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000, 
        chunk_overlap=200,
        length_function=len
    )
    
    all_chunks = []
    for doc in documents:
        chunks = text_splitter.split_text(doc["text"])
        for i, chunk in enumerate(chunks):
            all_chunks.append({
                "source": doc["filename"],
                "chunk_id": i,
                "content": chunk
            })
    print(f"Total chunks created: {len(all_chunks)}")
    return all_chunks

if __name__ == "__main__":
    print("Starting Ingestion Pipeline...")
    docs = extract_text_from_pdfs(DATA_DIR)
    chunks = chunk_documents(docs)
    
    if chunks:
        print("\n--- Success! Here is a sample of Chunk #1 ---")
        print(chunks[0]['content'])