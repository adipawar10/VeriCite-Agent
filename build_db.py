import os
import time
from dotenv import load_dotenv
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_community.vectorstores import Chroma
from ingest import extract_text_from_pdfs, chunk_documents

# 1. Load the API key
load_dotenv()
if "GEMINI_API_KEY" in os.environ:
    os.environ["GOOGLE_API_KEY"] = os.environ["GEMINI_API_KEY"]
else:
    print("❌ Error: GEMINI_API_KEY not found. Check your .env file.")
    exit()

DATA_DIR = "data/"
CHROMA_PATH = "chroma_db/"

def main():
    print("🧠 Step 1: Extracting and chunking medical documents...")
    docs = extract_text_from_pdfs(DATA_DIR)
    chunks = chunk_documents(docs)
    
    if not chunks:
        print("❌ No chunks found. Make sure you have PDFs in the 'data/' folder.")
        return

    print("\n🌐 Step 2: Booting up Gemini Embedding Model...")
    embeddings = GoogleGenerativeAIEmbeddings(model="models/gemini-embedding-001")
    
    print("\n🏗️ Step 3: Compiling the Vector Database with Auto-Retries...")
    
    db = Chroma(persist_directory=CHROMA_PATH, embedding_function=embeddings)
    
    # Smaller batches to stay safely under the 100 Requests Per Minute limit
    batch_size = 25 
    for i in range(0, len(chunks), batch_size):
        batch = chunks[i : i + batch_size]
        print(f"  -> Processing chunks {i} to {i + len(batch)} of {len(chunks)}...")
        
        # Bulletproof Retry Logic
        success = False
        while not success:
            try:
                db.add_texts(
                    texts=[chunk["content"] for chunk in batch],
                    metadatas=[{"source": chunk["source"], "chunk_id": chunk["chunk_id"]} for chunk in batch]
                )
                success = True # If it worked, break the loop and continue
            except Exception as e:
                if "429" in str(e):
                    print("  ⚠️ API Speed Limit hit! Sleeping for 45 seconds to let the quota reset...")
                    time.sleep(45)
                else:
                    raise e # If it's a different error, crash normally
                    
        # Standard pause between successful batches
        if i + batch_size < len(chunks):
            print("  ⏳ Pausing for 20 seconds...")
            time.sleep(20)
            
    print(f"\n✅ Success! Database fully built and saved locally to '{CHROMA_PATH}'.")

if __name__ == "__main__":
    main()