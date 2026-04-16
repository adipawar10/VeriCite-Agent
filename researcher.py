import os
from dotenv import load_dotenv
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_community.vectorstores import Chroma

# 1. Load the API key
load_dotenv()
if "GEMINI_API_KEY" in os.environ:
    os.environ["GOOGLE_API_KEY"] = os.environ["GEMINI_API_KEY"]
else:
    print("❌ Error: GEMINI_API_KEY not found. Check your .env file.")
    exit()

CHROMA_PATH = "chroma_db/"

def query_database(query_text):
    print(f"\n🔍 Searching the medical database for: '{query_text}'\n")
    
    # 2. Boot up the exact same embedding model we used to build the DB
    embeddings = GoogleGenerativeAIEmbeddings(model="models/gemini-embedding-001")
    
    # 3. Connect to the existing local database
    db = Chroma(persist_directory=CHROMA_PATH, embedding_function=embeddings)
    
    # 4. Perform a similarity search (find the top 3 most relevant chunks)
    # The database converts your text question into math, compares it to the DB, 
    # and returns the closest matches.
    results = db.similarity_search_with_score(query_text, k=3)
    
    if len(results) == 0:
        print("❌ No matching results found.")
        return

    # 5. Print out the retrieved chunks to verify accuracy
    for i, (doc, score) in enumerate(results):
        print(f"--- 📄 Result {i+1} (Source: {doc.metadata['source']}) ---")
        print(doc.page_content)
        print("-" * 60 + "\n")

if __name__ == "__main__":
    # Let's test the retrieval engine with a standard medical question.
    # Feel free to change this string to a specific question about your PDFs!
    test_question = "What are the primary symptoms, results, or adverse effects mentioned in the study?"
    query_database(test_question)