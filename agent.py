import os
from typing import TypedDict
from dotenv import load_dotenv
from pydantic import BaseModel, Field
from langchain_google_genai import ChatGoogleGenerativeAI, GoogleGenerativeAIEmbeddings
from langchain_community.vectorstores import Chroma
from langgraph.graph import StateGraph, END
from langchain_core.prompts import ChatPromptTemplate

# 1. Setup Environment & Models
load_dotenv()
os.environ["GOOGLE_API_KEY"] = os.environ["GEMINI_API_KEY"]

# This tells the LLM to automatically try again if the server is busy
llm = ChatGoogleGenerativeAI(
    model="gemini-2.5-flash", 
    temperature=0.1,
    max_retries=3 # It will attempt 3 times before giving up
)

# We use Gemini 1.5 Pro with a very low temperature (0.1) so it sticks to facts, not creativity
llm = ChatGoogleGenerativeAI(model="gemini-2.5-flash", temperature=0.1)
embeddings = GoogleGenerativeAIEmbeddings(model="models/gemini-embedding-001")
db = Chroma(persist_directory="chroma_db/", embedding_function=embeddings)

# 2. Define the "State" (The memory passed back and forth between agents)
class AgentState(TypedDict):
    question: str
    context: str
    draft: str
    feedback: str
    is_verified: bool
    iterations: int

# 3. Define the Structured Output for the Auditor
class AuditResult(BaseModel):
    is_verified: bool = Field(description="True ONLY if every claim in the draft is explicitly supported by the context.")
    feedback: str = Field(description="If false, explain exactly what was hallucinated or missing so the drafter can fix it.")

# --- AGENT NODES ---

def researcher_node(state: AgentState):
    print("\n🕵️‍♂️ [Researcher] Searching database for context...")
    results = db.similarity_search(state["question"], k=4)
    context = "\n\n".join([doc.page_content for doc in results])
    return {"context": context, "iterations": state.get("iterations", 0)}

def drafter_node(state: AgentState):
    print(f"\n✍️ [Drafter] Writing answer (Attempt {state['iterations'] + 1})...")
    
    prompt = ChatPromptTemplate.from_messages([
        ("system", "You are a medical writer. Answer the user's question using ONLY the provided context. If the context does not contain the answer, say 'I cannot answer this based on the provided documents.' \n\nContext: {context}\n\nAuditor Feedback to fix: {feedback}"),
        ("human", "{question}")
    ])
    
    chain = prompt | llm
    # If there is feedback from the auditor, we pass it so the drafter learns and fixes it
    response = chain.invoke({
        "context": state["context"], 
        "question": state["question"],
        "feedback": state.get("feedback", "No feedback yet.")
    })
    
    return {"draft": response.content, "iterations": state["iterations"] + 1}

def auditor_node(state: AgentState):
    print("\n🧐 [Auditor] Fact-checking the draft against the source documents...")
    
    prompt = ChatPromptTemplate.from_messages([
        ("system", "You are a strict medical auditor. Compare the Draft to the Source Context. If the draft includes ANY information not present in the context, reject it. Return a JSON object with 'is_verified' (boolean) and 'feedback' (string)."),
        ("human", "Source Context: {context}\n\nDraft Answer: {draft}")
    ])
    
    # We force the LLM to output our exact Pydantic JSON structure
    structured_llm = llm.with_structured_output(AuditResult)
    chain = prompt | structured_llm
    
    result = chain.invoke({"context": state["context"], "draft": state["draft"]})
    
    if result.is_verified:
        print("   ✅ PASS: Draft is 100% verified.")
    else:
        print(f"   ❌ FAIL: Hallucination detected! Feedback: {result.feedback}")
        
    return {"is_verified": result.is_verified, "feedback": result.feedback}

# --- CONDITIONAL ROUTING ---

def route_audit(state: AgentState):
    if state["is_verified"]:
        return END # Output is safe, end the graph
    elif state["iterations"] >= 3:
        print("\n⚠️ Max retries reached. Forcing exit to prevent infinite loops.")
        return END 
    else:
        return "drafter" # Hallucinated! Send it back to the drafter

# --- BUILD THE GRAPH ---

workflow = StateGraph(AgentState)

workflow.add_node("researcher", researcher_node)
workflow.add_node("drafter", drafter_node)
workflow.add_node("auditor", auditor_node)

workflow.set_entry_point("researcher")
workflow.add_edge("researcher", "drafter")
workflow.add_edge("drafter", "auditor")
workflow.add_conditional_edges("auditor", route_audit)

# Compile the multi-agent system
app = workflow.compile()

if __name__ == "__main__":
    print("🚀 VeriCite-Agent Initialized.")
    test_q = "What are the primary symptoms of the disease discussed in the study?"
    
    final_state = app.invoke({"question": test_q, "iterations": 0})
    
    print("\n" + "="*50)
    print("🏆 FINAL VERIFIED OUTPUT:")
    print("="*50)
    print(final_state["draft"])