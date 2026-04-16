import streamlit as st
from agent import app # This imports your compiled LangGraph workflow

# 1. Setup the Page Layout
st.set_page_config(page_title="VeriCite-Agent", page_icon="🧬", layout="centered")

st.title("🧬 VeriCite-Agent")
st.markdown("**Self-Correcting Medical Knowledge Extraction**")
st.markdown("""
This tool uses a multi-agent backend (Researcher ➡️ Drafter ➡️ Auditor) to extract data from dense clinical trials. 
If the Drafter hallucinates or fails to cite the source, the Auditor strictly rejects the draft and forces an automatic rewrite.
""")

st.divider()

# 2. The User Interface
query = st.text_area("Search the Medical Database:", placeholder="e.g., What are the primary symptoms of the disease discussed in the study?")

if st.button("Run Extraction & Audit", type="primary"):
    if query:
        # This spinner shows while the agents are talking to each other
        with st.spinner("🤖 Agents are working... (Watch your terminal for real-time audit logs!)"):
            
            # 3. Trigger your LangGraph workflow
            final_state = app.invoke({"question": query, "iterations": 0})
            
            # 4. Display the Results
            st.success(f"✅ Strict Audit Passed! (Completed in {final_state['iterations']} draft attempts)")
            
            st.subheader("🏆 Verified Output:")
            st.info(final_state["draft"])
            
            # Adds a drop-down menu so they can see the raw text the AI used
            with st.expander("View Retrieved Source Context"):
                st.write(final_state["context"])
                
    else:
        st.warning("Please enter a question first.")

        