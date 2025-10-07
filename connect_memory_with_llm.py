
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_core.prompts import PromptTemplate
from langchain.chains.retrieval_qa.base import RetrievalQA
from langchain.chains.conversational_retrieval.base import ConversationalRetrievalChain
from langchain_groq import ChatGroq
import os
from langchain_community.vectorstores import FAISS
from langchain.memory import ConversationBufferMemory

from dotenv import load_dotenv
load_dotenv()
#step 1:Setup LLM (Mistral with HuggingFace)
GROQ_API_KEY = os.getenv("GROQ_API_KEY")

def load_llm():
    llm = ChatGroq(
    temperature=0.5,
    groq_api_key=GROQ_API_KEY,
    model="llama3-8b-8192"
)

    return llm


#Step 2:connect LLM with FAISS and Create chain
DB_FAISS_PATH="vectorstore\\db_faiss"

CUSTOM_PROMPT_TEMPLATE="""
Use the pieces of information provided in the context to answer user's question
If you dont know the answer,just say that you dont know,dont try to make up an answer
Dont provide anything out of the given context

Context:{context}
Question:{question}

Start the answer directly . No small talk please.
"""

def set_custom_prompt(custom_prompt):
    prompt=PromptTemplate(template=CUSTOM_PROMPT_TEMPLATE,input_variables=["context","question"])
    return prompt

embedding_model=HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
db=FAISS.load_local(DB_FAISS_PATH,embedding_model,allow_dangerous_deserialization=True)

#Create QA Chain
memory = ConversationBufferMemory(
    memory_key="chat_history",  # 🔑 key for memory
    return_messages=True,
     output_key="answer"
)

llm=load_llm()
qa_chain=ConversationalRetrievalChain.from_llm(
        llm=llm,
        retriever=db.as_retriever(),
         memory=memory,
        return_source_documents=True
        )

user_query = input("Write Query Here: ")
response = qa_chain.invoke({"question": user_query, "chat_history": []})

print("RESULT:", response["answer"])
print("SOURCE DOCUMENTS:", response["source_documents"])