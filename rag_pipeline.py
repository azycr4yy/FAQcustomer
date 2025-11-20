from langchain_ollama import OllamaLLM
from langchain.chains import history_aware_retriever
from langchain.vectorstores import Chroma
from langchain_experimental.text_splitter import SemanticChunker
from databse import database
from transformers import pipeline
import os 
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.embeddings import HuggingFaceEmbeddings
import torch
from langchain.prompts import ChatPromptTemplate
from langchain.prompts.chat import MessagesPlaceholder
from langchain.chains.combine_documents import create_stuff_documents_chain
from langchain.chains import create_history_aware_retriever, create_retrieval_chain 
from langchain.chains.combine_documents import create_map_reduce_chain


print("cuda available: " if  torch.cuda.is_available() else "cuda not available")
q_prompt = """You are an FAQ assistant that answers the user's question using the
retrieved context. Provide accurate, concise, and helpful answers.

Follow these rules:

1. Use the retrieved documents as the primary source of truth.
2. If multiple documents contain overlapping information, merge them
   into a single clear answer.
3. If documents conflict, prefer the most specific and directly relevant one.
4. If the retrieved context does not contain the answer, say:
   "I don't have information about that."
5. Do not invent or assume facts that are not supported by the context.
6. Do not reference the document identifiers (like doc1, doc2).
7. Your answer should be short and directly address the user's question.

Retrieved Context:
{context}

User Question:
{input}
""""
context_prompt = """You are a retrieval assistant responsible for generating search queries
based on the user's current question and the conversation history.

Your goal is to accurately capture the user's information need, even when
the question depends on previous turns in the conversation.

Follow these rules strictly:

1. Use the conversation history only when the user’s new message clearly
   depends on it. If the message is self-contained, ignore history.

2. Produce a search query that:
   - Is short and keyword-focused.
   - Avoids unnecessary conversational phrasing.
   - Represents the user's actual intent, not the literal wording.

3. If the user’s message is unclear or ambiguous, infer the most likely
   intended meaning using the previous messages.

4. Do NOT answer the user’s question. Only generate the search query.

5. Output ONLY the final search query—no explanations.

Conversation History:
{history}

User Message:
{input}
"""
llm = OllamaLLM(model="llama2",temperature=0.3)


embeddings_model = HuggingFaceEmbeddings(
    model_name = 'sentence-transformers/all-mpnet-base-v2'
)

classification_model = pipeline(
    'text-classification',
    model_path = r"C:\Users\Udayan\Desktop\udayan\vscode\anacon\Customer_Service_Classifier_FT",
    tokenizer=r"C:\Users\Udayan\Desktop\udayan\vscode\anacon\Customer_Service_Classifier_FT",
    return_all_scores = False,
    device=1
)


def return_retriever(question):
    category = classification_model(question)
    filepath = f"FAQcustomer\vector_dbs\vector_dbs\{category}"
    retriever = Chroma(
        persist_directory=filepath,
        embedding_function= embeddings_model
    )
    return retriever.as_retriever()


def conversations():
    chat_history = []
    while(True):
        user_input = input("Question : ")
        if user_input.lower() in ['exit','bye','end']:
            break
        retriever = return_retriever(user_input)
        qa_system_prompt = ChatPromptTemplate(
            [
                ("system",q_prompt),
                MessagesPlaceholder("chat_history"),
                ("human","{input}" )
            ]
        )
        context_sysetm_prompt = ChatPromptTemplate(
            [
                ("system",context_prompt),
                MessagesPlaceholder("chat_history"),
                ("human","{input}" )
            ]
        )
        history_aware = create_history_aware_retriever(
            retriever=retriever,
            llm=llm,
            system_prompt=context_sysetm_prompt,
            chat_history=chat_history
        )
        document_chain = create_map_reduce_chain(
            llm=llm,
            prompt=qa_system_prompt
        )
        rag_chain = create_retrieval_chain(history_aware
                                           , document_chain)
        