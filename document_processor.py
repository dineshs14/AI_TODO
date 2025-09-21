import streamlit as st
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import Chroma
from langchain_community.embeddings import OllamaEmbeddings
import os
import tempfile
from typing import List, Dict

class DocumentProcessor:
    def __init__(self, embeddings_model="llama2"):
        self.embeddings = OllamaEmbeddings(model=embeddings_model)
        self.text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=1000,
            chunk_overlap=200,
            length_function=len,
        )
        self.vector_store = None

    def process_document(self, uploaded_file) -> bool:
        """Process uploaded document and create vector store"""
        try:
            # Create a temporary file to store the uploaded content
            with tempfile.NamedTemporaryFile(delete=False, suffix=os.path.splitext(uploaded_file.name)[1]) as tmp_file:
                tmp_file.write(uploaded_file.getvalue())
                file_path = tmp_file.name

            # Extract text from the document
            if uploaded_file.type == "application/pdf":
                from langchain_community.document_loaders import PyPDFLoader
                loader = PyPDFLoader(file_path)
            else:
                from langchain_community.document_loaders import TextLoader
                loader = TextLoader(file_path)

            documents = loader.load()
            texts = self.text_splitter.split_documents(documents)
            
            # Create vector store
            self.vector_store = Chroma.from_documents(
                documents=texts,
                embedding=self.embeddings,
                persist_directory="./chroma_db"
            )
            
            # Clean up temporary file
            os.unlink(file_path)
            return True
            
        except Exception as e:
            st.error(f"Error processing document: {str(e)}")
            return False

    def query_document(self, query: str, k: int = 3) -> List[Dict]:
        """Query the processed document"""
        if not self.vector_store:
            st.error("Please upload and process a document first.")
            return []

        try:
            results = self.vector_store.similarity_search(query, k=k)
            return [
                {
                    "content": doc.page_content,
                    "source": doc.metadata.get("source", "Unknown"),
                    "page": doc.metadata.get("page", 1)
                }
                for doc in results
            ]
        except Exception as e:
            st.error(f"Error querying document: {str(e)}")
            return []
