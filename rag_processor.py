import streamlit as st
from langchain_chroma import Chroma
from langchain_community.embeddings import OllamaEmbeddings
from langchain_community.document_loaders import PyPDFLoader, TextLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
import tempfile
import os

class DocumentProcessor:
    def __init__(self, embeddings_model="llama2"):
        self.embeddings = OllamaEmbeddings(model=embeddings_model)
        self.text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=1000,
            chunk_overlap=200,
            length_function=len,
        )
        self.vector_store = None
        
    def process_document(self, uploaded_file):
        """Process uploaded document and create vector store"""
        try:
            # Create temporary file
            with tempfile.NamedTemporaryFile(delete=False, suffix=os.path.splitext(uploaded_file.name)[1]) as tmp_file:
                tmp_file.write(uploaded_file.getvalue())
                file_path = tmp_file.name

            # Load document based on file type
            if uploaded_file.type == "application/pdf":
                loader = PyPDFLoader(file_path)
            else:
                loader = TextLoader(file_path)

            documents = loader.load()
            texts = self.text_splitter.split_documents(documents)
            
            # Create vector store
            self.vector_store = Chroma.from_documents(
                documents=texts,
                embedding=self.embeddings,
                persist_directory="./chroma_db"
            )
            
            # Clean up temp file
            os.unlink(file_path)
            return True
            
        except Exception as e:
            st.error(f"Error processing document: {str(e)}")
            return False
    
    def query_document(self, query: str, k: int = 3):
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

    def get_document_summary(self):
        """Generate a summary of the processed document"""
        if not self.vector_store:
            return None
        
        try:
            # Get key topics from the document
            topics = self.vector_store.similarity_search(
                "What are the main topics and concepts in this document?",
                k=5
            )
            return [doc.page_content for doc in topics]
        except Exception as e:
            st.error(f"Error generating summary: {str(e)}")
            return None
