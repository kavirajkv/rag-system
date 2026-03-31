import os
from sentence_transformers import SentenceTransformer
import chromadb
from chromadb.config import Settings
from dotenv import load_dotenv
from groq import Groq
from pypdf import PdfReader


load_dotenv()

#Glbal declarations
model = SentenceTransformer(os.getenv("EMBEDDING_MODEL"))
DB_client = chromadb.Client(
    Settings(persist_directory="./chroma_db")
)
llm_client=Groq(api_key=os.getenv("GROQ_API_KEY"))
collection=DB_client.get_or_create_collection("rag")
llm_model=os.getenv("GR0Q_MODEL")

#get content from pdf
def pdf_to_text(file_path):
    try:
        reader = PdfReader(file_path)
        text = ""

        for page in reader.pages:
            text += page.extract_text() or ""

        return text
    except FileNotFoundError:
        print(f"file not found: {file_path}")
        return ""
    except Exception as e:
        print(f"error reading pdf file: {e}")
        return ""

def file_to_content(filepath:str):
    if filepath.endswith(".pdf"):
        content = pdf_to_text(filepath)
    else:
        with open(filepath, 'r') as f:
            try:
                content = f.read()
            except FileNotFoundError:
                print(f"file not found: {filepath}")
                return ""
            except Exception as e: 
                print(f"error reading file: {e}")
                return ""

    return content

#convert file contennt to chunks
def convert_to_chunks(file_path:str, chunk_size=600, overlap=30):
    content=file_to_content(file_path)
    if content=="":
        return []
    
    chunks = []
    start = 0
    while start < len(content):
        end = start + chunk_size
        chunk = content[start:end]
        chunks.append(chunk)
        start += chunk_size - overlap
    
    return chunks

#convert chunks to vector embeddings
def chunks_to_embeddings(chunks):
    embeddings = model.encode(chunks)
    return embeddings

#store embeddings in vector DB
def store_embeddings(chunks,vectors):
    try:
        collection.add(
            documents=chunks,
            embeddings=vectors,
            ids=[str(i) for i in range(len(chunks))]
        )
        return True
    except Exception as e:
        print(f"Error storing vector data: {e}")
        return False
        
def query_embeddings(query):
    query_embedding=model.encode([query])
    results=collection.query(
        query_embeddings=query_embedding,
        n_results=3
    )
    return results["documents"][0]
        
#generate prompt
def generate_prompt(context,query):
    prompt=f"""
        You are a helpful AI assistant.

        Use ONLY the context below to answer the question.
        If the answer is not in the context, say "I don't know".

        Context:
        {context}

        Question:
        {query}

        Answer:
        """
    return prompt

#chat client
def chat_with_llm(model,prompt):
    chat=llm_client.chat.completions.create(
        model=model,
        messages=[
        {
            "role": "user",
            "content": prompt
        }]
    )
    return chat


def main():
    filepath=input("Enter file path: ")
    file=os.path.join(os.getcwd(),filepath)

    chunks = convert_to_chunks(file)
    if not chunks:
        print("no content found in file")
        return

    embeddings = chunks_to_embeddings(chunks)

    stored=store_embeddings(chunks,embeddings)
    if not stored:
        print("error storing vector data")
        return
    
    while True:
        userquery=input("Enter your query: ")
        if userquery=="exit":
            print("exit application")
            break

        results=query_embeddings(userquery)
        if results==[]:
            print("No context found")

        context="\n".join(results)
        prompt=generate_prompt(context,userquery)
        chat=chat_with_llm(llm_model,prompt)

        print(chat.choices[0].message.content)
   
    

if __name__ == '__main__':    main()