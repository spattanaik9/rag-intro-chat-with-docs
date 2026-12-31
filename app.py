import os
from dotenv import load_dotenv
import chromadb
from openai import OpenAI
from chromadb.utils import embedding_functions

load_dotenv()

openai_key = os.getenv("OPENAI_API_KEY")

client = OpenAI(api_key = openai_key)

# resp = client.chat.completions.create(
#     model = "gpt-5.4-mini",
#     messages = [
#         {
#             "role": "system", 
#             "content": "You are a helpful assistant."
#         },
#         {
#             "role": "user",
#             "content": "what is the average human life expectancy in India in 2026?"
#         }
#     ]
# )

# print(resp.choices[0].message.content)

openai_ef = embedding_functions.OpenAIEmbeddingFunction(
    api_key = openai_key,
    model_name = "text-embedding-3-small"
)

#initialize chroma client with persistence
chroma_client = chromadb.PersistentClient(path = "chroma-persistent-storage")

collection_name = "document_qa_collection"

collection = chroma_client.get_or_create_collection(
    name = collection_name,
    embedding_function = openai_ef
)

#function to load documents from a directory
def load_documents_from_directory(directory_path):
    documents = []
    for filename in os.listdir(directory_path):
        if filename.endswith(".txt"):
            with open(
                os.path.join(directory_path, filename), "r", encoding="utf-8"
            ) as file:
                documents.append(
                    {
                        'id':filename,
                        'text':file.read()
                    }
                )
    return documents   

def split_text(text, chunk_size=1000, chunk_overlap=20):
    chunks = []
    start = 0
    while start < len(text):
        end = start + chunk_size
        chunks.append(text[start:end])
        start = end - chunk_overlap
    return chunks    

#load documents from the directory
directory_path = "./data"
documents = load_documents_from_directory(directory_path)

print("loaded docs", len(documents))

chunked_documents = []

for doc in documents:
    chunks = split_text(doc["text"])
    for i, chunk in enumerate(chunks):
        chunked_documents.append({
            "id": f"{doc['id']}_chunk{i+1}",
            "text": chunk
        })

print(f"chunked docs into {len(chunked_documents)} chunks")        


#function to generate openai embeddings
def get_openai_embedding(text):
    response = client.embeddings.create(input=text, model="text-embedding-3-small")
    embedding = response.data[0].embedding
    return embedding

#generate embeddings for the document chunks
for doc in chunked_documents:
    doc["embedding"] = get_openai_embedding(doc["text"])

#write data in vector db
for doc in chunked_documents:
    collection.upsert(
        ids=[doc["id"]],
        documents= [doc["text"]],
        embeddings= [doc["embedding"]]
    )    


#function to query documents
def query_documents(question, n_results=2):
    results = collection.query(query_texts=question, n_results=n_results)
    relevant_chunks = []
    # print(results["documents"])
    for sublist in results["documents"]:
        for doc in sublist:
            relevant_chunks.append(doc)
    return relevant_chunks


#function to generate a response from openai
def generate_response(question, relevant_chunks):
    context = "\n\n".join(relevant_chunks)
    prompt = (
        "You are an assistant for question answering tasks. Use the following pieces of "
        "retrieved context to answer the question. If you dont know the answer, say that you dont know."
        "Use 3 sentences max, and keep the answer concise. "
        "\n\nContext:\n" + context 
        # + "\n\nQuestion:\n" + question
    )
    response = client.chat.completions.create(
        model="gpt-5.4-mini",
        messages = [
            {
                "role":"system",
                "content":prompt,
            },
            {
                "role": "user",
                "content": question,
            }
        ]
    )
    answer = response.choices[0].message.content
    return answer


question = "tell me about ai replacing tv writers"
relevant_chunks = query_documents(question)
answer = generate_response(question, relevant_chunks)

print(answer)

