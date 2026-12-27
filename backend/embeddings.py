from langchain_community.embeddings import FastEmbedEmbeddings

def get_embedding_model():
    embeddings = FastEmbedEmbeddings(
        model_name="BAAI/bge-small-en-v1.5",
        max_length=512
    )
    return embeddings