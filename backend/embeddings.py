from typing import List
from fastembed import TextEmbedding
from langchain_core.embeddings import Embeddings


class CustomFastEmbedEmbeddings(Embeddings):
    def __init__(
        self,
        model_name: str = "BAAI/bge-small-en-v1.5",
        max_length: int = 512,
    ):
        self.model = TextEmbedding(
            model_name=model_name,
            max_length=max_length,
        )

    def embed_documents(self, texts: List[str]) -> List[List[float]]:
        return [vec.tolist() for vec in self.model.embed(texts)]

    def embed_query(self, text: str) -> List[float]:
        return next(self.model.embed([text])).tolist()


def get_embedding_model():
    return CustomFastEmbedEmbeddings(
        model_name="BAAI/bge-small-en-v1.5",
        max_length=512,
    )
