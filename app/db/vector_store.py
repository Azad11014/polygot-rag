import faiss
import numpy as np


class DualVectorStore:
    def __init__(self):
        self.index_nomic = faiss.IndexFlatL2(768)
        self.index_bge = faiss.IndexFlatL2(1024)

        self.docs_nomic = []
        self.docs_bge = []

    def clear(self):
        self.index_nomic = faiss.IndexFlatL2(768)
        self.index_bge = faiss.IndexFlatL2(1024)
        self.docs_nomic = []
        self.docs_bge = []

    def add(self, embeddings, texts, model_type):
        array = np.array(embeddings, dtype=np.float32)
        if model_type == "nomic":
            self.index_nomic.add(array)
            self.docs_nomic.extend(texts)
        else:
            self.index_bge.add(array)
            self.docs_bge.extend(texts)

    def search(self, embedding, model_type, k=3):
        if model_type == "nomic":
            if not self.docs_nomic:
                return []
            _, indexes = self.index_nomic.search(
                np.array([embedding], dtype=np.float32),
                min(k, len(self.docs_nomic)),
            )
            return [self.docs_nomic[i] for i in indexes[0] if 0 <= i < len(self.docs_nomic)]

        if not self.docs_bge:
            return []
        _, indexes = self.index_bge.search(
            np.array([embedding], dtype=np.float32),
            min(k, len(self.docs_bge)),
        )
        return [self.docs_bge[i] for i in indexes[0] if 0 <= i < len(self.docs_bge)]
