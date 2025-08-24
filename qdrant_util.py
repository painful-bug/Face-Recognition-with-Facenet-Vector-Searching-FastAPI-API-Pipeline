from unittest import result
from xmlrpc import client
from qdrant_client import QdrantClient
from qdrant_client.models import VectorParams, Distance
from qdrant_client.models import PointStruct
from qdrant_client.models import Filter, FieldCondition, MatchAny, FilterSelector
from qdrant_client.http import models
import numpy as np
import os
import uuid
from dotenv import load_dotenv
load_dotenv()

INDEX_NAME = "face_embedding_index"
EMBEDDING_SIZE = 512  # standard for facenet_pytorch

class QdrantDB():
    def __init__(self, index_name, embedding_size):
        self.client = QdrantClient(
            url=os.getenv("QDRANT_URL"),
            api_key=os.getenv("QDRANT_ACCESS_KEY"),
        )
        self.index_name = index_name or INDEX_NAME
        self.embedding_size = embedding_size or EMBEDDING_SIZE
        self.create_collection_if_not_exists()

    def create_collection_if_not_exists(self):
        if not self.client.collection_exists(self.index_name):
            self.client.create_collection(
                collection_name=self.index_name,
                vectors_config=VectorParams(
                    size=self.embedding_size, distance=Distance.COSINE),
            )

    def db_exists(self):
        return self.client.collection_exists(self.index_name)

    def insert_embeddings(self, person_names: list[str], embeddings: np.ndarray):
        points = [
            PointStruct(
                id=str(uuid.uuid4()),
                vector=embedding.tolist(),
                payload={"person_name": person_name}
            )
            for person_name, embedding in zip(person_names, embeddings)
        ]
        self.client.upsert(
            collection_name=self.index_name,
            points=points,
        )

    def search_embeddings(self, query_embedding: np.ndarray, top_k: int = 5):
        results = self.client.search(
            collection_name=self.index_name,
            query_vector=query_embedding,
            limit=top_k
        )
        return results

    def get_all_embeddings(self):
        points = []
        next_page_offset = None
        embeddings = []
        names = []

        while True:
            response, next_page_offset = self.client.scroll(
                collection_name=self.index_name,
                limit=1000,  # You can adjust this batch size
                offset=next_page_offset,
                with_payload=True,
                with_vectors=True,
                # filter=Filter(must=[]),  # No filter: fetch all points
            )
            points.extend(response)
            if not next_page_offset:
                break
        for point in points:
            person_name = point.payload.get("person_name", "Unknown")
            person_embedding = point.vector
            names.append(person_name)
            embeddings.append(person_embedding)
        # Now, points contains all vectors/points from your collection
        print(f"Total points retrieved: {len(points)}")
        return embeddings, names

    def delete_all_vectors(self):
        self.client.delete(
            collection_name=self.index_name,
            points_selector=models.FilterSelector(
                filter=models.Filter(must=[])
            ),
        )

        print(f"All vectors deleted from collection '{self.index_name}'.")