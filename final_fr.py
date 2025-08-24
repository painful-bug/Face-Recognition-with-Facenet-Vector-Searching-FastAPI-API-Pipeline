# !pip install kagglehub facenet_pytorch qdrant-client[fastembed]
import matplotlib

# matplotlib.use('widget')  # Use non-interactive backend to avoid GUI issues
from matplotlib import pyplot as plt
import torch
from torch.utils.data import DataLoader, Dataset
from torchvision import datasets
import cv2
from facenet_pytorch import MTCNN, InceptionResnetV1
from PIL import Image
import os
import numpy as np
import pickle
import pandas as pd
from collections import defaultdict

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.svm import SVC
from sklearn.metrics import classification_report, accuracy_score
from sklearn.neighbors import NearestNeighbors  # Retained for optional local fallback

from qdrant_util import QdrantDB  # Custom Qdrant wrapper class


import kagglehub

# Download latest version
path = kagglehub.dataset_download("cybersimar08/face-recognition-dataset")

print("Path to dataset files:", path)

DATASET_PATH = os.path.join(path, "Dataset/Faces/")
# DATASET_PATH = "images"
INDEX_NAME = "face_embedding_index"
EMBEDDING_SIZE = 512  # standard for facenet_pytorch


def collate_fn(x):
    return x[0]


class FaceRecognitionSystem:
    """Face recognition system with optional Qdrant vector search backend."""

    def __init__(
        self,
        dataset_path=DATASET_PATH,
        distance_threshold=0.8,
        device=None,
        output_dir="output",
        temp_dir="faces",
        model_dir="models",
        use_qdrant: bool = True,
        qdrant_top_k: int = 3,
    ):
        # Basic config
        self.dataset_path = dataset_path
        self.distance_threshold = distance_threshold
        self.output_dir = output_dir
        self.model_dir = model_dir
        self.temp_dir = temp_dir
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.index_name = "face_embedding_index"
        self.embedding_size = 512
        # Files
        self.classifier_file = os.path.join(self.model_dir, "classifier.pkl")
        self.label_encoder_file = os.path.join(self.model_dir, "label_encoder.pkl")
        self.nn_model_file = os.path.join(self.model_dir, "nn_model.pkl")
        # Vector DB
        self.db = QdrantDB(self.index_name, self.embedding_size)
        self.use_qdrant = use_qdrant
        self.qdrant_top_k = qdrant_top_k
        # Dirs
        os.makedirs(self.output_dir, exist_ok=True)
        os.makedirs(self.temp_dir, exist_ok=True)
        os.makedirs(self.model_dir, exist_ok=True)
        # Models
        print(f"Initializing Face Recognition System on device: {self.device}")
        # Keep_all=True is needed to get all detected faces
        self.mtcnn = MTCNN(
            keep_all=True, image_size=160, device=self.device
        )  # Pass device to MTCNN
        self.resnet = InceptionResnetV1(
            pretrained="vggface2", device=self.device
        ).eval()  # Pass device to ResNet
        # State
        self.clf = None
        self.le = None
        self.nn_model = None
        self.known_embeddings = (
            None  # These will be loaded from Qdrant when needed for NN fallback
        )
        self.known_names = (
            None  # These will be loaded from Qdrant when needed for NN fallback
        )
        print("Face Recognition System initialized successfully.")

    def create_or_load_embeddings(self, rebuild=False):
        # This function is now primarily for *creating* embeddings in Qdrant
        # or verifying they exist. It returns the full set from Qdrant for training.
        if not self.db.db_exists() or rebuild:
            print(
                "Creating training dataset from individual images and uploading to Qdrant..."
            )

            total_faces_processed = 0

            # Iterate through each person's directory
            for person_name in os.listdir(self.dataset_path):
                person_dir = os.path.join(self.dataset_path, person_name)
                if not os.path.isdir(person_dir):
                    continue

                print(f"Processing images for: {person_name}")
                # Iterate through each image in the person's directory
                for image_name in os.listdir(person_dir):
                    image_path = os.path.join(person_dir, image_name)
                    if not os.path.isfile(image_path):
                        continue

                    print(f"  Processing image: {image_name}")
                    img = None  # Initialize img before the try block
                    aligned_faces = None  # Initialize aligned_faces before try block
                    prob = None  # Initialize prob before try block
                    try:
                        img = Image.open(image_path).convert("RGB")
                        # Detect and align faces in the single image using the main call
                        # Ensure mtcnn is on the correct device - already done in __init__
                        aligned_faces, prob = self.mtcnn(img, return_prob=True)

                        if aligned_faces is not None and len(aligned_faces) > 0:
                            # Handle multiple faces detected per image
                            if isinstance(aligned_faces, list):
                                faces_to_process = (
                                    aligned_faces  # It's already a list of tensors
                                )
                            elif (
                                isinstance(aligned_faces, torch.Tensor)
                                and aligned_faces.ndim == 4
                            ):
                                # If it's a batch tensor, convert to list of tensors
                                faces_to_process = [
                                    aligned_faces[i]
                                    for i in range(aligned_faces.shape[0])
                                ]
                            else:
                                print(
                                    f"WARNING: Unexpected type or shape for aligned_faces: {type(aligned_faces)}, shape: {aligned_faces.shape if isinstance(aligned_faces, torch.Tensor) else 'N/A'}. Cannot process faces."
                                )
                                faces_to_process = []  # Skip processing faces from this image

                            for i, face in enumerate(faces_to_process):
                                p = self._safe_prob(prob, i)
                                print(
                                    f"    Face {i} detected with probability: {p:.6f}"
                                )

                                if (
                                    isinstance(face, torch.Tensor)
                                    and face.ndim == 3
                                    and face.shape[0] == 3
                                ):  # Ensure face is a 3D tensor [3, 160, 160]
                                    # Ensure resnet is on the correct device - already done in __init__
                                    with (
                                        torch.no_grad()
                                    ):  # Disable gradient calculation
                                        # Move face tensor to correct device to avoid type mismatch
                                        face = face.to(self.device)
                                        # Pass the 3D tensor with an added batch dimension [1, 3, 160, 160]
                                        embedding = (
                                            self.resnet(face.unsqueeze(0))
                                            .detach()
                                            .cpu()
                                            .squeeze(0)
                                            .numpy()
                                        )

                                    # Insert embedding directly into Qdrant
                                    self.db.insert_embeddings(
                                        [person_name],
                                        np.array([embedding], dtype=np.float32),
                                    )
                                    total_faces_processed += 1
                                    del (
                                        embedding
                                    )  # Explicitly delete embedding after use
                                else:
                                    print(
                                        f"ERROR: Aligned face {i} has unexpected shape or type ({face.shape if isinstance(face, torch.Tensor) else type(face)}). Cannot get embedding."
                                    )

                            # Explicitly delete aligned_faces after processing all faces
                            if isinstance(aligned_faces, list):
                                for face in aligned_faces:
                                    del face
                            elif isinstance(aligned_faces, torch.Tensor):
                                del aligned_faces

                        else:
                            print(f"    No face detected or aligned in {image_name}")

                    except Exception as e:
                        print(f"Error processing {image_path}: {e}")
                        # Explicitly delete img and aligned_faces even if an error occurred
                        if img is not None:
                            del img
                        if aligned_faces is not None:
                            if isinstance(aligned_faces, list):
                                for face in aligned_faces:
                                    del face
                            elif isinstance(aligned_faces, torch.Tensor):
                                del aligned_faces
                        if prob is not None:
                            del prob

                        continue  # Skip to the next image

            print(
                f"Finished processing all images. Detected and embedded {total_faces_processed} faces."
            )

            if total_faces_processed == 0:
                print("WARNING: No faces were detected in the entire training dataset!")
                # Even if no faces, attempt to retrieve from Qdrant (should be empty)
                print("Attempting to retrieve from Qdrant...")

            # Always retrieve all embeddings and names from Qdrant after processing (or if rebuilding was false)
            print("Retrieving all embeddings and names from Qdrant (AFTER CREATION/UPDATION OF DB)...")
            embeddings_for_clf, names_for_clf = self.db.get_all_embeddings()
            embeddings_for_clf = np.array(embeddings_for_clf, dtype=np.float32)

            print(f"Retrieved {len(embeddings_for_clf)} embeddings from Qdrant.")
            print(f"Corresponding names count: {len(names_for_clf)}")

            # Return embeddings and names retrieved from Qdrant
            return embeddings_for_clf, names_for_clf
        else:
            print("Embeddings already exist in Qdrant.")
            # Load embeddings and names from Qdrant
            embeddings, names = self.db.get_all_embeddings()
            embeddings = np.array(embeddings, dtype=np.float32)
            print("RETRIEVED EMBEDDINGS FROM QDRANT")
            print("EMBEDDINGS SHAPE : ", embeddings.shape)
            print(f"Loaded {len(embeddings)} embeddings.")
            print(f"Names: {names}")
            return embeddings, names

    def update_index(self, person_name : str, image_path : str):
        total_faces_processed = 0
        print(f"  Processing image: {person_name} - {image_path}")
        img = None  # Initialize img before the try block
        aligned_faces = None  # Initialize aligned_faces before try block
        prob = None  # Initialize prob before try block
        try:
            img = Image.open(image_path).convert("RGB")
            # Detect and align faces in the single image using the main call
            # Ensure mtcnn is on the correct device - already done in __init__
            aligned_faces, prob = self.mtcnn(img, return_prob=True)

            if aligned_faces is not None and len(aligned_faces) > 0:
                # Handle multiple faces detected per image
                if isinstance(aligned_faces, list):
                    faces_to_process = (
                        aligned_faces  # It's already a list of tensors
                    )
                elif (
                    isinstance(aligned_faces, torch.Tensor)
                    and aligned_faces.ndim == 4
                ):
                    # If it's a batch tensor, convert to list of tensors
                    faces_to_process = [
                        aligned_faces[i]
                        for i in range(aligned_faces.shape[0])
                    ]
                else:
                    print(
                        f"WARNING: Unexpected type or shape for aligned_faces: {type(aligned_faces)}, shape: {aligned_faces.shape if isinstance(aligned_faces, torch.Tensor) else 'N/A'}. Cannot process faces."
                    )
                    faces_to_process = []  # Skip processing faces from this image

                for i, face in enumerate(faces_to_process):
                    p = self._safe_prob(prob, i)
                    print(
                        f"    Face {i} detected with probability: {p:.6f}"
                    )

                    if (
                        isinstance(face, torch.Tensor)
                        and face.ndim == 3
                        and face.shape[0] == 3
                    ):  # Ensure face is a 3D tensor [3, 160, 160]
                        # Ensure resnet is on the correct device - already done in __init__
                        with torch.no_grad():  # Disable gradient calculation
                            face = face.to(self.device)
                            embedding = (
                                self.resnet(face.unsqueeze(0))
                                .detach()
                                .cpu()
                                .squeeze(0)
                                .numpy()
                            )

                        # Insert embedding directly into Qdrant
                        self.db.insert_embeddings(
                            [person_name],
                            np.array([embedding], dtype=np.float32),
                        )
                        total_faces_processed += 1
                        del (
                            embedding
                        )  # Explicitly delete embedding after use
                    else:
                        print(
                            f"ERROR: Aligned face {i} has unexpected shape or type ({face.shape if isinstance(face, torch.Tensor) else type(face)}). Cannot get embedding."
                        )

                # Explicitly delete aligned_faces after processing all faces
                if isinstance(aligned_faces, list):
                    for face in aligned_faces:
                        del face
                elif isinstance(aligned_faces, torch.Tensor):
                    del aligned_faces

            else:
                print(f"    No face detected or aligned in {person_name}")

        except Exception as e:
            print(f"Error processing {image_path}: {e}")
            # Explicitly delete img and aligned_faces even if an error occurred
            if img is not None:
                del img
            if aligned_faces is not None:
                if isinstance(aligned_faces, list):
                    for face in aligned_faces:
                        del face
                elif isinstance(aligned_faces, torch.Tensor):
                    del aligned_faces
            if prob is not None:
                del prob


        print(
            f"Finished processing all images. Detected and embedded {total_faces_processed} faces."
        )

        if total_faces_processed == 0:
            print("WARNING: No faces were detected in the entire training dataset!")
            # Even if no faces, attempt to retrieve from Qdrant (should be empty)
            print("Attempting to retrieve from Qdrant...")

        # Always retrieve all embeddings and names from Qdrant after processing (or if rebuilding was false)
        print("Retrieving all embeddings and names from Qdrant (AFTER CREATION/UPDATION OF DB)...")
        embeddings_for_clf, names_for_clf = self.db.get_all_embeddings()
        embeddings_for_clf = np.array(embeddings_for_clf, dtype=np.float32)

        print(f"Retrieved {len(embeddings_for_clf)} embeddings from Qdrant.")
        print(f"Corresponding names count: {len(names_for_clf)}")

        # Return embeddings and names retrieved from Qdrant
        return embeddings_for_clf, names_for_clf
    

    def train_classifier(self, retrain=False):
        # This function is responsible for training/loading the classifier (SVM)
        # and the local NN model (if use_qdrant is False).
        # It *always* gets the data (embeddings and names) from Qdrant via create_or_load_embeddings.

        needs_retrain = (
            retrain
            or not os.path.exists(self.classifier_file)
            or (not self.use_qdrant and not os.path.exists(self.nn_model_file))
        )

        if needs_retrain:
            print("Training new classifier and potentially NN model...")
            # create_or_load_embeddings will handle inserting into Qdrant if rebuild=True,
            # and will always return the full dataset from Qdrant.
            embeddings, names = self.create_or_load_embeddings()

            if embeddings is None or names is None or len(embeddings) == 0:
                print(
                    "ERROR: Failed to create or load embeddings from Qdrant, or no faces detected. Cannot train classifier!"
                )
                # Reset models and state if training data is missing
                self.clf = None
                self.le = None
                self.nn_model = None
                self.known_embeddings = None
                self.known_names = None
                return None, None, None, None, None

            # Ensure names match embeddings count
            if len(embeddings) != len(names):
                print(
                    f"ERROR: Mismatch between number of embeddings ({len(embeddings)}) and names ({len(names)}) retrieved from Qdrant! Cannot train classifier."
                )
                # The get_all_embeddings method in QdrantDB should ideally return matching lists.
                # If there's a mismatch, it indicates an issue with retrieval.
                self.clf = None
                self.le = None
                self.nn_model = None
                self.known_embeddings = None
                self.known_names = None
                return None, None, None, None, None

            le = LabelEncoder()
            try:
                labels = le.fit_transform(names)
            except ValueError as e:
                print(
                    f"ERROR during LabelEncoder fit: {e}. Likely no valid names provided or only one unique name."
                )
                # Reset models and state if LabelEncoder fails
                self.clf = None
                self.le = le  # Keep le if it was partially fitted? Or just reset
                self.nn_model = None
                self.known_embeddings = embeddings  # Keep data if load was successful
                self.known_names = names
                return None, None, None, embeddings, names

            # Handle cases where there's only one class (LabelEncoder needs at least two)
            if len(le.classes_) < 2:
                print(
                    "WARNING: Only one unique person detected. Cannot train classifier."
                )
                self.clf = None
                self.le = le  # Keep the encoder for potential future use
                self.nn_model = None
                self.known_embeddings = embeddings  # Keep data if load was successful
                self.known_names = names
                return None, le, None, embeddings, names

            # Train the SVM classifier
            clf = SVC(kernel="linear", probability=True)
            clf.fit(embeddings, labels)

            # Check training accuracy if possible (requires sklearn to be able to predict)
            try:
                y_pred = clf.predict(embeddings)
                print("Training predictions:", le.inverse_transform(y_pred))
                print(f"Training accuracy: {accuracy_score(labels, y_pred):.4f}")
            except Exception as e:
                print(f"WARNING: Could not calculate training accuracy: {e}")

            # Train the Nearest Neighbors model if not using Qdrant for search
            if not self.use_qdrant:
                print("Training Nearest Neighbors model...")
                nn_model = NearestNeighbors(n_neighbors=1, metric="euclidean")
                nn_model.fit(embeddings)
            else:
                nn_model = None

            # Save classifier and label encoder
            try:
                with open(self.classifier_file, "wb") as f:
                    pickle.dump(clf, f)
                with open(self.label_encoder_file, "wb") as f:
                    pickle.dump(le, f)
                if not self.use_qdrant and nn_model is not None:
                    with open(self.nn_model_file, "wb") as f:
                        pickle.dump(nn_model, f)
                print("Classifier and models saved successfully!")
            except Exception as e:
                print(f"WARNING: Failed to save trained models: {e}")

            print("Classifier trained successfully!")
            self.clf = clf
            self.le = le
            self.nn_model = nn_model
            self.known_embeddings = embeddings  # Store embeddings/names retrieved from Qdrant for prediction if not using Qdrant search
            self.known_names = names  # Store embeddings/names retrieved from Qdrant for prediction if not using Qdrant search
            return clf, le, nn_model, embeddings, names
        else:
            print("Loading existing classifier and models...")
            try:
                # Load classifier and label encoder from files
                with open(self.classifier_file, "rb") as f:
                    clf = pickle.load(f)
                with open(self.label_encoder_file, "rb") as f:
                    le = pickle.load(f)

                # Load NN model if not using Qdrant and file exists
                if not self.use_qdrant and os.path.exists(self.nn_model_file):
                    with open(self.nn_model_file, "rb") as f:
                        nn_model = pickle.load(f)
                else:
                    nn_model = None

                # Always load embeddings and names from Qdrant, even if classifier file exists
                print("Retrieving embeddings and names from Qdrant...")
                embeddings, names = self.db.get_all_embeddings()
                embeddings = np.array(embeddings, dtype=np.float32)

                if len(embeddings) == 0:
                    print(
                        "WARNING: No embeddings found in Qdrant despite classifier files existing."
                    )
                    # Decide how to handle this: treat as no model?
                    self.clf = None
                    self.le = None
                    self.nn_model = None
                    self.known_embeddings = None
                    self.known_names = None
                    return None, None, None, None, None

                if len(embeddings) != len(names):
                    print(
                        f"ERROR: Mismatch between number of embeddings ({len(embeddings)}) and names ({len(names)}) retrieved from Qdrant during loading!"
                    )
                    # Decide how to handle this: treat as no model?
                    self.clf = None
                    self.le = None
                    self.nn_model = None
                    self.known_embeddings = None
                    self.known_names = None
                    return None, None, None, None, None

                print("Existing classifier and embeddings loaded successfully!")
                self.clf = clf
                self.le = le
                self.nn_model = nn_model
                self.known_embeddings = embeddings
                self.known_names = names
                return clf, le, nn_model, embeddings, names

            except (FileNotFoundError, pickle.PickleError) as e:
                print(f"Error loading existing classifier or models: {e}")
                print("Retraining classifier...")
                # If loading fails, rebuild everything (which will get data from Qdrant again or create it)
                return self.train_classifier(retrain=True)
            except Exception as e:
                print(f"An unexpected error occurred during model loading: {e}")
                # Reset models and state on unexpected error
                self.clf = None
                self.le = None
                self.nn_model = None
                self.known_embeddings = None
                self.known_names = None
                return None, None, None, None, None

    def _qdrant_search(self, embedding_tensor: torch.Tensor):
        """Search the Qdrant vector store for nearest faces.
        Returns list of dicts: [{name, score, distance}] where distance is (1 - score) for cosine.
        """
        emb_np = embedding_tensor.detach().cpu().numpy().astype(np.float32)
        results = self.db.search_embeddings(emb_np.tolist(), top_k=self.qdrant_top_k)
        processed = []
        for r in results:
            name = r.payload.get("person_name", "Unknown")
            score = r.score  # cosine similarity (higher is closer)
            distance = 1 - score  # convert to a distance-like metric
            processed.append({"name": name, "score": score, "distance": distance})
        return processed

    @staticmethod
    def _safe_prob(prob_obj, idx: int = 0) -> float:
        """Robustly extract a float probability from various possible types returned by MTCNN.
        Handles: torch.Tensor, list/tuple, numpy.ndarray, scalar. Falls back to 0.0 on failure.
        """
        try:
            import numpy as _np
            import torch as _torch

            if isinstance(prob_obj, _torch.Tensor):
                if prob_obj.numel() == 1:
                    return float(prob_obj.item())
                return float(prob_obj.flatten()[idx].item())
            if isinstance(prob_obj, (list, tuple)):
                return float(prob_obj[idx])
            if isinstance(prob_obj, _np.ndarray):
                if prob_obj.size == 1:
                    return float(prob_obj.item())
                flat = prob_obj.reshape(-1)
                if idx < flat.size:
                    return float(flat[idx])
                return float(flat[0])
            # Fallback scalar conversion
            return float(prob_obj)
        except Exception:
            return 0.0

    def predict_face(
        self, embedding, distance_threshold=None, confidence_threshold=0.35, use_classifier=False
    ):
        """
        Predict face identity with unknown face detection

        Args:
            embedding: Face embedding tensor
            distance_threshold: Maximum distance to consider as known face (uses instance default if None)
            confidence_threshold: Minimum confidence for SVM prediction

        Returns:
            tuple: (predicted_name, confidence, distance)
        """
        if distance_threshold is None:
            distance_threshold = self.distance_threshold

        # Ensure models are loaded (SVM for confidence) if needed
        # This call to train_classifier will load or create embeddings from Qdrant
        # It populates self.clf, self.le, self.nn_model, self.known_embeddings, self.known_names
        # based on the loading/training outcome.
        if (
            self.clf is None
            or self.le is None
            or (
                not self.use_qdrant
                and (
                    self.nn_model is None
                    or self.known_embeddings is None
                    or self.known_names is None
                )
            )
        ):
            print(
                "Models or embeddings not fully loaded for prediction, attempting to load/train..."
            )
            self.train_classifier(
                retrain=False
            )  # This will load or train and populate self attributes

            # Check again after attempting to load/train
            if (
                self.clf is None
                or self.le is None
                or (
                    not self.use_qdrant
                    and (
                        self.nn_model is None
                        or self.known_embeddings is None
                        or self.known_names is None
                    )
                )
            ):
                print(
                    "ERROR: Required models or data for prediction are still not available after attempting to load/train."
                )
                return (
                    "Unknown",
                    0.0,
                    float("inf"),
                )  # Cannot proceed with prediction without models/data

        embedding_np = embedding.cpu().numpy().reshape(1, -1)

        if self.use_qdrant:
            # Use Qdrant for searching
            search_results = self._qdrant_search(embedding)
            print("VECTOR DB SEARCH RESULT FOR TEST IMAGE : ", search_results)
            if not search_results:
                return "Unknown", 0.0, float("inf")
            best = min(
                search_results, key=lambda x: x["distance"]
            )  # since distance = 1 - score
            nearest_name = best["name"]
            min_distance = best["distance"]
            conf = best["score"]
            print(f"Best match from Qdrant: {nearest_name} (distance: {min_distance:.4f})")
            return nearest_name, conf, min_distance
        else:
            # Local fallback using trained nn_model and in-memory embeddings
            # Check if NN model and data are indeed loaded after train_classifier call
            if (
                self.nn_model is None
                or self.known_embeddings is None
                or self.known_names is None
            ):
                print(
                    "ERROR: Local models or embeddings not available for prediction even after train_classifier."
                )
                return "Unknown", 0.0, float("inf")

            try:
                # Use the embedding_np from the test face for searching against known_embeddings
                distances, indices = self.nn_model.kneighbors(embedding_np)
                min_distance = distances[0][0]
                nearest_idx = indices[0][0]
                nearest_name = self.known_names[nearest_idx]
            except Exception as e:
                print(f"ERROR during local NN search: {e}")
                return "Unknown", 0.0, float("inf")

        # Distance gate
        # Use the appropriate threshold based on whether Qdrant is used
        effective_distance_threshold = (
            0.35 if self.use_qdrant else self.distance_threshold
        )
        if min_distance > effective_distance_threshold:
            return "Unknown", 0.0, min_distance

        # Optional SVM probability (only if classifier trained and loaded)
        # Check if the classifier is actually loaded and usable (more than one class)
        # if self.clf is not None and self.le is not None and len(self.le.classes_) > 1 or use_classifier:
        #     try:
        #         svm_probs = self.clf.predict_proba(embedding_np)[0]
        #         svm_pred = self.clf.predict(embedding_np)[0]
        #         max_confidence = float(np.max(svm_probs))
        #         # Ensure le.inverse_transform can handle the predicted index
        #         if svm_pred < len(self.le.classes_):
        #             predicted_name = self.le.inverse_transform([svm_pred])[0]
        #             print(
        #                 f"    SVM prediction: {predicted_name} (confidence: {max_confidence:.4f}), Qdrant top: {nearest_name} (distance: {min_distance:.4f})"
        #             )
        #             # Reconcile predictions
        #             if predicted_name != nearest_name:
        #                 # Prefer agreement; if disagreement and SVM low confidence treat as unknown
        #                 if max_confidence < confidence_threshold:
        #                     return "Unknown", max_confidence, min_distance
        #                 # If SVM is very confident (>0.8) trust SVM label
        #                 if max_confidence >= 0.8:
        #                     return predicted_name, max_confidence, min_distance
        #                 # Else use nearest neighbor label
        #                 return nearest_name, max_confidence, min_distance
        #             else:
        #                 if max_confidence < confidence_threshold:
        #                     return "Unknown", max_confidence, min_distance
        #                 return predicted_name, max_confidence, min_distance
        #         else:
        #             print(
        #                 f"WARNING: SVM predicted index {svm_pred} out of bounds for LabelEncoder classes."
        #             )
        #             # Fallback to distance-based prediction if SVM prediction is invalid
        #             pseudo_conf = max(
        #                 0.0, 1 - min_distance / max(effective_distance_threshold, 1e-6)
        #             )
        #             return nearest_name, pseudo_conf, min_distance
        #     except Exception as e:
        #         print(
        #             f"ERROR during SVM prediction: {e}. Falling back to distance-based prediction."
        #         )
        #         # Fallback to distance-based prediction if SVM fails
        #         pseudo_conf = max(
        #             0.0, 1 - min_distance / max(effective_distance_threshold, 1e-6)
        #         )
        #         return nearest_name, pseudo_conf, min_distance

        # else:
        #     # No SVM available or only one class; rely on vector search/NN distance only assigning pseudo-confidence
        #     if self.clf is None:
        #         print("SVM classifier is not available, relying on distance only.")
        #     elif self.le is None:
        #         print("LabelEncoder is not available, relying on distance only.")
        #     elif len(self.le.classes_) <= 1:
        #         print("Only one class available for SVM, relying on distance only.")

            # pseudo_conf = max(
            #     0.0, 1 - min_distance / max(effective_distance_threshold, 1e-6)
            # )
        # return nearest_name, conf, min_distance  # Fallback (should not reach here)

    def get_embedding(self, face_tensor):
        """
        Get face embedding from a face tensor

        Args:
            face_tensor: torch.Tensor of shape [3, 160, 160], cropped/aligned face from MTCNN
        Returns:
            embedding: torch.Tensor shape [512] (face embedding)
        """
        # Ensure resnet is on the correct device - already done in __init__
        # face_tensor is already on the correct device if it came from MTCNN on that device

        with torch.no_grad():  # Disable gradient calculation for inference
            # Input to resnet should be [batch_size, channels, height, width] -> [1, 3, 160, 160]
            # face_tensor is [3, 160, 160], so unsqueeze(0) is correct to add batch dimension.
            embedding = self.resnet(face_tensor.unsqueeze(0)).detach().squeeze(0)

        # Move tensor back to CPU before returning
        return embedding.cpu()

    def detect_crop_embed(self, image_path, output_dir=None):
        """
        Detect faces in an image, crop them, and get embeddings

        Args:
            image_path: Path to the image file
            output_dir: Directory to save cropped faces (uses instance temp_dir if None)

        Returns:
            dict: Dictionary mapping face file paths to embeddings
        """
        if output_dir is None:
            output_dir = self.temp_dir

        os.makedirs(output_dir, exist_ok=True)
        img = None  # Initialize img

        try:
            img = Image.open(image_path).convert("RGB")
        except FileNotFoundError:
            print(f"Error: Image file not found at {image_path}")
            return {}
        except Exception as e:
            print(f"Error opening image {image_path}: {e}")
            return {}

        # Detect and align faces using the main call
        # Ensure mtcnn is on the correct device - already done in __init__
        aligned_faces, probs = self.mtcnn(img, return_prob=True)

        if aligned_faces is None or len(aligned_faces) == 0:
            print("No faces detected.")
            del img  # Delete image if no faces are found
            if probs is not None:
                del probs
            return {}

        results = {}
        # Ensure aligned_faces is iterable (can be a list or a tensor batch)
        if isinstance(aligned_faces, torch.Tensor) and aligned_faces.ndim == 4:
            # If it's a batch tensor, iterate over the batch dimension
            face_iterator = [aligned_faces[i] for i in range(aligned_faces.shape[0])]
        elif isinstance(aligned_faces, list):
            # If it's a list of tensors
            face_iterator = aligned_faces
        else:
            print(
                f"WARNING: Unexpected type for aligned_faces: {type(aligned_faces)}. Cannot process faces."
            )
            del img
            if probs is not None:
                del probs
            if aligned_faces is not None:
                del aligned_faces
            return {}

        for idx, face_tensor in enumerate(face_iterator):
            fname = os.path.join(output_dir, f"face_{idx}.jpg")
            # Ensure face_tensor is a tensor before getting embedding
            if (
                isinstance(face_tensor, torch.Tensor)
                and face_tensor.ndim == 3
                and face_tensor.shape[0] == 3
            ):  # Ensure [3, 160, 160]
                try:
                    # Ensure face_tensor is on the same device as resnet
                    face_tensor = face_tensor.to(self.device)
                    embed = self.get_embedding(face_tensor)
                    print(f"Detected face {idx}, embedding shape: {embed.shape}")
                    results[fname] = embed
                    # Embedding is a CPU tensor returned by get_embedding, no need for explicit del here
                    # It will be managed by the 'results' dictionary and deleted later.
                except Exception as e:
                    print(f"Error getting embedding for face {idx}: {e}")
                    # Continue to the next face
            else:
                print(
                    f"WARNING: Aligned face {idx} has unexpected shape or type ({face_tensor.shape if isinstance(face_tensor, torch.Tensor) else type(face_tensor)}). Skipping embedding."
                )
                # Attempt to delete the non-tensor object
                del face_tensor

        print(f"Total faces detected and embedded: {len(results)}")
        del img  # Delete image after processing all faces
        if probs is not None:
            del probs
        # Depending on how mtcnn stores aligned_faces, consider deleting them
        if isinstance(aligned_faces, list):
            for face in aligned_faces:
                # If face was already deleted in the loop, this might cause an error.
                # It's safer to rely on GC after the loop finishes.
                pass
        elif isinstance(aligned_faces, torch.Tensor):
            del aligned_faces  # Delete the tensor if it's one big tensor

        return results

    def recognize_faces(self, image_path, retrain=False):
        """
        Recognize faces in an image and return annotated image

        Args:
            image_path: Path to the image file
            rebuild_index: Whether to rebuild the model index

        Returns:
            numpy.ndarray: Image with bounding boxes and labels, or None if no faces found
        """
        # Detect and embed faces in the image
        # This will store embeddings in a dictionary, potentially consuming memory for the test image embeddings.
        embeddings = self.detect_crop_embed(image_path)

        if not embeddings:
            print("No faces detected in the image to recognize.")
            return None

        # Ensure classifier is trained/loaded (this will trigger embedding creation/loading if needed)
        # The embeddings and names loaded here are from the training dataset (from Qdrant)
        # This call populates self.clf, self.le, self.nn_model, self.known_embeddings, self.known_names
        clf, le, nn_model, known_embeddings, known_names = self.train_classifier(
            retrain=retrain
        )

        # Check if models loaded successfully, especially if not using Qdrant search
        # We need clf and le for SVM prediction, and either Qdrant or nn_model/known_embeddings/known_names for nearest neighbor search.
        if self.clf is None or self.le is None:
            print(
                "WARNING: Classifier (SVM) is not loaded. Relying solely on distance search."
            )
            # We can still proceed if we have a distance search method (Qdrant or local NN)
            if self.use_qdrant:
                if not self.db.db_exists():
                    print("ERROR: Qdrant not available for search.")
                    # Clean up embeddings from detect_crop_embed before returning
                    for embed_tensor in embeddings.values():
                        del embed_tensor
                    del embeddings
                    return None
            else:
                # If not using Qdrant, check if local NN is available
                if (
                    self.nn_model is None
                    or self.known_embeddings is None
                    or self.known_names is None
                ):
                    print(
                        "ERROR: Local Nearest Neighbors model or data not available for search."
                    )
                    # Clean up embeddings from detect_crop_embed before returning
                    for embed_tensor in embeddings.values():
                        del embed_tensor
                    del embeddings
                    return None

        print("\n" + "=" * 60)
        print("FACE RECOGNITION RESULTS")
        print("=" * 60)

        person_dist = defaultdict(lambda: defaultdict(list))

        # Use list() to iterate over a copy of keys as items might be deleted
        for fname in list(embeddings.keys()):
            embed = embeddings[fname]  # Get the embedding tensor

            # Predict with unknown detection
            predicted_name, confidence, distance = self.predict_face(
                embed,
                # Use the appropriate threshold based on whether Qdrant is used
                distance_threshold=0.35 if self.use_qdrant else self.distance_threshold,
                confidence_threshold=0.3,
            )

            # Color coding for results
            if predicted_name == "Unknown":
                print(f"  -> Status: UNKNOWN FACE ❓")
                print(f"RESULT: Unknown (distance: {distance:.4f}) for face in {fname}")
            else:
                if confidence > 0.8:
                    print("  -> Status: HIGH CONFIDENCE ✅")
                elif confidence > 0.6:
                    print("  -> Status: MEDIUM CONFIDENCE ⚠️")
                else:
                    print("  -> Status: LOW CONFIDENCE ❓")

                print(
                    f"RESULT: {predicted_name} (confidence: {confidence:.4f}, distance: {distance:.4f}) for face in {fname}"
                )
                person_dist[predicted_name][fname].append(distance)

            # Explicitly delete the embedding for the current test face after prediction
            del embeddings[fname]  # Remove from dictionary and delete
            del embed  # Delete the reference

        # Ensure the embeddings dictionary itself is empty or deleted
        del embeddings

        print("FINAL VERDICT:")
        img_bgr = None  # Initialize img_bgr before the conditional block
        if person_dist:
            # Find the minimum distance for each person and corresponding file
            best_matches = {}
            final_threshold = (
                0.35 if self.use_qdrant else self.distance_threshold
            )  # Use the appropriate threshold
            for person_name, file_distances in person_dist.items():
                min_distance = float("inf")
                best_file = None
                for file_path, distances in file_distances.items():
                    for distance in distances:
                        if distance < min_distance:
                            min_distance = distance
                            best_file = file_path
                # Only consider matches below the final threshold
                if min_distance < final_threshold:
                    best_matches[person_name] = {
                        "file": best_file,
                        "distance": min_distance,
                    }
                    print(
                        f"{person_name}: Best match in {best_file} (distance: {min_distance:.4f})"
                    )
                else:
                    print(
                        f"Skipping {person_name}: Best match in {best_file} (distance: {min_distance:.4f} >= {final_threshold})"
                    )

            # Draw bounding boxes on the original image for best matches only
            img_bgr = cv2.imread(image_path)  # img_bgr is assigned here
            if img_bgr is None:
                print(f"Error: Could not read image file at {image_path}")
                # Even if img_bgr is None, we need to clean up other potential objects before returning
                img_pil = None
                try:
                    img_pil = Image.open(image_path).convert(
                        "RGB"
                    )  # Try opening as PIL for cleanup
                except:
                    pass  # Ignore errors during cleanup attempt

                if img_pil is not None:
                    del img_pil
                # No need to detect again to get boxes/probs for cleanup here

                return None  # Return None if image cannot be read

            # Detect faces again to get bounding box coordinates using the main call
            img_pil = Image.open(image_path).convert("RGB")
            # Ensure mtcnn is on the correct device - already done in __init__
            # Use detect which returns boxes and probabilities
            boxes, probs = self.mtcnn.detect(
                img_pil, landmarks=False
            )  # detect returns boxes, probs and landmarks (optional)

            if boxes is not None:
                for idx, box in enumerate(boxes):
                    # Check if this face index corresponds to a face that was a best match
                    # We need to reconstruct the temporary filename used during detect_crop_embed
                    temp_face_file = os.path.join(self.temp_dir, f"face_{idx}.jpg")

                    is_best_match = False
                    for person_name, match_info in best_matches.items():
                        if (
                            match_info["file"] == temp_face_file
                        ):  # Check the temporary file path
                            # We already filtered by distance when creating best_matches,
                            # so we just need to draw the box if its corresponding file is in best_matches
                            x1, y1, x2, y2 = map(int, box)
                            cv2.rectangle(img_bgr, (x1, y1), (x2, y2), (0, 255, 0), 2)
                            # Add label
                            label = f"{person_name} ({match_info['distance']:.3f})"
                            cv2.putText(
                                img_bgr,
                                label,
                                (x1, y1 - 10),
                                cv2.FONT_HERSHEY_SIMPLEX,
                                0.7,
                                (0, 255, 0),
                                1,
                            )
                            print(
                                f"Drew bounding box for {person_name} (distance: {match_info['distance']:.4f}) based on temp file {temp_face_file}"
                            )
                            is_best_match = True
                            break  # Found a match for this box

                        if not is_best_match:
                            # Optionally draw a box for unknown or low-confidence faces
                            # For now, only draw for identified faces above threshold
                            pass

                if boxes is not None:
                    del boxes
                if probs is not None:
                    del probs  # probs might be None if detect was called without return_prob (but we added it back)

            # Save the result
            output_path = os.path.join(self.output_dir, "output_with_boxes.jpg")
            cv2.imwrite(output_path, img_bgr)
            print(f"Result saved as: {output_path}")

            # Clean up test image data and related variables
            # if img_bgr is not None: del img_bgr
            if img_pil is not None:
                del img_pil
            # No need to delete aligned_faces_for_drawing here as we used detect for boxes

            return img_bgr
        else:
            print("No persons detected with sufficient confidence.")
            # Clean up test image data and related variables
            # Read image just to get objects for potential deletion if they exist
            img_bgr_temp = cv2.imread(image_path)
            if img_bgr_temp is not None:
                del img_bgr_temp

            img_pil_temp = None
            try:
                img_pil_temp = Image.open(image_path).convert("RGB")
                if img_pil_temp is not None:
                    del img_pil_temp
                # Need to detect again to get boxes/probs to delete them if they were created
                self.mtcnn.to(self.device)
                boxes, probs = self.mtcnn.detect(img_pil_temp, return_prob=True)
                if boxes is not None:
                    del boxes
                if probs is not None:
                    del probs

            except Exception as e:
                print(f"Error during cleanup after no persons detected: {e}")

            return None

    def reset_models(self):
        """Reset all trained models and embeddings"""
        files_to_remove = [
            self.classifier_file,
            self.label_encoder_file,
            self.nn_model_file,  # Only used if not using Qdrant
        ]

        for file_path in files_to_remove:
            if os.path.exists(file_path):
                os.remove(file_path)
                print(f"Removed: {file_path}")

        # Reset instance variables
        self.clf = None
        self.le = None
        self.nn_model = None
        self.known_embeddings = None
        self.known_names = None

        # Also delete vectors from Qdrant
        if self.db.db_exists():
            self.db.delete_all_vectors()

        print("Models and Qdrant vectors reset successfully!")

    def get_model_info(self):
        """Get information about the current model state"""
        # Attempt to load classifier/embeddings first
        try:
            # This call to train_classifier will load or create embeddings from Qdrant
            # It populates self.clf, self.le, self.nn_model, self.known_embeddings, self.known_names
            self.train_classifier(
                retrain=False
            )  # This will load or train and populate self attributes
        except Exception as e:
            print(f"Error during model info loading: {e}")
            return {"status": "error", "message": f"Error loading model: {e}"}

        # Check if necessary attributes are populated after train_classifier call
        # We need known_names to report info like total faces and unique persons.
        if self.known_names is not None:
            unique_names = list(set(self.known_names))
            name_counts = {}
            for name in self.known_names:
                name_counts[name] = name_counts.get(name, 0) + 1

            return {
                "status": "model_loaded",
                "total_faces": len(self.known_names),
                "unique_persons": len(unique_names),
                "known_persons": unique_names,
                "faces_per_person": name_counts,
                "distance_threshold": self.distance_threshold,
                "dataset_path": self.dataset_path,
                "use_qdrant": self.use_qdrant,
            }
        else:
            # Check if the collection exists but no names were loaded (e.g., training failed, but Qdrant has data)
            if self.db.db_exists():
                # Try to get the count from Qdrant directly if names are not loaded
                try:
                    count_result = self.db.client.count(
                        collection_name=self.index_name, exact=True
                    )
                    total_faces_in_qdrant = count_result.count if count_result else 0
                    if total_faces_in_qdrant > 0:
                        return {
                            "status": "embeddings_in_qdrant_only",
                            "message": "Embeddings exist in Qdrant, but classifier/names not fully loaded. Run train_classifier(retrain=True) to rebuild.",
                            "total_faces_in_qdrant": total_faces_in_qdrant,
                            "distance_threshold": self.distance_threshold,
                            "dataset_path": self.dataset_path,
                            "use_qdrant": self.use_qdrant,
                        }
                except Exception as e:
                    print(f"Error getting Qdrant count: {e}")
                    pass  # Continue to the no_model state if Qdrant count fails

            return {
                "status": "no_model",
                "message": "No trained model or embeddings loaded. Run train_classifier(retrain=True) to build the model.",
            }


# Create a default instance for backward compatibility
_default_system = None


def get_default_system():
    """Get or create the default face recognition system"""
    global _default_system
    if _default_system is None:
        _default_system = FaceRecognitionSystem()
    return _default_system


# Backward compatibility functions
def train_classifier(retrain=False):
    """Backward compatibility function"""
    return get_default_system().train_classifier(retrain=retrain)


def recognize_faces(image_path, rebuild_index=False):
    """Backward compatibility function"""
    return get_default_system().recognize_faces(image_path, rebuild_index=rebuild_index)
