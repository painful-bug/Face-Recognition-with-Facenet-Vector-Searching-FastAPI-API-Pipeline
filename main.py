from final_fr import FaceRecognitionSystem
from PIL import Image

test_image_path = "images/irrfan_amitabh_test.jpg"
print(f"Using test image: {test_image_path}")

# Initialize the system and run recognition with rebuild_index=True
# This will trigger create_or_load_embeddings (rebuilds Qdrant and uploads image by image)
# and then train_classifier (retrieves from Qdrant and trains SVM/NN).
# Finally, it performs face recognition on the test image using the trained model and Qdrant/NN.
face_system = FaceRecognitionSystem(use_qdrant=True) # Ensure use_qdrant is True
face_system.update_index("Irrfan Khan", "Faces/Irrfan Khan/irrfan_khan.jpg")
recognized_image = face_system.recognize_faces(test_image_path, retrain=True) # Changed back to False to avoid rebuilding every time
if recognized_image is not None:
    print("Face recognition process completed. Recognized image generated.")
    # Optionally display the recognized image
    # Load the image
    Image.open("output/output_with_boxes.jpg").show()

# else:
#     print("Face recognition process completed, but no faces were recognized or an error occurred.")