import kagglehub

# Download latest version
path = kagglehub.dataset_download("cybersimar08/face-recognition-dataset")

print("Path to dataset files:", path)