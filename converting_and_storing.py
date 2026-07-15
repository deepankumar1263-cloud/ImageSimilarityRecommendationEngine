import torch
import torchvision.transforms as transforms
import torch.nn.functional as F
from PIL import Image
from ImgEmbeddingModel import get_resnet50_embedder
import numpy as np
from pathlib import Path
import faiss
import joblib

device = "cuda" if torch.cuda.is_available() else "cpu"

def extract_embedding(model,img):
    preprocess = transforms.Compose([
        transforms.Resize(256),
        transforms.CenterCrop(224),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])

    img_t = preprocess(img).unsqueeze(0).to(device)
                
    with torch.no_grad():
        embedding = model(img_t)
        norm_embeddings = F.normalize(embedding, p=2, dim=1)
    
    norm_embeddings=norm_embeddings.flatten().cpu().numpy()
    return(norm_embeddings)

def process_all_images(root_folder):
    model = get_resnet50_embedder().to(device)
    
    all_embeddings = []
    image_paths = []

    # Supported image extensions
    extensions = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

    # Use rglob (recursive glob) to find all files in subfolders
    print(f"Scanning subfolders in: {root_folder}")
    path_list = list(Path(root_folder).rglob("*"))
    
    for path in path_list:
        if path.suffix.lower() in extensions:
            try:
                # Load image
                img = Image.open(path).convert('RGB')
                vector=extract_embedding(model,img)
                all_embeddings.append(vector)
                image_paths.append(str(path)) # Save full path to identify image later
                
                if len(image_paths) % 10 == 0:
                    print(f"Processed {len(image_paths)} images...")

            except Exception as e:
                print(f"Skipping {path} due to error: {e}")

    return np.array(all_embeddings).astype('float32'), image_paths


def my_function():
    root_dir = "images"
    embeddings, paths = process_all_images(root_dir)
    print(f"Total embeddings created: {embeddings.shape}")

    # Storing embeddings in vectorDB
    neighbours=16
    dimension=embeddings.shape[1]
    index=faiss.IndexHNSWFlat(dimension,neighbours)
    index.add(embeddings)
    faiss.write_index(index,"index.faiss")

    # storing the paths and labels
    mapping_dict=dict()
    for i in range(len(embeddings)):
        mapping_dict[i]=paths[i]
    joblib.dump(mapping_dict,"paths.joblib")

if __name__=="__main__":
    my_function()