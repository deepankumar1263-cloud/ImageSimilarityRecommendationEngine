import streamlit as st
import joblib
import faiss
import torch
from ImgEmbeddingModel import get_resnet50_embedder
from converting_and_storing import extract_embedding
from PIL import Image
from pathlib import Path

device = "cuda" if torch.cuda.is_available() else "cpu"
model=get_resnet50_embedder().to(device)

index=faiss.read_index("index.faiss")
my_dict=joblib.load("paths.joblib")

# App
st.markdown("<h1>Image Based Recommendation System 🧑‍💻</h1>",unsafe_allow_html=True)
st.set_page_config(layout="wide")
st.sidebar.header("Menu")
st.sidebar.caption("The supported file formats are .jpg, .jpeg, .png, .bmp, .webp.")
image=st.sidebar.file_uploader("Please upload your image here for similarity search ⏬",accept_multiple_files=False)

st.markdown(
    """
    <style>
        [data-testid="stBaseButton-headerNoPadding"]{
            display: none;
        }
        body{
            font-family:Georgia,Sans;
        }
        .st-emotion-cache-6px8kg{
        color:#fefae0;
        background-color:#dda15e;
        }
        .stSidebar{
        color:#606c38;
        background-color:#fefae0;
        }
        [data-testid="stHeader"]{
        background-color:#283618;
        }
    </style>
    """,unsafe_allow_html=True)
extensions = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

if image is not None:
    if Path(image.name).suffix.lower() in extensions:
        image = Image.open(image).convert('RGB')
        st.sidebar.image(image)
        st.sidebar.success("The file uploaded successfully!")
        vector=extract_embedding(model,image).astype('float32')
        # similarity search
        _,indices=index.search(vector.reshape(1,-1),9)
        indices=indices[0]

        left,middle,right=st.columns(3)
        index=1
        for i in indices:
            path=my_dict[i]
            image=Image.open(path).convert('RGB')
            if index==1:
                left.image(image,width=250)
            elif index==2:
                middle.image(image,width=250)
            elif index==3:
                right.image(image,width=250)
                index=0
            index+=1

    else:
        st.sidebar.error("Please upload the image in supported file formats prescribed above.")