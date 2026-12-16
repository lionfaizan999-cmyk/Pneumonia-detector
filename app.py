import streamlit as st
import torch
from PIL import Image
from torch import nn
from torchvision import models, transforms as T

@st.cache_resource
def load_model():
    m = models.resnet18()
    m.fc = nn.Linear(m.fc.in_features, 2)
    m.load_state_dict(torch.load("model.pth", map_location="cpu"))
    return m.eval()

tf = T.Compose([T.Resize((224, 224)), T.ToTensor(),
                T.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])])

st.title("Pneumonia Detection from Chest X-Rays")
st.warning("Student project. Not for medical diagnosis.")
file = st.file_uploader("Upload a chest X-ray", type=["jpg", "jpeg", "png"])
if file:
    img = Image.open(file).convert("RGB")
    st.image(img, width=350)
    with torch.no_grad():
        prob = load_model()(tf(img).unsqueeze(0)).softmax(1)[0]
    label = ["Normal", "Pneumonia"][int(prob.argmax())]
    st.subheader(f"Prediction: {label}")
    st.write(f"Model score: {prob.max().item():.1%}")
