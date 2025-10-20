import torch
import torch.nn as nn
from fastapi import FastAPI, UploadFile, File, HTTPException
from PIL import Image
from torchvision import transforms
import io

from helper_lib.model import get_model

app = FastAPI(title="CIFAR-10 Image Classifier")

if torch.backends.mps.is_available():
    DEVICE = 'mps'
elif torch.cuda.is_available():
    DEVICE = 'cuda'
else:
    DEVICE = 'cpu'

print(f"Using device: {DEVICE}")

MODEL_PATH = "assignment_cnn_cifar10.pth"

try:
    model = get_model("AssignmentCNN")
    model.load_state_dict(torch.load(MODEL_PATH, map_location=DEVICE))
    model.to(DEVICE)
    model.eval() 
except FileNotFoundError:
    raise RuntimeError(f"Model file not found at {MODEL_PATH}. Please run train.py first.")

cifar10_classes = [
    'airplane', 'automobile', 'bird', 'cat', 'deer',
    'dog', 'frog', 'horse', 'ship', 'truck'
]

# This transform pipeline must match the one used during training
transform = transforms.Compose([
    transforms.Resize((64, 64)),
    transforms.ToTensor(),
    transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))
])

# API Endpoints
@app.get("/")
def read_root():
    return {"message": "Welcome to the CIFAR-10 Image Classification API"}

@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    if not file.content_type.startswith('image/'):
        raise HTTPException(status_code=400, detail="File provided is not an image.")

    contents = await file.read()
    image = Image.open(io.BytesIO(contents)).convert("RGB")

    image_tensor = transform(image).unsqueeze(0).to(DEVICE)

    with torch.no_grad():
        outputs = model(image_tensor)
        _, predicted_idx = torch.max(outputs, 1)
        predicted_class = cifar10_classes[predicted_idx.item()]

    return {"filename": file.filename, "predicted_class": predicted_class}