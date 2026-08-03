import os
import shutil
import uuid
from typing import List

from fastapi import FastAPI, File, UploadFile, Form
from fastapi.middleware.cors import CORSMiddleware
from deepface import DeepFace

app = FastAPI()

# Permite que la app de Expo (desde cualquier IP local) pueda llamar al servidor
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

DATASET_DIR = "dataset"
TEMP_DIR = "temp_uploads"
os.makedirs(DATASET_DIR, exist_ok=True)
os.makedirs(TEMP_DIR, exist_ok=True)


@app.post("/upload-dataset/")
async def upload_dataset(user_name: str = Form(...), files: List[UploadFile] = File(...)):
    """Recibe las 30 fotos de registro y las guarda en dataset/<user_name>/"""
    user_dir = os.path.join(DATASET_DIR, user_name)
    os.makedirs(user_dir, exist_ok=True)

    saved = 0
    for file in files:
        file_path = os.path.join(user_dir, file.filename)
        with open(file_path, "wb") as f:
            shutil.copyfileobj(file.file, f)
        saved += 1

    return {"message": f"Se guardaron {saved} fotos para {user_name}."}


@app.post("/verify-face/")
async def verify_face(file: UploadFile = File(...)):
    """Recibe 1 foto de login y la compara contra el dataset registrado."""
    temp_path = os.path.join(TEMP_DIR, f"{uuid.uuid4()}.jpg")
    with open(temp_path, "wb") as f:
        shutil.copyfileobj(file.file, f)

    try:
        results = DeepFace.find(
            img_path=temp_path,
            db_path=DATASET_DIR,
            enforce_detection=False,
            silent=True,
        )
    except Exception as e:
        os.remove(temp_path)
        return {"success": False, "message": f"Error al procesar la imagen: {e}"}

    os.remove(temp_path)

    if len(results) == 0 or results[0].empty:
        return {"success": False, "message": "Rostro no reconocido."}

    best_match = results[0].iloc[0]
    matched_path = best_match["identity"]
    user_name = matched_path.replace("\\", "/").split("/")[-2]  # dataset/<user_name>/foto.jpg

    return {
        "success": True,
        "user_name": user_name,
        "message": "Rostro reconocido",
    }


@app.get("/")
def health_check():
    return {"status": "Servidor funcionando correctamente"}