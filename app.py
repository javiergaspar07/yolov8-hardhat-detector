"""
==========================================
FastAPI service for YOLOv8 Hard Hat Detection
==========================================
"""
from fastapi import FastAPI, UploadFile, File, HTTPException
from contextlib import asynccontextmanager
import uvicorn
import cv2
import numpy as np
from ultralytics import YOLO


# Creamos un diccionario global para almacenar nuestro modelo
ml_models = {}

# 1. Definimos el ciclo de vida de la aplicación
@asynccontextmanager
async def lifespan(app: FastAPI):
    # --- Lógica de INICIO (Startup) ---
    MODEL_PATH = 'runs/detect/PPE_Project/hardhat_model/weights/best.pt'
    try:
        # Cargamos el modelo en el diccionario global
        ml_models["yolo_hardhat"] = YOLO(MODEL_PATH)
        print("✅ Custom YOLOv8 model loaded successfully into memory (Strictly Once).")
    except Exception as e:
        print(f"❌ Error loading model: {e}")
        
    yield # Aquí es donde la aplicación web corre y atiende peticiones
    
    # --- Lógica de APAGADO (Shutdown) ---
    # Limpiamos la memoria al cerrar el servidor
    ml_models.clear()
    print("🧹 Model unloaded. Memory freed.")

# 2. Inicializamos FastAPI pasándole el ciclo de vida
app = FastAPI(
    title="PPE Detection API",
    description="API for detecting hard hats in industrial environments using YOLOv8",
    version="1.0.0",
    lifespan=lifespan
)

# 3. Definimos el endpoint de predicción
@app.post("/detect/")
async def detect_ppe(file: UploadFile = File(...)):
    if not file.content_type.startswith("image/"):
        raise HTTPException(status_code=400, detail="File provided is not an image.")

    try:
        image_bytes = await file.read()
        nparr = np.frombuffer(image_bytes, np.uint8)
        img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)

        if img is None:
            raise HTTPException(status_code=400, detail="Invalid image format.")

        # Consumimos el modelo desde nuestro diccionario global seguro
        model = ml_models["yolo_hardhat"]
        results = model.predict(source=img, conf=0.5, save=False)

        detections = []
        for box in results[0].boxes:
            x1, y1, x2, y2 = box.xyxy[0].tolist()
            conf = float(box.conf[0])
            class_id = int(box.cls[0])
            class_name = model.names[class_id]

            detections.append({
                "class": class_name,
                "confidence": round(conf, 4),
                "bounding_box": {
                    "x1": round(x1, 2),
                    "y1": round(y1, 2),
                    "x2": round(x2, 2),
                    "y2": round(y2, 2)
                }
            })

        return {
            "filename": file.filename,
            "total_detections": len(detections),
            "results": detections
        }

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

if __name__ == "__main__":
    uvicorn.run("app:app", host="0.0.0.0", port=8000, reload=True)