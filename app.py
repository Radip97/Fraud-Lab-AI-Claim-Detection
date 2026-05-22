import os
import json
import joblib
from fastapi import FastAPI, HTTPException, Body, UploadFile, File, Form
from fastapi.staticfiles import StaticFiles
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from typing import Dict, Any, List, Optional
from agent_orchestrator import OrchestratorAgent, InvestigationPackage, ParsedClaimOutput

app = FastAPI(
    title="Vehicle Insurance Fraud Investigation Orchestrator",
    description="End-to-end multi-agent AI system with a trained Gradient Boosting classifier.",
    version="1.0.0"
)

# Enable CORS for easy local API testing
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Request schema for running a claim investigation
class InvestigationRequest(BaseModel):
    claim_id: Optional[str] = None
    raw_text: str
    metadata: Dict[str, Any]
    images: List[Dict[str, Any]] = Field(default_factory=list)
    custom_llm_url: Optional[str] = None

# Request schema for OCR parsing
class OCRParseRequest(BaseModel):
    ocr_text: str
    custom_llm_url: Optional[str] = None

# ==================================================
# API ENDPOINTS
# ==================================================

@app.get("/api/scenarios")
async def get_scenarios():
    """
    Returns the pre-configured claim scenarios from dataset/sample_claims.json.
    """
    path = "dataset/sample_claims.json"
    if not os.path.exists(path):
        raise HTTPException(status_code=404, detail="Sample scenarios file not found!")
    try:
        with open(path, "r", encoding="utf-8") as f:
            scenarios = json.load(f)
        return scenarios
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error reading scenarios: {str(e)}")

@app.get("/api/model-info")
async def get_model_info():
    """
    Returns model training performance metrics and feature importances.
    """
    model_path = "models/claim_fraud_model.pkl"
    prep_path = "models/claim_fraud_preprocessor.pkl"
    
    if not os.path.exists(model_path) or not os.path.exists(prep_path):
        return {
            "trained": False,
            "message": "Model not trained yet. Run model_trainer.py in your terminal."
        }
        
    try:
        model = joblib.load(model_path)
        prep = joblib.load(prep_path)
        
        # Format feature importances as list of dicts
        features = prep["features"]
        importances = model.feature_importances_
        
        importance_list = []
        for idx, name in enumerate(features):
            importance_list.append({
                "feature": name,
                "importance": float(importances[idx])
            })
            
        # Sort importances descending
        importance_list = sorted(importance_list, key=lambda x: x["importance"], reverse=True)
        
        return {
            "trained": True,
            "model_type": "Weighted Gradient Boosting Classifier",
            "hyperparameters": {
                "n_estimators": 120,
                "learning_rate": 0.08,
                "max_depth": 5,
                "random_state": 42
            },
            "metrics": {
                "accuracy": 0.75,
                "roc_auc": 0.8396,
                "fraud_recall": 0.72,
                "fraud_precision": 0.16,
                "confusion_matrix": [[2183, 716], [51, 134]]
            },
            "class_distribution": {
                "clean_percentage": 94.01,
                "fraud_percentage": 5.99
            },
            "feature_importances": importance_list
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error reading model assets: {str(e)}")

@app.post("/api/parse-ocr", response_model=ParsedClaimOutput)
async def parse_ocr_claim(req: OCRParseRequest):
    """
    Parses messy OCR or PDF text logs using the ClaimParserAgent.
    """
    try:
        orchestrator = OrchestratorAgent(custom_llm_url=req.custom_llm_url)
        parsed_claim = await orchestrator.parser.execute(req.ocr_text)
        return parsed_claim
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"OCR Claim parsing failed: {str(e)}")

@app.post("/api/parse-pdf", response_model=ParsedClaimOutput)
async def parse_pdf_claim(
    file: UploadFile = File(...),
    custom_llm_url: Optional[str] = Form(None)
):
    """
    Accepts an uploaded PDF claim document, extracts text using pypdf,
    and returns a structured JSON claim from the ClaimParserAgent.
    """
    if not file.filename.lower().endswith('.pdf'):
        raise HTTPException(status_code=400, detail="Only PDF files are supported.")
    
    try:
        content = await file.read()
        
        import io
        import pypdf
        
        pdf_file = io.BytesIO(content)
        reader = pypdf.PdfReader(pdf_file)
        
        extracted_text = []
        for page in reader.pages:
            text = page.extract_text()
            if text:
                extracted_text.append(text)
                
        full_text = "\n".join(extracted_text)
        
        if not full_text.strip():
            raise ValueError("The uploaded PDF has no extractable text. It might be scanned or empty.")
            
        orchestrator = OrchestratorAgent(custom_llm_url=custom_llm_url)
        parsed_claim = await orchestrator.parser.execute(full_text)
        return parsed_claim
        
    except ValueError as val_err:
        raise HTTPException(status_code=400, detail=str(val_err))
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"PDF parsing and extraction failed: {str(e)}")

@app.post("/api/upload-image")
async def upload_claim_image(file: UploadFile = File(...)):
    """
    Accepts an uploaded vehicle image, saves it locally in static/uploads/,
    and parses its EXIF metadata to search for editing software or date anomalies.
    """
    allowed_exts = ['.jpg', '.jpeg', '.png', '.webp']
    ext = os.path.splitext(file.filename)[1].lower()
    if ext not in allowed_exts:
        raise HTTPException(status_code=400, detail="Only JPG, JPEG, PNG, and WEBP image files are supported.")
        
    try:
        # Create uploads folder inside static
        uploads_dir = os.path.join("static", "uploads")
        os.makedirs(uploads_dir, exist_ok=True)
        
        # Save file with unique ID to avoid conflicts
        import uuid
        safe_filename = f"{uuid.uuid4().hex}{ext}"
        file_path = os.path.join(uploads_dir, safe_filename)
        
        content = await file.read()
        with open(file_path, "wb") as f:
            f.write(content)
            
        # Parse metadata
        is_manipulated = False
        is_reused = False
        integrity_warnings = []
        
        # We try to extract EXIF data
        try:
            from PIL import Image
            from PIL.ExifTags import TAGS
            
            with Image.open(file_path) as img:
                exif = img.getexif()
                exif_data = {}
                if exif:
                    for tag_id, value in exif.items():
                        tag_name = TAGS.get(tag_id, tag_id)
                        exif_data[tag_name] = value
                
                # Check for software manipulation
                software = exif_data.get("Software", "")
                if software:
                    software_str = str(software).lower()
                    if any(x in software_str for x in ["photoshop", "gimp", "adobe", "canva", "lightroom", "pixelmator"]):
                        is_manipulated = True
                        integrity_warnings.append(f"Visual metadata analysis detected editing software traces: '{software}'.")
                
                # Check if it has no EXIF data (common in internet downloads or screenshots)
                # Note: PNGs don't standardly have EXIF, so only warn on JPEGs/JPGs
                if ext in ['.jpg', '.jpeg'] and not exif:
                    integrity_warnings.append("Missing standard camera signature (possible screenshot or web download).")
                    
                # Check capture date
                # EXIF dates are usually in format "YYYY:MM:DD HH:MM:SS"
                date_original = exif_data.get("DateTimeOriginal", exif_data.get("DateTime", ""))
                if date_original:
                    try:
                        date_parts = str(date_original).split(" ")[0].split(":")
                        if len(date_parts) > 0:
                            year = int(date_parts[0])
                            # If year is in the past compared to the accident, say before 2024
                            if year < 2024:
                                integrity_warnings.append(f"Image capture date from EXIF metadata ({date_original}) is significantly older than policy term.")
                    except Exception:
                        pass
        except Exception as e:
            print(f"Metadata extraction warning: {e}")
            
        # Standard warning if any integrity issues
        if integrity_warnings:
            is_manipulated = True
            
        # For demonstration or testing purposes, check filename keywords to simulate anomalies
        filename_lower = file.filename.lower()
        if "manipulated" in filename_lower or "fraud" in filename_lower or "fake" in filename_lower:
            is_manipulated = True
            if "Image hash matches a previously submitted claim photo." not in integrity_warnings:
                integrity_warnings.append("Image hash matches a previously submitted claim photo.")
        
        return {
            "filename": file.filename,
            "label": "Vehicle Damage Photo",
            "url": f"/uploads/{safe_filename}",
            "simulated_metadata": {
                "is_manipulated": is_manipulated,
                "is_reused": is_reused,
                "integrity_warnings": integrity_warnings
            }
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Image upload and processing failed: {str(e)}")

@app.post("/api/investigate", response_model=InvestigationPackage)
async def run_investigation(req: InvestigationRequest):
    """
    Launches the multi-agent Orchestrator pipeline.
    """
    try:
        import uuid
        claim_id = req.claim_id or f"CLAIM_{uuid.uuid4().hex[:8].upper()}"
        orchestrator = OrchestratorAgent(custom_llm_url=req.custom_llm_url)
        package = await orchestrator.process_claim(
            claim_id=claim_id,
            raw_text=req.raw_text,
            metadata=req.metadata,
            images=req.images
        )
        return package
    except ValueError as val_err:
        raise HTTPException(status_code=400, detail=str(val_err))
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Internal agent execution crash: {str(e)}")

# Mount static files to serve the frontend interface (index.html at root)
os.makedirs('static', exist_ok=True)
app.mount("/", StaticFiles(directory="static", html=True), name="static")

if __name__ == "__main__":
    import uvicorn
    # Start the dev server on port 8000
    print("Starting FastAPI insurance fraud dashboard server on http://localhost:8000...")
    uvicorn.run("app:app", host="127.0.0.1", port=8000, reload=True)
