@echo off
echo Starting Pen Cap Detector Backend...
pip install -r requirements.txt
uvicorn main:app --host 0.0.0.0 --port 8000 --reload
