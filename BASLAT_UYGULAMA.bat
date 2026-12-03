@echo off
cd /d "%~dp0"
echo =================================================================
echo Akilli Tarim YOLOv8s V3 + OpenCV HSV + ESP32 Baslatiliyor...
echo Tarayicinizda http://localhost:5000 aciliyor...
echo =================================================================
start "" "http://localhost:5000"
python app.py
pause
