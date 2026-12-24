@echo off
title GeoSpatial Multi-Agent API Server (for QGIS)
cd /d "%~dp0"
echo Starting GeoSpatial Multi-Agent API at http://127.0.0.1:8765 ...
echo Keep this window open while using the QGIS plugin.
echo.
.\venv\Scripts\python.exe agent\api_server.py
pause
