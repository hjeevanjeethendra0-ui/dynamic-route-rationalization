# Dynamic Route Rationalization

A prototype route optimization system that combines:
- FastAPI backend for route orchestration and telemetry
- Google Maps Directions API for route alternatives
- Graph-based A* optimization with congestion-aware cost
- GCN-LSTM traffic prediction from live vehicle data
- Real-time tracking via WebSocket and adaptive load balancing

## Project Structure

- `backend/` — FastAPI application, API routes, service layer, realtime tracking, security
- `frontend/` — static frontend UI, Google Maps integration, route controls
- `data/models/` — adjacency graph and trained model artifacts
- `ml/` — model definition, predictor, training scripts
- `requirements.txt` — Python dependencies

## Features

- `POST /optimize-route` to compute optimized routes for source, destination, and optional stops
- Real-time vehicle tracking via `ws://127.0.0.1:8000/ws`
- Google Maps fallback route alternatives and synthetic fallback routes if the API fails
- Congestion scoring, anomaly detection, and Pareto route computation
- Admin snapshot endpoint at `/admin/fleet` protected by API key
- Health check endpoint at `/health`

## Local Setup
Add the Google maps API KEY in .env
Switch to python environment and install libraries from requirements.txt
In terminal:
uvicorn backend.main:app 
python3 -m http.server 5500
http://localhost:5500/frontend/index.html
