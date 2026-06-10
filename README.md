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

### 1. Install dependencies
```bash
pip install -r requirements.txt
```

### 2. Configure environment variables
Create a `.env` file in the project root with:
```ini
GOOGLE_MAPS_API_KEY=your_google_maps_api_key_here
TRACKING_API_KEYS=dev-local-token
```

If you want a stronger key, replace `dev-local-token` with your own API token and use it in HTTP/WebSocket requests.

### 3. Start the backend
```bash
uvicorn backend.main:app --reload --port 8000
```

### 4. Open the frontend
Open `frontend/index.html` in a browser or serve it with VS Code Live Server.

> Note: `frontend/index.html` currently contains a hardcoded Maps JavaScript API key in the `<script>` URL. Replace that key with your own before testing.

### 5. Use the app
- Enter source and destination
- Optionally add waypoints
- Click `Optimize Route`
- Watch the route and congestion summary update

## Environment variables

- `GOOGLE_MAPS_API_KEY` — required for Google Directions API access
- `TRACKING_API_KEYS` or `APP_API_KEYS` — list of allowed keys for `/optimize-route`, `/admin/fleet`, and WebSocket connections

## Running the API manually

The backend exposes:
- `GET /health`
- `POST /optimize-route`
- `GET /admin/fleet` (API key required)
- `WebSocket /ws`

Example backend start command:
```bash
uvicorn backend.main:app --reload --port 8000
```

## Recommended `.gitignore`

Create a `.gitignore` file to avoid committing secrets and runtime artifacts:

```gitignore
.env
__pycache__/
*.pyc
*.pyo
*.pyd
.Python
env/
venv/
.idea/
.vscode/
*.log
```

## Publish this project to GitHub

1. Open Terminal in the project root:
```powershell
cd "c:\Users\itspr\Downloads\drr-fixed\drr-fixed"
```

2. Initialize Git:
```powershell
git init
```

3. Create `.gitignore` if you have not already.

4. Stage and commit all files:
```powershell
git add .
git commit -m "Initial commit: Dynamic Route Rationalization"
```

5. Create a GitHub repository:
- Option A: Use GitHub website and create a new repo
- Option B: Use GitHub CLI if installed:
```powershell
gh repo create <your-username>/drr-fixed --public --source=. --remote=origin --push
```

6. Add the remote and push:
```powershell
git branch -M main
git remote add origin https://github.com/<your-username>/drr-fixed.git
git push -u origin main
```

7. Confirm on GitHub that the new repository contains your project files.

## Notes

- Keep `.env` out of Git.
- Replace the embedded Google Maps API key in `frontend/index.html` with your own.
- If you use a custom API key for `TRACKING_API_KEYS`, update both frontend and backend request headers accordingly.
