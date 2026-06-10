# Dynamic Route Rationalization

Dynamic Route Rationalization is a route optimization system that combines graph-based pathfinding, traffic prediction, and real-time vehicle tracking to generate efficient routes under dynamic traffic conditions.

## Features

- Route optimization using A* search with congestion-aware cost functions
- Traffic forecasting using a GCN-LSTM model trained on vehicle telemetry data
- Real-time vehicle tracking through WebSocket communication
- Multiple route alternatives using the Google Maps Directions API
- Automatic fallback routing when external API services are unavailable
- Congestion analysis and anomaly detection
- Pareto-optimal route generation for balanced route selection
- Secure fleet monitoring endpoint protected by API key authentication
- Health monitoring endpoint for system status checks

## Tech Stack

### Backend
- Python
- FastAPI
- WebSockets
- Google Maps Directions API

### Machine Learning
- Graph Convolutional Networks (GCN)
- Long Short-Term Memory Networks (LSTM)
- PyTorch
- NumPy
- Pandas

### Frontend
- HTML
- CSS
- JavaScript
- Google Maps Integration

## Project Structure

```text
.
├── backend/
│   ├── routes/
│   ├── services/
│   ├── realtime/
│   ├── security/
│   └── main.py
│
├── frontend/
│   ├── index.html
│   ├── styles.css
│   └── script.js
│
├── ml/
│   ├── models/
│   ├── predictor.py
│   └── train.py
│
├── data/
│   └── models/
│       ├── adjacency_graph.pkl
│       └── trained_model.pt
│
├── requirements.txt
└── .env
```

## API Endpoints

| Endpoint | Method | Description |
|----------|---------|-------------|
| `/optimize-route` | POST | Generate optimized routes between locations |
| `/ws` | WebSocket | Real-time vehicle tracking and telemetry updates |
| `/admin/fleet` | GET | Fleet monitoring snapshot (API key required) |
| `/health` | GET | Service health status |

## Installation

### 1. Clone the Repository

```bash
git clone https://github.com/49pratham/dynamic-route-rationalization.git
cd dynamic-route-rationalization
```

### 2. Create and Activate a Virtual Environment

```bash
python -m venv .venv
```

**Windows**

```bash
.venv\Scripts\activate
```

**Linux/macOS**

```bash
source .venv/bin/activate
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

### 4. Configure Environment Variables

Create a `.env` file in the project root and add your Google Maps API key:

```env
GOOGLE_MAPS_API_KEY=your_api_key_here
```

## Running the Application

### Start the Backend

```bash
uvicorn backend.main:app --reload
```

### Start the Frontend

```bash
python -m http.server 5500
```

### Open the Application

```text
http://localhost:5500/frontend/index.html
```

### API Documentation

```text
http://127.0.0.1:8000/docs
```

## System Workflow

1. User submits source, destination, and optional stops.
2. The backend retrieves route alternatives from Google Maps.
3. The GCN-LSTM model predicts traffic congestion levels.
4. A* optimization evaluates candidate routes using congestion-aware costs.
5. Congestion and anomaly scores are incorporated into route ranking.
6. The system returns the most efficient route recommendations.
7. Real-time telemetry continuously updates traffic conditions through WebSockets.

## Future Enhancements

- Multi-vehicle fleet optimization
- Reinforcement learning-based route adaptation
- Live weather data integration
- Historical traffic analytics dashboard
- Distributed routing for large-scale transportation networks

## License

This project is intended for educational and research purposes.
