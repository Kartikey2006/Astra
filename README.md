# ASTRA - AI Human Activity Recognition for On-board BAS Experiments

![License](https://img.shields.io/badge/License-MIT-blue.svg)
![Python](https://img.shields.io/badge/Python-3.11+-cyan.svg)
![React](https://img.shields.io/badge/React-18.2-blue.svg)
![FastAPI](https://img.shields.io/badge/FastAPI-0.104-emerald.svg)
![Offline](https://img.shields.io/badge/Offline--First-Standalone-green.svg)

> **On-Board Astronaut AI Experiment Assistant** for Smart Bio-Astronautics (BAS) payloads on space station missions.

---

## 🚀 Native Windows Setup (Primary Method)

The application runs **natively** on Windows using standard Python virtual environment, OpenCV, PyTorch, local voice synthesis, and Vite/npm. Internet access or cloud APIs are **never** required.

### 1. Backend Native Setup (Python 3.11+)

```powershell
cd backend

# Create & activate Python virtual environment
python -m venv venv
.\venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt

# Run FastAPI backend with Uvicorn (scoping reload to source files)
python -m uvicorn app.main:app --reload --reload-dir app --reload-exclude "venv/*" --reload-exclude "data/*" --reload-exclude "logs/*" --port 8000
```

### 2. Frontend Native Setup (Node.js 18+)

```powershell
cd frontend

# Install packages
npm install

# Launch Vite dev server
npm run dev
```

Access the **ASTRA Mission Control Console** at `http://localhost:3000`.

---

## 🐳 Optional Docker Deployment

*(Docker configuration is provided as an optional deployment packaging choice for edge servers. Native execution above is recommended for development & demonstration.)*

```bash
docker-compose -f docker/docker-compose.yml up --build
```

---

## 🧪 Running Automated Unit Tests

Run backend pytest suite natively:

```powershell
cd backend
python -m pytest tests/
```

---

## 🏆 SIH Demonstration Guide

Use the bottom **SIH Demo Simulation Controls** toolbar in the dashboard:
1. **Start Experiment**: Initializes tracking for Step 1 (*Sterilize Work Area*).
2. **Correct Action**: Advances through experiment steps with temporal verification.
3. **Violation Test**: Triggers out-of-sequence activity detection and voice audio warning.
4. **Skip Step**: Simulates procedural skip.
5. **Recover**: Clears violation override and resumes step guidance.
6. **Reset**: Resets state machine to Step 1.
