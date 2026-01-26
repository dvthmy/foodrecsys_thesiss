# Setup and Run Guide for Food Recommendation System

## 📋 Table of Contents
- [Introduction](#introduction)
- [System Requirements](#system-requirements)
- [Setup Steps](#setup-steps)
- [How to Run the Application](#how-to-run-the-application)
- [Testing and Debugging](#testing-and-debugging)
- [Troubleshooting](#troubleshooting)

---

## 🎯 Introduction

The **Food Recommendation System** is an AI application that suggests dishes based on:
- User preferences
- Dietary restrictions (vegetarian, gluten-free, allergies, etc.)
- Image and description analysis

**Main Architecture:**
- **Backend API**: FastAPI (Python 3.13)
- **Database**: Neo4j (Graph Database)
- **AI Models**: 
  - Gemma 3 1B (ingredient extraction from text)
  - CLIP ViT-B/32 (image embedding)
  - Sentence Transformers (ingredient embedding)
- **Frontend**: Streamlit Web App

---

## 💻 System Requirements

### 1. Required Software

| Software | Version | Purpose | Download Link |
|----------|---------|---------|---------------|
| **Python** | 3.13+ | Run application | https://www.python.org/downloads/ |
| **Docker Desktop** | Latest | Run Neo4j database | https://www.docker.com/products/docker-desktop/ |
| **uv** | Latest | Package manager (pip replacement) | https://docs.astral.sh/uv/ |
| **Git** | Latest | Clone repository | https://git-scm.com/downloads |
| **Ollama** (Optional) | Latest | Run Gemma locally | https://ollama.ai |

### 2. System Resources

| Resource | Minimum | Recommended |
|----------|---------|-------------|
| **RAM** | 8 GB | 16 GB+ |
| **Disk** | 10 GB free | 20 GB+ |
| **GPU** | Not required | NVIDIA GPU (for acceleration) |
| **Internet** | Yes (first time) | Yes (to download models) |

### 3. Required API Keys

**Option 1: Use Google Gemini API (Cloud)**
- Gemini API Key: https://aistudio.google.com/apikey
- **Free** with request limits
- **Pros**: No GPU needed, fast
- **Cons**: Requires internet, rate limit

**Option 2: Use Ollama (Local)**
- Install Ollama on local machine
- **Completely free**
- **Pros**: Offline, no limits
- **Cons**: Requires good RAM/GPU, slower

---

## 🚀 Setup Steps

### Step 1: Clone Repository

```bash
# Clone repository
git clone <repository-url>
cd food-recsys
```

### Step 2: Install uv Package Manager

**Windows (PowerShell):**
```powershell
powershell -c "irm https://astral.sh/uv/install.ps1 | iex"
```

**macOS/Linux:**
```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
```

**Verify installation:**
```bash
uv --version
```

### Step 3: Install Dependencies

```bash
# Install all dependencies defined in pyproject.toml
uv sync
```

**This command will:**
- Create virtual environment automatically
- Install Python 3.13 (if not already installed)
- Install all packages: FastAPI, Neo4j, PyTorch, Transformers, etc.

### Step 4: Download AI Models

The system requires two pre-trained models stored locally in the `models/` folder:

#### 4.1. Create models directory:
```bash
mkdir -p models
```

#### 4.2. Download CLIP ViT-B/32 Model (for image embedding)

**Option A: Using Python script (Recommended)**

Create a file `download_models.py`:

```python
from transformers import CLIPModel, CLIPProcessor

# Download CLIP model
print("Downloading CLIP ViT-B/32...")
model = CLIPModel.from_pretrained("openai/clip-vit-base-patch32")
processor = CLIPProcessor.from_pretrained("openai/clip-vit-base-patch32")

# Save to local directory
model.save_pretrained("./models/clip-vit-b32")
processor.save_pretrained("./models/clip-vit-b32")
print("✓ CLIP model saved to ./models/clip-vit-b32")
```

Run the script:
```bash
uv run python download_models.py
```

**Option B: Using huggingface-cli**

```bash
# Install huggingface-hub if not already installed
pip install huggingface-hub

# Download the model
huggingface-cli download openai/clip-vit-base-patch32 --local-dir ./models/clip-vit-b32
```

**Model Details:**
- **Size**: ~600 MB
- **Purpose**: Generate 512-dimensional embeddings from dish images
- **Source**: https://huggingface.co/openai/clip-vit-base-patch32

#### 4.3. Download EmbeddingGemma 300M Model (for ingredient embedding)

**Option A: Using Python script (Recommended)**

Add to `download_models.py`:

```python
from sentence_transformers import SentenceTransformer

# Download EmbeddingGemma model
print("Downloading EmbeddingGemma 300M...")
model = SentenceTransformer("google/gemma-300m-embeddings")

# Save to local directory
model.save("./models/embeddinggemma-300m")
print("✓ EmbeddingGemma model saved to ./models/embeddinggemma-300m")
```

Run the script:
```bash
uv run python download_models.py
```


**Option B: Using Hugging Face CLI**

```bash
# Install huggingface-hub if not already installed
pip install huggingface-hub

# Download the model
huggingface-cli download google/gemma-300m-embeddings --local-dir ./models/embeddinggemma-300m
```

**Model Details:**
- **Size**: ~1.2 GB
- **Purpose**: Generate semantic embeddings for ingredients (capturing relationships like "basil" → "oregano")
- **Source**: https://huggingface.co/google/gemma-300m-embeddings

#### 4.4. Verify models directory structure:

After downloading, your `models/` folder should look like:

```
models/
├── clip-vit-b32/
│   ├── config.json
│   ├── preprocessor_config.json
│   ├── pytorch_model.bin
│   └── ...
└── embeddinggemma-300m/
    ├── config.json
    ├── pytorch_model.bin
    └── ...
```

**Total disk space required**: ~2 GB for both models

**Note**: If you get errors about missing models, ensure:
- Models are in the correct paths
- Files were downloaded completely (check file sizes)
- You have enough disk space

#### 4.5. Download GGUF for Gemma (Ollama only)

GGUF is only used for **Gemma via Ollama**. It is **not** used for CLIP or EmbeddingGemma
(those use Hugging Face format files like `config.json`, `pytorch_model.bin`).

**Recommended GGUF file (best quality, larger size):**
- `gemma-3-1b-it-Q8_0.gguf`

**Lighter GGUF file (lower RAM, lower quality):**
- `gemma-3-1b-it-Q4_K_M.gguf`

**Suggested folder structure:**
```
models/
└── gemma-3-1b-it-GGUF/
    ├── gemma-3-1b-it-Q8_0.gguf
    └── gemma-3-1b-it-Q4_K_M.gguf
```

**Use GGUF with Ollama in code:**
```python
from src.services.gemma_extractor_ollama import get_gemma_extractor_ollama

extractor = get_gemma_extractor_ollama(
    model="models/gemma-3-1b-it-GGUF/gemma-3-1b-it-Q8_0.gguf"
)
```

### Step 5: Setup Docker and Neo4j

**5.1. Start Neo4j Database:**
```bash
docker compose up -d
```

**5.2. Check Neo4j is healthy:**
```bash
docker compose ps
```

Expected output:
```
NAME                   STATUS              PORTS
food-recsys-neo4j      Up (healthy)        0.0.0.0:7474->7474/tcp, 0.0.0.0:7687->7687/tcp
```

**5.3. Access Neo4j Browser:**
- URL: http://localhost:7474
- Username: `neo4j`
- Password: `food-recsys-password`

### Step 6: Configure Environment Variables

**6.1. Copy template file:**
```bash
cp .env.example .env
```

**6.2. Edit `.env` file:**

**Using Ollama (Local)**
```env
# No need for GEMINI_API_KEY
GEMINI_API_KEY=

# Neo4j Database Configuration
NEO4J_URI=bolt://localhost:7687
NEO4J_USER=neo4j
NEO4J_PASSWORD=food-recsys-password

# Server Configuration
APP_ENV=development
APP_DEBUG=1
APP_HOST=0.0.0.0
APP_PORT=8000

# File Upload Configuration
MAX_CONTENT_LENGTH=16777216
TEMP_UPLOAD_DIR=/tmp/food-recsys/uploads

# Use Ollama (Local)
USE_OLLAMA_EXTRACTION=true
USE_OLLAMA_INGREDIENTS=true
```

### Step 7: Setup Ollama 

**7.1. Install Ollama:**
- Download from: https://ollama.ai
- Install and run

**7.2. Pull Gemma model:**
```bash
ollama pull gemma2:1b
```

**7.3. Verify model is pulled:**
```bash
ollama list
```

Expected output:
```
NAME            ID              SIZE    MODIFIED
gemma2:1b       ...             1.5GB   ...
```

**7.4. Verify Ollama is running:**
```bash
curl http://localhost:11434/api/tags
```

### Step 8: Initialize Database

**8.1. Create constraints and indexes:**
```bash
uv run python main.py --init-db
```

Expected output:
```
Initializing Neo4j database...
Connected to Neo4j successfully!
Created 5 constraints:
  - dish_id_unique
  - ingredient_name_unique
  - country_name_unique
  - user_id_unique
  - restriction_name_unique
Database initialization complete!
```

**8.2. Seed canonical ingredients (Optional but recommended):**
```bash
uv run python main.py --seed-ingredients
```

**8.3. Seed dietary restrictions (Optional but recommended):**
```bash
uv run python main.py --seed-restrictions
```

---

## ▶️ How to Run the Application

### Method 1: Run Directly on Local Machine (Development)

#### 1.1. Run API Server

**Development mode (with auto-reload):**
```bash
uv run python main.py --reload
```

**Production mode:**
```bash
uv run python main.py
```

API will be available at:
- **API Endpoint**: http://localhost:8000
- **Swagger UI (API Docs)**: http://localhost:8000/docs
- **ReDoc**: http://localhost:8000/redoc

#### 1.2. Run Streamlit Web App (Second Terminal)

```bash
streamlit run src/visualization/streamlit_app.py
```

Or:
```bash
uv run streamlit run src/visualization/streamlit_app.py
```

Streamlit will be available at:
- **Web Interface**: http://localhost:8501

### Method 2: Run Everything with Docker Compose (Production)

**2.1. Build and run all services:**
```bash
docker compose up --build
```

**2.2. Run in background:**
```bash
docker compose up -d
```

Services will be available at:
- **API**: http://localhost:8000
- **Streamlit**: http://localhost:8080 (different from local, port 8080 instead of 8501)
- **Neo4j Browser**: http://localhost:7474

**2.3. View logs:**
```bash
# All services
docker compose logs -f

# API only
docker compose logs -f api

# Streamlit only
docker compose logs -f streamlit
```

**2.4. Stop services:**
```bash
docker compose down
```

---

## 🧪 Testing and Debugging

### 1. Test API Functionality

**Health check:**
```bash
curl http://localhost:8000/api/v1/health
```

**Upload and process dish:**
```bash
curl -X POST "http://localhost:8000/api/v1/dishes/upload-and-process" \
  -F "images=@test-image.jpg" \
  -F "names=Test Dish" \
  -F "descriptions=A delicious dish with tomato and cheese"
```

**Check job status:**
```bash
curl "http://localhost:8000/api/v1/jobs/{job_id}/status"
```

### 2. Check Database

**Access Neo4j Browser:** http://localhost:7474

**Run queries:**
```cypher
-- Count nodes
MATCH (n) RETURN labels(n)[0] as type, count(*) as count

-- View all dishes
MATCH (d:Dish) RETURN d LIMIT 10

-- View dishes with ingredients
MATCH (d:Dish)-[:CONTAINS]->(i:Ingredient)
RETURN d.name, collect(i.name) as ingredients

-- View users and ratings
MATCH (u:User)-[r:RATED]->(d:Dish)
RETURN u.name, d.name, r.rating
```

### 3. View Logs

**API logs:**
```bash
tail -f food-recsys.log
```

**Docker logs:**
```bash
docker compose logs -f api
docker compose logs -f neo4j
```

### 4. Test Streamlit App

1. Open http://localhost:8501
2. Try uploading dish images
3. Check ingredient extraction
4. Create user and test recommendations

---

## 🔧 Troubleshooting

### ❌ Error: "GEMINI_API_KEY is required"

**Cause:** `.env` file missing or incorrect API key

**Solution:**
```bash
# Check .env file exists
ls -la .env

# Copy from template if not exists
cp .env.example .env

# Edit and add API key
# Windows:
notepad .env

# Mac/Linux:
nano .env
```

### ❌ Error: "ServiceUnavailable: Unable to retrieve routing information"

**Cause:** Neo4j not running or not healthy

**Solution:**
```bash
# Check Docker is running
docker ps

# Start Neo4j
docker compose up -d

# Check health status
docker compose ps

# View logs if error
docker compose logs neo4j

# Restart if needed
docker compose restart neo4j
```

### ❌ Error: "No module named 'src'"

**Cause:** Dependencies not installed

**Solution:**
```bash
# Reinstall dependencies
uv sync

# Or install in editable mode
uv pip install -e .
```

### ❌ Error: "Ollama connection refused"

**Cause:** Ollama service not running

**Solution:**
```bash
# Windows: Open Ollama app from Start Menu

# Mac/Linux: Start Ollama service
ollama serve

# Test connection
curl http://localhost:11434/api/tags
```

### ❌ Error: "CUDA out of memory" (If GPU available)

**Cause:** Model too large for GPU

**Solution:**
```bash
# Option 1: Use CPU instead of GPU
export CUDA_VISIBLE_DEVICES=""

# Option 2: Use smaller model
ollama pull gemma2:1b  # instead of 2b or 7b

# Option 3: Reduce batch size in code
```

### ❌ Error: Port already in use

**Cause:** Port 8000 or 7474 already occupied

**Solution:**
```bash
# Check which port is in use
# Windows:
netstat -ano | findstr :8000

# Mac/Linux:
lsof -i :8000

# Change port in .env
APP_PORT=8080

# Or kill process occupying port
# Windows:
taskkill /PID <PID> /F

# Mac/Linux:
kill -9 <PID>
```

### ❌ Error: Docker won't start

**Solution:**
```bash
# Windows: 
# 1. Open Docker Desktop
# 2. Ensure WSL 2 is enabled
# 3. Settings > Resources > WSL Integration

# Mac:
# 1. Open Docker Desktop
# 2. Check Preferences > Resources

# Verify Docker is working
docker --version
docker ps
```

### ❌ Streamlit cannot connect to API

**Cause:** API not running or incorrect URL

**Solution:**
```bash
# Check API is running
curl http://localhost:8000/api/v1/health

# If running Docker, check network
docker compose ps

# View Streamlit logs
docker compose logs streamlit

# Check environment variable
# In .env or docker-compose.yml:
API_BASE_URL=http://localhost:8000/api/v1  # local
API_BASE_URL=http://api:8000/api/v1        # docker
```

---
