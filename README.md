# Food Recommendation System

A comprehensive AI-powered food recommendation system that suggests dishes based on user preferences and dietary restrictions. The system uses advanced AI models to extract ingredients from dish descriptions, generates image embeddings for visual similarity search, and provides personalized recommendations using collaborative and content-based filtering.

## 🎯 Overview

This system solves the challenge of finding suitable dishes that match both user preferences and dietary restrictions (vegan, gluten-free, allergies, etc.). It combines:

- **AI-powered ingredient extraction** from text descriptions
- **Visual similarity search** using image embeddings
- **Intelligent recommendation algorithms** (Collaborative Filtering + Content-Based Filtering)
- **Safety-first filtering** for dietary restrictions
- **Graph database** for efficient relationship queries

## ✨ Key Features

### 🤖 AI Components
- **Ingredient Extraction**: Extracts ingredients from dish descriptions using Gemma 3 1B (via Ollama) or Gemini API
- **Image Embedding**: Generates 512-dimensional CLIP embeddings for visual similarity search
- **Ingredient Canonicalization**: Automatically merges similar ingredients using semantic similarity

### 🎯 Recommendation Engine
- **Collaborative Filtering**: User-based recommendations using cosine similarity
- **Content-Based Filtering**: Multiple approaches:
  - Jaccard similarity (ingredient set overlap)
  - Ingredient embedding similarity (TF-IDF + embeddings)
  - Image embedding similarity (CLIP visual features)
- **Cold Start Handling**: Falls back to popular dishes for new users
- **Hybrid Recommendations**: Combines multiple methods for better results

### 🛡️ Safety & Dietary Restrictions
- **Automatic Filtering**: Filters out dishes that violate user's dietary restrictions
- **Ingredient Safety Mapping**: Maps ingredients to dietary restrictions (suitable/not suitable)
- **Pre-seeded Restrictions**: Includes common restrictions (vegetarian, dairy-allergy, seafood-allergy, etc.)

### 📊 Data Management
- **Graph Database**: Neo4j for efficient relationship queries
- **Batch Processing**: Parallel processing of multiple dish uploads
- **Job Tracking**: Real-time progress tracking for long-running operations
- **Ingredient Management**: Approve/reject/merge ingredients with admin interface

### 🌐 Interfaces
- **REST API**: FastAPI with automatic OpenAPI documentation
- **Streamlit Web App**: User-friendly interface for:
  - Uploading dishes
  - Viewing recommendations
  - Managing user profiles
  - Visualizing dish similarities

### 📈 Evaluation System
- **Ingredient Extraction Evaluation**: Precision, Recall, F1-score, mAP metrics
- **Multi-Model Comparison**: Compare Gemma, Llama, Qwen models
- **Recommendation Metrics**: Precision@K, Recall@K, nDCG, MRR, Hit Rate
- **System Performance**: Latency and resource consumption benchmarks
- **Safety Gate Evaluation**: Dietary restriction filtering accuracy

## 🛠️ Tech Stack

### Backend
- **Framework**: FastAPI (async REST API)
- **Language**: Python 3.13+
- **Package Manager**: [uv](https://docs.astral.sh/uv/)

### Database
- **Graph Database**: Neo4j 5.25+
- **Container**: Docker & Docker Compose

### AI Models
- **Text Processing**: Gemma 3 1B (via Ollama) or Google Gemini API
- **Image Embedding**: CLIP ViT-B/32 (512-dim embeddings)
- **Embeddings**: Sentence Transformers for ingredient embeddings

### Frontend
- **Web Interface**: Streamlit
- **Visualization**: Plotly, Seaborn, Matplotlib

### Evaluation & Analysis
- **Metrics**: NumPy, SciPy, Pandas
- **Notebooks**: Jupyter/IPython

## 🚀 Quick Start

### Prerequisites

- Python 3.13+
- Docker and Docker Compose
- [uv](https://docs.astral.sh/uv/) package manager
- Google Gemini API key (optional, can use Ollama instead)

### Installation

1. **Clone the repository**
   ```bash
   git clone <repository-url>
   cd food-recsys
   ```

2. **Install dependencies**
   ```bash
   uv sync
   ```

3. **Start Neo4j database**
   ```bash
   docker compose up -d
   ```
   
   Wait for Neo4j to be healthy:
   ```bash
   docker compose ps
   # Should show "healthy" status
   ```
   
   Access Neo4j Browser at http://localhost:7474 (credentials: `neo4j` / `food-recsys-password`)

4. **Configure environment**
   ```bash
   cp .env.example .env
   ```
   
   Edit `.env` and add your configuration:
   ```env
   GEMINI_API_KEY=your_gemini_api_key  # Optional if using Ollama
   NEO4J_PASSWORD=food-recsys-password
   USE_OLLAMA_EXTRACTION=true  # Set to true to use Ollama instead of Gemini
   USE_OLLAMA_INGREDIENTS=true
   ```
   
   Get a Gemini API key from: https://aistudio.google.com/apikey

5. **Initialize database**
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

6. **Seed dietary restrictions** (optional)
   ```bash
   uv run python main.py --seed-restrictions
   ```

7. **Run the API server**
   ```bash
   uv run python main.py
   ```
   
   Or with auto-reload for development:
   ```bash
   uv run python main.py --reload
   ```

The API is now available at:
- **API**: http://localhost:8000
- **Swagger UI**: http://localhost:8000/docs
- **ReDoc**: http://localhost:8000/redoc

### Quick Test

Upload and process a dish:
```bash
curl -X POST "http://localhost:8000/api/v1/dishes/upload-and-process" \
  -F "images=@your-dish-image.jpg" \
  -F "descriptions=Traditional Italian pizza with tomato, mozzarella, and fresh basil"
```

Check job status:
```bash
curl "http://localhost:8000/api/v1/jobs/{job_id}/status"
```

## 📁 Project Structure

```
food-recsys/
├── main.py                          # FastAPI application entry point
├── pyproject.toml                   # Project dependencies and metadata
├── docker-compose.yml               # Neo4j database setup
├── .env.example                     # Environment variables template
│
├── src/                             # Source code
│   ├── api/
│   │   └── routes.py                # FastAPI endpoints
│   ├── services/
│   │   ├── gemma_extractor_ollama.py # Gemma ingredient extraction (Ollama)
│   │   ├── gemma_extractor.py       # Gemma ingredient extraction (Gemini)
│   │   ├── clip_embedder.py         # CLIP image embedding
│   │   ├── ingredient_embedder.py   # Ingredient embedding service
│   │   ├── ingredient_canonicalizer.py # Ingredient normalization
│   │   ├── recommendation_service.py # Recommendation algorithms
│   │   └── neo4j_service.py         # Neo4j database operations
│   ├── pipeline/
│   │   └── batch_processor.py       # Background job processing
│   ├── visualization/               # Streamlit web interface
│   │   ├── streamlit_app.py         # Main Streamlit app
│   │   ├── upload_page.py           # Dish upload interface
│   │   ├── recommendation_page.py   # Recommendation display
│   │   └── user_profile_page.py     # User profile management
│   └── config.py                    # Configuration management
│
├── evaluation/                      # Evaluation scripts
│   ├── ingredient_extraction_evaluation.py
│   ├── llama_qwen_gemma_evaluation.py
│   ├── system_performance_evaluation.py
│   ├── csv_evaluation.py
│   ├── safety_gate_evaluation.py
│   ├── simple_evaluation.py
│   └── evaluation_recommendation.py
│
├── result/                          # Evaluation results (JSON files)
│   ├── ground_truth.json
│   ├── ingredient_extraction_results_1.json
│   ├── llama_qwen_gemma_results.json
│   └── system_performance_results.json
│
├── docs/                            # Documentation
│   ├── getting-started.md           # Installation guide
│   ├── architecture.md              # System architecture
│   ├── api-reference.md             # API documentation
│   ├── database-schema.md          # Database schema
│   ├── configuration.md             # Configuration guide
│   └── development.md              # Development guide
│
├── notebooks/                       # Jupyter notebooks
│   └── eda.ipynb                    # Exploratory data analysis
│
└── uploads/                         # Uploaded dish images
    └── dishes/
```

## 📚 Documentation

Comprehensive documentation is available in the `docs/` directory:

- **[Getting Started](docs/getting-started.md)** - Installation and setup guide
- **[Architecture](docs/architecture.md)** - System architecture and design decisions
- **[API Reference](docs/api-reference.md)** - Complete API documentation
- **[Database Schema](docs/database-schema.md)** - Neo4j graph database schema
- **[Configuration](docs/configuration.md)** - Configuration options
- **[Development Guide](docs/development.md)** - Development setup and guidelines

### Additional Documentation

- **[CLIP Embedder Explanation](docs/CLIP_EMBEDDER_EXPLANATION_VI.md)** - CLIP model details
- **[Gemma Extractor Explanation](docs/GEMMA_EXTRACTOR_EXPLANATION_VI.md)** - Gemma extraction details
- **[Ollama Setup](docs/GEMMA_OLLAMA_SETUP.md)** - Setting up Ollama for local AI
- **[Collaborative Filtering Formulas](docs/COLLABORATIVE_FILTERING_FORMULAS.md)** - Algorithm details
- **[Similarity Score Explanation](docs/SIMILARITY_SCORE_EXPLANATION.md)** - Similarity metrics
- **[Precision/Recall/F1 Explanation](docs/PRECISION_RECALL_F1_EXPLANATION.md)** - Evaluation metrics

## ⚙️ Configuration

### Environment Variables

Create a `.env` file based on `.env.example`:

```env
# AI Models
GEMINI_API_KEY=your_gemini_api_key          # Optional if using Ollama
USE_OLLAMA_EXTRACTION=true                  # Use Ollama for extraction
USE_OLLAMA_INGREDIENTS=true                 # Use Ollama for ingredients

# Neo4j Database
NEO4J_URI=bolt://localhost:7687
NEO4J_USER=neo4j
NEO4J_PASSWORD=food-recsys-password

# Server Configuration
APP_ENV=development
APP_HOST=0.0.0.0
APP_PORT=8000

# Ingredient Canonicalization
SIMILARITY_THRESHOLD_HIGH=0.8
SIMILARITY_THRESHOLD_LOW=0.7
CANONICAL_TOP_K=3
```

### Ollama Setup (Local AI)

To use Ollama instead of Gemini API:

1. Install Ollama: https://ollama.ai
2. Pull Gemma model:
   ```bash
   ollama pull gemma2:1b
   ```
3. Set environment variables:
   ```env
   USE_OLLAMA_EXTRACTION=true
   USE_OLLAMA_INGREDIENTS=true
   ```

See [GEMMA_OLLAMA_SETUP.md](docs/GEMMA_OLLAMA_SETUP.md) for detailed instructions.

## 💡 Usage Examples

### Upload and Process Dishes

```bash
# Upload single dish
curl -X POST "http://localhost:8000/api/v1/dishes/upload-and-process" \
  -F "images=@pizza.jpg" \
  -F "names=Margherita Pizza" \
  -F "descriptions=Traditional Italian pizza with tomato, mozzarella, and fresh basil"

# Upload multiple dishes
curl -X POST "http://localhost:8000/api/v1/dishes/upload-and-process" \
  -F "images=@pizza.jpg" \
  -F "images=@sushi.jpg" \
  -F "names=Margherita Pizza" \
  -F "names=Salmon Nigiri" \
  -F "descriptions=Traditional Italian pizza..." \
  -F "descriptions=Fresh salmon on seasoned rice..."
```

### Get Recommendations

```bash
# Collaborative filtering recommendations
curl "http://localhost:8000/api/v1/users/{user_id}/recommendations?limit=10&method=collaborative"

# Content-based recommendations (Jaccard)
curl "http://localhost:8000/api/v1/users/{user_id}/recommendations?limit=10&method=content_based&metric=jaccard"

# Content-based recommendations (Embedding)
curl "http://localhost:8000/api/v1/users/{user_id}/recommendations?limit=10&method=content_based&metric=embedding"
```

### Search by Image

```bash
curl -X POST "http://localhost:8000/api/v1/dishes/search-by-image" \
  -F "image=@similar-dish.jpg" \
  -F "limit=5" \
  -F "threshold=0.6"
```

### Manage Ingredients

```bash
# List all ingredients
curl "http://localhost:8000/api/v1/ingredients"

# Approve an ingredient
curl -X POST "http://localhost:8000/api/v1/ingredients/{name}/approve"

# Reject and merge ingredient
curl -X POST "http://localhost:8000/api/v1/ingredients/{name}/reject" \
  -H "Content-Type: application/json" \
  -d '{"merge_into": "canonical-ingredient-name"}'
```

### Run Streamlit Web App

```bash
streamlit run src/visualization/streamlit_app.py
```

Access at http://localhost:8501

## 🔬 Development

### Running Evaluation Scripts

```bash
# Ingredient extraction evaluation
uv run python evaluation/ingredient_extraction_evaluation.py

# Multi-model comparison (Gemma, Llama, Qwen)
uv run python evaluation/llama_qwen_gemma_evaluation.py

# System performance evaluation
uv run python evaluation/system_performance_evaluation.py

# Recommendation evaluation
uv run python evaluation/evaluation_recommendation.py
```

### Development Mode

Run with auto-reload:
```bash
uv run python main.py --reload
```

### Database Management

```bash
# Initialize database constraints
uv run python main.py --init-db

# Seed dietary restrictions
uv run python main.py --seed-restrictions

# Create ground truth for evaluation
uv run python create_ground_truth.py
```

## 🗄️ Database Schema

The system uses Neo4j graph database with the following structure:

### Nodes
- **Dish**: `dish_id`, `name`, `description`, `image_url`, `image_embedding`
- **Ingredient**: `name`, `embedding`
- **User**: `user_id`, `name`, `email`
- **DietaryRestriction**: `name`, `description`
- **Country**: `name`

### Relationships
- `(Dish)-[:CONTAINS]->(Ingredient)`
- `(Dish)-[:ORIGINATES_FROM]->(Country)`
- `(User)-[:RATED {rating: 1-5}]->(Dish)`
- `(User)-[:FOLLOWS]->(DietaryRestriction)`
- `(Ingredient)-[:SUITED_FOR]->(DietaryRestriction)`
- `(Ingredient)-[:NOT_SUITED_FOR]->(DietaryRestriction)`

See [database-schema.md](docs/database-schema.md) for detailed schema documentation.

## 🛑 Stopping Services

```bash
# Stop API server
Ctrl+C

# Stop Neo4j
docker compose down

# Stop and remove data
docker compose down -v
```

## 📊 System Architecture

```
┌─────────────────────────────────────────────────────────┐
│                  FastAPI Server                         │
│  POST /api/v1/dishes/upload-and-process                │
│  GET  /api/v1/users/{id}/recommendations                │
│  GET  /api/v1/dishes/search-by-image                   │
└─────────────────────────────────────────────────────────┘
                        │
                        ▼
┌─────────────────────────────────────────────────────────┐
│         Batch Processor (ThreadPoolExecutor)            │
│  • Parallel processing (max_workers=5)                  │
│  • Progress tracking                                    │
│  • Error handling                                       │
└─────────────────────────────────────────────────────────┘
        │              │              │
        ▼              ▼              ▼
┌─────────────┐  ┌─────────────┐  ┌─────────────┐
│ Gemma/Ollama│  │ CLIP Model  │  │   Neo4j     │
│ Extraction  │  │ Embedding    │  │  Database   │
└─────────────┘  └─────────────┘  └─────────────┘
```

See [architecture.md](docs/architecture.md) for detailed architecture documentation.

## 🎓 Key Design Principles

1. **Local-First**: Can run entirely with Ollama, no cloud API required
2. **Multi-Modal**: Combines text (descriptions) and images for better understanding
3. **Safety-First**: Automatic filtering for dietary restrictions
4. **Scalable**: Batch processing, caching, async API
5. **Evaluated**: Comprehensive evaluation system with metrics
6. **Separation of Concerns**: Gemma handles text, CLIP handles images

## 📝 License

[Add your license information here]

## 🤝 Contributing

[Add contributing guidelines here]

---

For more information, see the [documentation](docs/) directory.
