# 🎬 Video Action Recognition Deployment

Complete Docker deployment for CNN+Transformer video action recognition model.

## 📋 Prerequisites

- Docker installed ([Get Docker](https://docs.docker.com/get-docker/))
- Docker Compose installed (usually comes with Docker Desktop)
- Your trained Keras model file (`.keras` or `.h5`)

## 📁 Project Structure

```
project/
├── app.py                    # Flask backend API
├── templates/
│   └── index.html           # Web interface
├── model/
│   └── action_model.keras   # Your trained model (PLACE HERE)
├── uploads/                 # Temporary video uploads
├── requirements.txt         # Python dependencies
├── Dockerfile              # Docker configuration
├── docker-compose.yml      # Docker orchestration
└── README.md               # This file
```

## 🚀 Quick Start

### Step 1: Organize Your Files

Create the project structure:

```bash
mkdir video-action-recognition
cd video-action-recognition
mkdir model templates uploads
```

Place files in their locations:
- `app.py` → root directory
- `index.html` → templates/
- `action_model.keras` → model/ (**RENAME YOUR MODEL TO THIS**)
- `requirements.txt` → root directory
- `Dockerfile` → root directory
- `docker-compose.yml` → root directory

### Step 2: Verify Model Placement

```bash
ls model/
# Should show: action_model.keras
```

**Important:** If your model has a different name, either:
- Rename it to `action_model.keras`, OR
- Edit `app.py` line 34 to match your filename

### Step 3: Build Docker Image

```bash
docker-compose build
```

This will:
- Create Python environment
- Install TensorFlow, OpenCV, Flask
- Set up the application

### Step 4: Run the Application

```bash
docker-compose up
```

Or run in background:
```bash
docker-compose up -d
```

### Step 5: Access the Web Interface

Open your browser:
```
http://localhost:5000
```

## 🎯 Usage

1. **Upload Video**: Click upload area or drag & drop video file
2. **Analyze**: Click "Analyze Video" button
3. **View Results**: See top 5 predicted actions with confidence scores

## 🔧 Configuration

### Worker Configuration (Production)

The application runs with **Gunicorn** for production deployment:

```yaml
# In docker-compose.yml
environment:
  - WORKERS=4      # Number of worker processes
  - THREADS=2      # Threads per worker
```

**Worker Calculation:**
- **Formula:** `(2 × CPU cores) + 1`
- **Example:** 2 CPU cores → 5 workers optimal
- **Current:** 4 workers + 2 threads = handles 8 concurrent requests

**Adjust based on your server:**
- **Low RAM (2GB):** `WORKERS=2, THREADS=2`
- **Medium (4GB):** `WORKERS=4, THREADS=2` (default)
- **High (8GB+):** `WORKERS=6, THREADS=4`

**Why Workers Matter:**
- ✅ Handle multiple video uploads simultaneously
- ✅ Better CPU utilization
- ✅ Faster response times under load
- ✅ Production-ready performance

### Frame Extraction & Preprocessing

The deployment **exactly matches your training preprocessing**:

```python
# Frame extraction: interval-based sampling
frame_interval = total_frames // 20
# Keeps every Nth frame until 20 frames collected

# Color space: BGR (OpenCV default) - NOT converted to RGB
# Normalization: / 255.0 (scale to [0, 1])
```

**✅ Already configured correctly** - no changes needed unless you modify training code.

### Change Port

Edit `docker-compose.yml` line 7:
```yaml
ports:
  - "8080:5000"  # Access at localhost:8080
```

## 🐛 Troubleshooting

### Model Not Loading
```bash
# Check if model exists
ls -lh model/

# Check Docker logs
docker-compose logs
```

### Port Already in Use
```bash
# Find process using port 5000
lsof -i :5000  # Mac/Linux
netstat -ano | findstr :5000  # Windows

# Kill process or change port in docker-compose.yml
```

### Out of Memory
Edit `docker-compose.yml` to limit resources:
```yaml
deploy:
  resources:
    limits:
      memory: 4G
```

### Prediction Errors

1. **Check normalization**: Does it match training?
2. **Check frame extraction**: Verify 20 frames at 64x64
3. **Check logs**: `docker-compose logs -f`

## 📊 Testing the API

### Health Check
```bash
curl http://localhost:5000/health
```

### Predict via curl
```bash
curl -X POST -F "video=@test_video.mp4" http://localhost:5000/predict
```

## 🛠️ Development Mode

For development with auto-reload:

1. Edit `app.py` line 137:
```python
app.run(host='0.0.0.0', port=5000, debug=True)
```

2. Run with volume mounting:
```bash
docker-compose down
docker-compose up
```

## 📦 Production Deployment

For production, use Gunicorn:

1. Create `wsgi.py`:
```python
from app import app
if __name__ == "__main__":
    app.run()
```

2. Update Dockerfile CMD:
```dockerfile
CMD ["gunicorn", "--bind", "0.0.0.0:5000", "--workers", "2", "--timeout", "120", "wsgi:app"]
```

## 🔒 Security Notes

- Model file is mounted as read-only
- Uploaded videos are automatically deleted after processing
- File size limited to 100MB
- Only video MIME types accepted

## 📝 Common Commands

```bash
# Start application
docker-compose up -d

# Stop application
docker-compose down

# View logs
docker-compose logs -f

# Rebuild after code changes
docker-compose up --build

# Remove everything (including volumes)
docker-compose down -v
```

## 🎓 Model Information

- **Input**: 20 RGB frames @ 64×64 pixels
- **Architecture**: CNN + Transformer Encoder
- **Output**: 50 action classes (UCF50 dataset)
- **Preprocessing**: Uniform frame sampling + normalization

## 📞 Support

If you encounter issues:

1. Check Docker is running: `docker --version`
2. Verify files are in correct locations
3. Check logs: `docker-compose logs`
4. Ensure model file is valid Keras format

## 📄 License

This deployment template is provided as-is for the action recognition project.
