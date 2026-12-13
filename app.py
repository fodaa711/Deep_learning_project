import tensorflow as tf
import numpy as np
from flask import Flask, request, jsonify, render_template_string
import cv2
import os
from werkzeug.utils import secure_filename
import logging

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

app = Flask(__name__)
app.config['MAX_CONTENT_LENGTH'] = 100 * 1024 * 1024  # 100MB max file size
app.config['UPLOAD_FOLDER'] = 'uploads'
app.config['ALLOWED_EXTENSIONS'] = {'mp4', 'avi', 'mov', 'mkv', 'webm'}

# Create upload folder
os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)

# Global model variable
model = None

# 50 action classes for UCF50
ACTION_CLASSES = [
    "BaseballPitch", "Basketball", "BenchPress", "Biking", "Billiards",
    "BreastStroke", "CleanAndJerk", "Diving", "Drumming", "Fencing",
    "GolfSwing", "HighJump", "HorseRace", "HorseRiding", "HulaHoop",
    "JavelinThrow", "JugglingBalls", "JumpRope", "JumpingJack", "Kayaking",
    "Lunges", "MilitaryParade", "Mixing", "Nunchucks", "PizzaTossing",
    "PlayingGuitar", "PlayingPiano", "PlayingTabla", "PlayingViolin", "PoleVault",
    "PommelHorse", "PullUps", "Punch", "PushUps", "RockClimbingIndoor",
    "RopeClimbing", "Rowing", "SalsaSpin", "SkateBoarding", "Skiing",
    "Skijet", "SoccerJuggling", "Swing", "TaiChi", "TennisSwing",
    "ThrowDiscus", "TrampolineJumping", "VolleyballSpiking", "WalkingWithDog", "YoYo"
]

def allowed_file(filename):
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in app.config['ALLOWED_EXTENSIONS']

def load_model():
    """Load the TensorFlow/Keras model"""
    global model
    logger.info("="*50)
    logger.info("Loading model...")
    logger.info("="*50)
    
    try:
        # FIXED: Use correct model name
        model_path = 'action_model_eff.keras'
        model = tf.keras.models.load_model(model_path)
        logger.info("SUCCESS: Model loaded successfully")
        logger.info(f"Input shape: {model.input_shape}")
        logger.info(f"Output shape: {model.output_shape}")
        logger.info(f"Number of classes: {len(ACTION_CLASSES)}")
        return model
    except Exception as e:
        logger.error(f"ERROR: Error loading model: {e}")
        raise e

def preprocess_video(video_path, target_frames=20, target_size=(224, 224)):
    """
    Extract and preprocess frames from video
    FIXED: Changed target_size from (64, 64) to (224, 224) to match model input
    
    Args:
        video_path: Path to video file
        target_frames: Number of frames to extract (default: 20)
        target_size: Target frame size (default: 224x224)
    Returns:
        Preprocessed video array with shape (1, 20, 224, 224, 3)
    """
    cap = cv2.VideoCapture(video_path)
    
    if not cap.isOpened():
        raise ValueError("Could not open video file")
    
    frames = []
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    
    logger.info(f"Total frames in video: {total_frames}")
    
    # Calculate frame indices to extract (evenly spaced)
    if total_frames < target_frames:
        frame_indices = np.linspace(0, total_frames - 1, target_frames, dtype=int)
    else:
        frame_indices = np.linspace(0, total_frames - 1, target_frames, dtype=int)
    
    for idx in frame_indices:
        cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
        ret, frame = cap.read()
        
        if ret:
            # Resize frame to 224x224
            frame = cv2.resize(frame, target_size)
            # Convert BGR to RGB
            frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            # Normalize pixel values to [0, 1]
            frame = frame.astype(np.float32) / 255.0
            frames.append(frame)
        else:
            # If frame reading fails, use last valid frame or black frame
            if frames:
                frames.append(frames[-1])
            else:
                frames.append(np.zeros((*target_size, 3), dtype=np.float32))
    
    cap.release()
    
    logger.info(f"Extracted {len(frames)} frames")
    
    # Convert to numpy array
    video_array = np.array(frames)
    
    # Add batch dimension: (20, 224, 224, 3) -> (1, 20, 224, 224, 3)
    video_array = np.expand_dims(video_array, axis=0)
    
    logger.info(f"Video array shape: {video_array.shape}")
    
    return video_array

HTML_TEMPLATE = '''
<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>Video Action Recognition</title>
    <style>
        * {
            margin: 0;
            padding: 0;
            box-sizing: border-box;
        }
        
        body {
            font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif;
            background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
            min-height: 100vh;
            padding: 20px;
            display: flex;
            justify-content: center;
            align-items: center;
        }
        
        .container {
            background: white;
            border-radius: 20px;
            box-shadow: 0 20px 60px rgba(0,0,0,0.3);
            padding: 40px;
            max-width: 600px;
            width: 100%;
        }
        
        h1 {
            text-align: center;
            color: #333;
            margin-bottom: 10px;
            font-size: 2em;
        }
        
        .subtitle {
            text-align: center;
            color: #666;
            margin-bottom: 30px;
            font-size: 0.9em;
        }
        
        .upload-box {
            border: 3px dashed #667eea;
            border-radius: 15px;
            padding: 40px;
            text-align: center;
            margin-bottom: 20px;
            transition: all 0.3s;
            cursor: pointer;
        }
        
        .upload-box:hover {
            border-color: #764ba2;
            background: #f8f9ff;
        }
        
        .upload-box.dragover {
            background: #f0f0ff;
            border-color: #764ba2;
        }
        
        #videoFile {
            display: none;
        }
        
        .upload-icon {
            font-size: 3em;
            margin-bottom: 10px;
        }
        
        .file-name {
            margin-top: 15px;
            color: #667eea;
            font-weight: bold;
        }
        
        button {
            width: 100%;
            padding: 15px;
            font-size: 18px;
            font-weight: bold;
            color: white;
            background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
            border: none;
            border-radius: 10px;
            cursor: pointer;
            transition: transform 0.2s, box-shadow 0.2s;
        }
        
        button:hover {
            transform: translateY(-2px);
            box-shadow: 0 10px 20px rgba(102, 126, 234, 0.4);
        }
        
        button:active {
            transform: translateY(0);
        }
        
        button:disabled {
            background: #ccc;
            cursor: not-allowed;
            transform: none;
        }
        
        #result {
            margin-top: 30px;
            padding: 20px;
            border-radius: 10px;
            display: none;
        }
        
        #result.show {
            display: block;
        }
        
        .result-success {
            background: #d4edda;
            border: 1px solid #c3e6cb;
        }
        
        .result-error {
            background: #f8d7da;
            border: 1px solid #f5c6cb;
        }
        
        .predicted-action {
            font-size: 2em;
            color: #667eea;
            margin: 10px 0;
            font-weight: bold;
        }
        
        .confidence {
            font-size: 1.2em;
            color: #28a745;
            margin-bottom: 20px;
        }
        
        .top-predictions {
            margin-top: 20px;
        }
        
        .top-predictions h3 {
            color: #333;
            margin-bottom: 15px;
        }
        
        .prediction-item {
            display: flex;
            justify-content: space-between;
            padding: 10px;
            margin: 5px 0;
            background: white;
            border-radius: 5px;
            border-left: 4px solid #667eea;
        }
        
        .loading {
            text-align: center;
            padding: 20px;
        }
        
        .spinner {
            border: 4px solid #f3f3f3;
            border-top: 4px solid #667eea;
            border-radius: 50%;
            width: 40px;
            height: 40px;
            animation: spin 1s linear infinite;
            margin: 20px auto;
        }
        
        @keyframes spin {
            0% { transform: rotate(0deg); }
            100% { transform: rotate(360deg); }
        }
    </style>
</head>
<body>
    <div class="container">
        <h1>Video Action Recognition</h1>
        <p class="subtitle">Upload a video to detect the action performed</p>
        
        <div class="upload-box" id="uploadBox" onclick="document.getElementById('videoFile').click()">
            <div class="upload-icon">VIDEO</div>
            <p>Click to upload or drag and drop</p>
            <p style="color: #999; font-size: 0.9em;">MP4, AVI, MOV, MKV, WEBM</p>
            <p class="file-name" id="fileName"></p>
        </div>
        
        <input type="file" id="videoFile" accept="video/*">
        
        <button id="predictBtn" onclick="predictAction()" disabled>Predict Action</button>
        
        <div id="result"></div>
    </div>

    <script>
        const fileInput = document.getElementById('videoFile');
        const fileName = document.getElementById('fileName');
        const predictBtn = document.getElementById('predictBtn');
        const uploadBox = document.getElementById('uploadBox');
        const resultDiv = document.getElementById('result');
        
        fileInput.addEventListener('change', function() {
            if (this.files[0]) {
                fileName.textContent = 'FILE: ' + this.files[0].name;
                predictBtn.disabled = false;
            }
        });
        
        uploadBox.addEventListener('dragover', (e) => {
            e.preventDefault();
            uploadBox.classList.add('dragover');
        });
        
        uploadBox.addEventListener('dragleave', () => {
            uploadBox.classList.remove('dragover');
        });
        
        uploadBox.addEventListener('drop', (e) => {
            e.preventDefault();
            uploadBox.classList.remove('dragover');
            
            if (e.dataTransfer.files.length) {
                fileInput.files = e.dataTransfer.files;
                fileName.textContent = 'FILE: ' + e.dataTransfer.files[0].name;
                predictBtn.disabled = false;
            }
        });
        
        async function predictAction() {
            if (!fileInput.files[0]) {
                alert('Please select a video file first!');
                return;
            }
            
            resultDiv.className = '';
            resultDiv.classList.add('show');
            resultDiv.innerHTML = `
                <div class="loading">
                    <div class="spinner"></div>
                    <p>Processing video and making prediction...</p>
                    <p style="color: #666; font-size: 0.9em;">This may take a few seconds</p>
                </div>
            `;
            
            predictBtn.disabled = true;
            predictBtn.textContent = 'Processing...';
            
            const formData = new FormData();
            formData.append('video', fileInput.files[0]);
            
            try {
                const response = await fetch('/predict', {
                    method: 'POST',
                    body: formData
                });
                
                const data = await response.json();
                
                if (data.success) {
                    resultDiv.className = 'show result-success';
                    resultDiv.innerHTML = `
                        <h2 style="text-align: center;">Prediction Complete</h2>
                        <div style="text-align: center;">
                            <div class="predicted-action">${data.predicted_action}</div>
                            <div class="confidence">Confidence: ${data.confidence}%</div>
                        </div>
                        <div class="top-predictions">
                            <h3>Top 5 Predictions:</h3>
                            ${data.top_5.map((item, index) => `
                                <div class="prediction-item">
                                    <span><strong>#${index + 1}</strong> ${item.action}</span>
                                    <span><strong>${item.confidence}%</strong></span>
                                </div>
                            `).join('')}
                        </div>
                    `;
                } else {
                    resultDiv.className = 'show result-error';
                    resultDiv.innerHTML = `
                        <h2 style="text-align: center; color: #721c24;">Error</h2>
                        <p style="text-align: center; color: #721c24;">${data.error}</p>
                    `;
                }
            } catch (error) {
                resultDiv.className = 'show result-error';
                resultDiv.innerHTML = `
                    <h2 style="text-align: center; color: #721c24;">Error</h2>
                    <p style="text-align: center; color: #721c24;">Failed to process video: ${error.message}</p>
                `;
            } finally {
                predictBtn.disabled = false;
                predictBtn.textContent = 'Predict Action';
            }
        }
    </script>
</body>
</html>
'''

@app.route('/')
def home():
    return render_template_string(HTML_TEMPLATE)

@app.route('/predict', methods=['POST'])
def predict():
    try:
        # Check if video file is present
        if 'video' not in request.files:
            return jsonify({'success': False, 'error': 'No video file provided'}), 400
        
        video_file = request.files['video']
        
        if video_file.filename == '':
            return jsonify({'success': False, 'error': 'No video file selected'}), 400
        
        if not allowed_file(video_file.filename):
            return jsonify({'success': False, 'error': 'Invalid file type. Allowed: MP4, AVI, MOV, MKV, WEBM'}), 400
        
        # Save video temporarily
        filename = secure_filename(video_file.filename)
        video_path = os.path.join(app.config['UPLOAD_FOLDER'], filename)
        video_file.save(video_path)
        
        logger.info(f"Processing video: {filename}")
        
        # Preprocess video - FIXED: Using 224x224 now
        video_array = preprocess_video(video_path, target_frames=20, target_size=(224, 224))
        
        # Make prediction
        logger.info("Making prediction...")
        predictions = model.predict(video_array, verbose=0)
        logger.info("Prediction complete")
        
        # Get top prediction
        predicted_class_idx = np.argmax(predictions[0])
        confidence = float(predictions[0][predicted_class_idx] * 100)
        
        # Get top 5 predictions
        top_5_indices = np.argsort(predictions[0])[-5:][::-1]
        top_5_predictions = [
            {
                'action': ACTION_CLASSES[idx] if idx < len(ACTION_CLASSES) else f'Class_{idx}',
                'confidence': f'{float(predictions[0][idx] * 100):.2f}'
            }
            for idx in top_5_indices
        ]
        
        predicted_action = ACTION_CLASSES[predicted_class_idx] if predicted_class_idx < len(ACTION_CLASSES) else f'Class_{predicted_class_idx}'
        
        # Clean up temporary file
        try:
            os.remove(video_path)
        except:
            pass
        
        result = {
            'success': True,
            'predicted_action': predicted_action,
            'confidence': f'{confidence:.2f}',
            'top_5': top_5_predictions
        }
        
        logger.info(f"Prediction: {predicted_action} ({confidence:.2f}%)")
        
        return jsonify(result)
        
    except Exception as e:
        logger.error(f"Error during prediction: {str(e)}")
        # Clean up on error
        try:
            if 'video_path' in locals():
                os.remove(video_path)
        except:
            pass
        return jsonify({'success': False, 'error': str(e)}), 500

@app.route('/health')
def health():
    return jsonify({'status': 'healthy', 'model_loaded': model is not None})

if __name__ == '__main__':
    logger.info("="*50)
    logger.info("Starting Action Recognition Application")
    logger.info("="*50)
    
    try:
        model = load_model()
        logger.info("Application ready!")
        logger.info("="*50)
        
        # Run Flask app on port 5001
        app.run(host='0.0.0.0', port=5001, debug=False)
    except Exception as e:
        logger.error(f"Failed to start application: {e}")
        raise