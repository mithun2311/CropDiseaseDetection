import os
import datetime
from flask import Flask, request, jsonify
from tensorflow.keras.models import load_model
import numpy as np
import onnxruntime as rt
import cv2
import requests
from werkzeug.utils import secure_filename
from pymongo import MongoClient
from bson.objectid import ObjectId
from flask_bcrypt import Bcrypt
from dotenv import load_dotenv
import scipy.special



from PIL import Image

# Load .env if present
load_dotenv()

app = Flask(__name__)
bcrypt = Bcrypt(app)

# =======================
# CONFIGURATIONS
# =======================
# Model paths
CNN_MODEL_PATH = os.getenv("CNN_MODEL_PATH", "models/cnn_model.keras")
VIT_MODEL_PATH = os.getenv("VIT_MODEL_PATH", "models/vit_model.onnx")

# Classes list
CLASS_NAMES = [
    'Apple___Apple_scab', 'Apple___Black_rot', 'Apple___Cedar_apple_rust', 'Apple___healthy',
    'Blueberry___healthy', 'Cherry_(including_sour)___Powdery_mildew', 'Cherry_(including_sour)___healthy',
    'Corn_(maize)___Cercospora_leaf_spot Gray_leaf_spot', 'Corn_(maize)___Common_rust_', 'Corn_(maize)___Northern_Leaf_Blight',
    'Corn_(maize)___healthy', 'Grape___Black_rot', 'Grape___Esca_(Black_Measles)', 'Grape___Leaf_blight_(Isariopsis_Leaf_Spot)',
    'Grape___healthy', 'Orange___Haunglongbing_(Citrus_greening)', 'Peach___Bacterial_spot', 'Peach___healthy',
    'Pepper,_bell___Bacterial_spot', 'Pepper,_bell___healthy', 'Potato___Early_blight', 'Potato___Late_blight',
    'Potato___healthy', 'Raspberry___healthy', 'Soybean___healthy', 'Squash___Powdery_mildew',
    'Strawberry___Leaf_scorch', 'Strawberry___healthy', 'Tomato___Bacterial_spot', 'Tomato___Early_blight',
    'Tomato___Late_blight', 'Tomato___Leaf_Mold', 'Tomato___Septoria_leaf_spot',
    'Tomato___Spider_mites Two-spotted_spider_mite', 'Tomato___Target_Spot',
    'Tomato___Tomato_Yellow_Leaf_Curl_Virus', 'Tomato___Tomato_mosaic_virus', 'Tomato___healthy'
]

# OpenWeather API
WEATHER_API_KEY = os.getenv("WEATHER_API_KEY", "YOUR_OPENWEATHER_API_KEY")

# Uploads folder
UPLOAD_FOLDER = os.path.join(os.getcwd(), "uploads")
os.makedirs(UPLOAD_FOLDER, exist_ok=True)
ALLOWED_EXT = {"png", "jpg", "jpeg"}

# MongoDB
MONGO_USER = os.getenv("MONGO_USER", "your_user")
MONGO_PASS = os.getenv("MONGO_PASS", "your_pass")
MONGO_DBNAME = os.getenv("MONGO_DBNAME", "leaf_db")
MONGO_CLUSTER = os.getenv("MONGO_CLUSTER", "cluster0.example.mongodb.net")

MONGO_URI = os.getenv(
    "MONGO_URI",
    f"mongodb+srv://{MONGO_USER}:{MONGO_PASS}@{MONGO_CLUSTER}/{MONGO_DBNAME}?retryWrites=true&w=majority"
)

mongo_client = MongoClient(MONGO_URI)
db = mongo_client[MONGO_DBNAME]
users_col = db["users"]
predictions_col = db["predictions"]
chats_col = db["chats"]

# =======================
# LOAD MODELS
# =======================
print("Loading models...")
cnn_model = load_model(CNN_MODEL_PATH)
vit_sess = rt.InferenceSession(VIT_MODEL_PATH, providers=['CPUExecutionProvider'])
print("Models loaded.")

# =======================
# HELPERS
# =======================
def allowed_file(filename):
    return "." in filename and filename.rsplit(".", 1)[1].lower() in ALLOWED_EXT

def preprocess_for_cnn(img):
    img = cv2.resize(img, (128, 128))
    img = img / 255.0
    img = np.expand_dims(img, axis=0)
    return img

def preprocess_for_vit(img):
    img = cv2.resize(img, (224, 224))
    img = img / 255.0
    img = np.transpose(img, (2, 0, 1)).astype(np.float32)
    img = np.expand_dims(img, axis=0)
    return img

def get_weather(lat, lon):
    try:
        if lat is None or lon is None:
            return None
        url = f"https://api.openweathermap.org/data/2.5/weather?lat={lat}&lon={lon}&appid={WEATHER_API_KEY}&units=metric"
        r = requests.get(url, timeout=6)
        r.raise_for_status()
        data = r.json()
        return {
            "temperature": data.get("main", {}).get("temp"),
            "humidity": data.get("main", {}).get("humidity"),
            "description": data.get("weather", [{}])[0].get("description")
        }
    except Exception as e:
        return {"error": "Unable to fetch weather data", "details": str(e)}


def segment_leaf(img):
    # Convert to HSV for color thresholding
    hsv = cv2.cvtColor(img, cv2.COLOR_RGB2HSV)
    
    # Define green range (adjust if needed)
    lower_green = np.array([25, 40, 40])
    upper_green = np.array([90, 255, 255])
    
    # Create mask
    mask = cv2.inRange(hsv, lower_green, upper_green)
    
    # Smooth mask
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((5,5), np.uint8))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((5,5), np.uint8))
    
    # Apply mask
    result = cv2.bitwise_and(img, img, mask=mask)
    return result, mask

def compute_health_index(mask):
    total_pixels = mask.size
    green_pixels = cv2.countNonZero(mask)
    health_index = (green_pixels / total_pixels) * 100
    return round(health_index, 2)  # 0-100%

# =======================
# AUTH ROUTES
# =======================
@app.route("/register", methods=["POST"])
def register():
    data = request.get_json(force=True)
    username = data.get("username")
    password = data.get("password")
    if not username or not password:
        return jsonify({"error": "username and password required"}), 400

    if users_col.find_one({"username": username}):
        return jsonify({"error": "username already exists"}), 409

    pw_hash = bcrypt.generate_password_hash(password).decode("utf-8")
    user = {"username": username, "password": pw_hash, "created_at": datetime.datetime.utcnow()}
    res = users_col.insert_one(user)
    return jsonify({"message": "user registered", "user_id": str(res.inserted_id)}), 201

@app.route("/login", methods=["POST"])
def login():
    data = request.get_json(force=True)
    username = data.get("username")
    password = data.get("password")
    if not username or not password:
        return jsonify({"error": "username and password required"}), 400

    user = users_col.find_one({"username": username})
    if not user or not bcrypt.check_password_hash(user["password"], password):
        return jsonify({"error": "invalid credentials"}), 401

    return jsonify({"message": "login successful", "user_id": str(user["_id"])}), 200

# =======================
# PREDICT ROUTE
# =======================

def split_plant_disease(name):
    parts = name.split("___")
    plant = parts[0]
    disease = parts[1] if len(parts) > 1 else ""
    disease = disease.replace("_", " ")
    return plant, disease

from PIL import Image
import scipy.special

@app.route("/predict", methods=["POST"])
def predict():
    user_id = request.form.get("user_id")
    if not user_id:
        return jsonify({"error": "user_id required"}), 400

    if 'image' not in request.files:
        return jsonify({"error": "No image file provided"}), 400
    file = request.files['image']
    if file.filename == "" or not allowed_file(file.filename):
        return jsonify({"error": "File type not allowed or empty filename"}), 400

    # Save file for history logging
    filename = secure_filename(file.filename)
    timestamp = datetime.datetime.utcnow().strftime("%Y%m%d%H%M%S")
    saved_name = f"{user_id}_{timestamp}_{filename}"
    img_path = os.path.join(UPLOAD_FOLDER, saved_name)
    file.save(img_path)

    # Read image with PIL
    try:
        img = Image.open(file).convert("RGB")
        img = np.array(img)
    except Exception as e:
        return jsonify({"error": "Unable to read image", "details": str(e)}), 500

    # Segment leaf and compute health index
    segmented_leaf, mask = segment_leaf(img)
    health_index = compute_health_index(mask)

    # Preprocess for models
    cnn_input = preprocess_for_cnn(img)
    vit_input = preprocess_for_vit(img)

    # Model inference
    try:
        cnn_pred = cnn_model.predict(cnn_input)[0]
        input_name = vit_sess.get_inputs()[0].name
        vit_pred = vit_sess.run(None, {input_name: vit_input})[0][0]
        vit_pred = scipy.special.softmax(vit_pred)  # ensure probabilities
    except Exception as e:
        return jsonify({"error": "Prediction failed", "details": str(e)}), 500

    avg_pred = (cnn_pred + vit_pred) / 2.0
    class_index = int(np.argmax(avg_pred))
    confidence = float(np.max(avg_pred) * 100)  # scale 0-100
    class_name = CLASS_NAMES[class_index]

    # Split plant and disease
    plant, disease = split_plant_disease(class_name)

    # Weather data (optional)
    lat = request.form.get("lat")
    lon = request.form.get("lon")
    weather_data = None
    if lat and lon:
        try:
            weather_data = get_weather(float(lat), float(lon))
        except:
            weather_data = {"error": "Invalid lat/lon"}

    # Save history
    history_doc = {
        "user_id": ObjectId(user_id),
        "image_path": img_path,
        "filename": saved_name,
        "prediction": class_name,
        "plant": plant,
        "disease": disease,
        "class_index": class_index,
        "confidence": confidence,
        "health_index": health_index,
        "raw_probs": [float(x) for x in avg_pred.tolist()],
        "weather": weather_data,
        "created_at": datetime.datetime.utcnow(),
        "cured": False,
        "cure_date": None,
        "metadata": {
            "cnn_model": os.path.basename(CNN_MODEL_PATH),
            "vit_model": os.path.basename(VIT_MODEL_PATH)
        }
    }
    res = predictions_col.insert_one(history_doc)

    # Return clean JSON
    return jsonify({
        "confidence": round(confidence, 2),
        "plant": plant.strip(),
        "disease": disease.strip(),
        "prediction": class_name,
        "health_index": health_index,
        "lat": lat,
        "lon": lon,
        "weather": weather_data,
        "history_id": str(res.inserted_id)
    }), 200
# =======================
# WEATHER ROUTE
# =======================
@app.route("/weather", methods=["GET"])
def weather():
    lat = request.args.get("lat")
    lon = request.args.get("lon")

    if not lat or not lon:
        return jsonify({"error": "lat and lon are required"}), 400

    try:
        lat = float(lat)
        lon = float(lon)
    except ValueError:
        return jsonify({"error": "lat and lon must be numbers"}), 400

    weather_data = get_weather(lat, lon)
    if not weather_data:
        return jsonify({"error": "Unable to fetch weather data"}), 500

    return jsonify({
        "lat": lat,
        "lon": lon,
        "weather": weather_data
    }), 200




@app.route("/history/<history_id>/mark_cured", methods=["POST"])
def mark_cured(history_id):
    user_id = request.form.get("user_id")
    if not user_id:
        return jsonify({"error": "user_id required"}), 400
    notes = request.form.get("notes", None)

    update = {
        "$set": {
            "cured": True,
            "cure_date": datetime.datetime.utcnow(),
            "cure_notes": notes
        }
    }
    res = predictions_col.update_one(
        {"_id": ObjectId(history_id), "user_id": ObjectId(user_id)},
        update
    )
    if res.matched_count == 0:
        return jsonify({"error": "record not found or not authorized"}), 404
    return jsonify({"message": "marked cured"}), 200

@app.route("/stats/cured_count", methods=["GET"])
def cured_count():
    user_id = request.args.get("user_id")
    if not user_id:
        return jsonify({"error": "user_id required"}), 400
    total = predictions_col.count_documents({"user_id": ObjectId(user_id)})
    cured = predictions_col.count_documents({"user_id": ObjectId(user_id), "cured": True})
    not_cured = total - cured
    return jsonify({"total": total, "cured": cured, "not_cured": not_cured}), 200

# =======================
# CHAT ROUTES
# =======================
@app.route("/chat", methods=["POST"])
def save_chat():
    user_id = request.form.get("user_id")
    if not user_id:
        return jsonify({"error": "user_id required"}), 400

    body = request.get_json(force=True)
    messages = body.get("messages", [])
    context_id = body.get("context_id")

    if not messages:
        return jsonify({"error": "messages required"}), 400

    doc = {
        "user_id": ObjectId(user_id),
        "messages": messages,
        "context_id": context_id,
        "created_at": datetime.datetime.utcnow()
    }
    res = chats_col.insert_one(doc)
    return jsonify({"message": "chat saved", "chat_id": str(res.inserted_id)}), 201

@app.route("/chat", methods=["GET"])
def get_chats():
    user_id = request.args.get("user_id")
    if not user_id:
        return jsonify({"error": "user_id required"}), 400
    limit = int(request.args.get("limit", 50))
    docs = chats_col.find({"user_id": ObjectId(user_id)}).sort("created_at", -1).limit(limit)
    out = []
    for d in docs:
        out.append({
            "id": str(d["_id"]),
            "messages": d.get("messages"),
            "context_id": d.get("context_id"),
            "created_at": d.get("created_at")
        })
    return jsonify({"chats": out}), 200

# =======================
# ROOT
# =======================
@app.route('/')
def home():
    return jsonify({
        "message": "Crop Leaf Disease Identification API is running.",
        "notes": "Use /register and /login to obtain user_id, then call endpoints with user_id parameter."
    })

# =======================
# MAIN
# =======================
if __name__ == "__main__":
    app.run(host="0.0.0.0", port=int(os.getenv("PORT", 5000)), debug=False)
