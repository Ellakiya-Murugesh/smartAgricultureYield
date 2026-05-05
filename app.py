"""
Smart Agriculture Flask API
Endpoints:
  GET  /               -> index.html
  POST /predict        -> crop prediction + yield
  GET  /results        -> model comparison data
  GET  /images/<name>  -> serve chart images
"""

import os, pickle, time, sqlite3
from datetime import datetime
import numpy as np
from flask import Flask, request, jsonify, render_template, send_from_directory
from flask_cors import CORS

def init_db():
    conn = sqlite3.connect('database.db')
    c = conn.cursor()
    c.execute('''
        CREATE TABLE IF NOT EXISTS history (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            timestamp TEXT,
            soil_type TEXT,
            ph REAL,
            rainfall REAL,
            temperature REAL,
            humidity REAL,
            land_area REAL,
            best_crop TEXT,
            yield_lwr REAL,
            est_profit REAL
        )
    ''')
    c.execute('''
        CREATE TABLE IF NOT EXISTS users (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            username TEXT UNIQUE,
            password TEXT,
            location TEXT DEFAULT 'Not Set',
            farm_area REAL DEFAULT 0.0,
            primary_soil TEXT DEFAULT 'Loam',
            joined_date TEXT
        )
    ''')
    conn.commit()
    conn.close()

# Initialize DB when module loads
init_db()


# ─── Load model bundle ───
MODEL_PATH = 'model.pkl'
with open(MODEL_PATH, 'rb') as f:
    bundle = pickle.load(f)

classifier      = bundle['classifier']
scaler_class    = bundle['scaler_class']
soil_encoder    = bundle['soil_encoder']
crop_encoder    = bundle['crop_encoder']
kmeans          = bundle['kmeans']
scaler_reg      = bundle['scaler_reg']
lr_ref          = bundle['lr_ref']
crop_classes    = bundle['crop_classes']
soil_classes    = bundle['soil_classes']
all_results     = bundle['all_results']
best_model_name = bundle['best_model_name']
best_accuracy   = bundle['best_accuracy']
lwr_X           = bundle['lwr_X']
lwr_y           = bundle['lwr_y']
lwr_tau         = bundle['lwr_tau']

# Rebuild LWR predict function inline (avoids pickling class)
def lwr_predict_one(x_query, X_tr, y_tr, tau):
    diff    = X_tr - x_query
    dist_sq = np.sum(diff ** 2, axis=1)
    w       = np.maximum(np.exp(-dist_sq / (2 * tau ** 2)), 1e-8)
    W       = np.diag(w)
    X_b     = np.column_stack([np.ones(len(X_tr)), X_tr])
    x_b     = np.hstack([[1.0], x_query])
    A = X_b.T @ W @ X_b + 1e-6 * np.eye(X_b.shape[1])
    b = X_b.T @ W @ y_tr
    try:
        theta = np.linalg.solve(A, b)
    except np.linalg.LinAlgError:
        theta = np.linalg.pinv(A) @ b
    return float(x_b @ theta)

# Crop-specific info
CROP_INFO = {
    'Rice':      {'icon': '🌾', 'color': '#f59e0b', 'tip': 'Maintain waterlogged conditions; pH 5.5–7.0'},
    'Wheat':     {'icon': '🌾', 'color': '#d97706', 'tip': 'Cool climate preferred; irrigate at critical stages'},
    'Maize':     {'icon': '🌽', 'color': '#f59e0b', 'tip': 'Warm weather crop; needs deep loamy soil'},
    'Sugarcane': {'icon': '🌿', 'color': '#10b981', 'tip': 'Requires long growing season and high water'},
    'Cotton':    {'icon': '🌸', 'color': '#e879f9', 'tip': 'Warm semi-arid climate; deep black cotton soil ideal'},
    'Soybean':   {'icon': '🟢', 'color': '#84cc16', 'tip': 'Nitrogen-fixing legume; pH 6.0–7.0'},
    'Groundnut': {'icon': '🥜', 'color': '#d97706', 'tip': 'Sandy loam soil; well-drained fields'},
    'Tomato':    {'icon': '🍅', 'color': '#ef4444', 'tip': 'Regular irrigation; avoid waterlogging'},
    'Banana':    {'icon': '🍌', 'color': '#facc15', 'tip': 'Tropical crop; needs high humidity and warmth'},
    'Coffee':    {'icon': '☕', 'color': '#92400e', 'tip': 'Shade-grown at altitude; acidic soil'},
    'Mango':     {'icon': '🥭', 'color': '#f97316', 'tip': 'Tropical perennial; needs dry spell for flowering'},
    'Coconut':   {'icon': '🥥', 'color': '#65a30d', 'tip': 'Coastal crop; salt-tolerant and drought-resistant'},
}

# ─── Flask app ───
app = Flask(__name__, template_folder='templates', static_folder='static')
CORS(app)

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/images/<path:filename>')
def serve_image(filename):
    return send_from_directory('static/images', filename)

@app.route('/predict', methods=['POST'])
def predict():
    try:
        data = request.get_json(force=True)
        soil_type   = str(data.get('soil_type', 'Loam')).strip()
        ph          = float(data.get('ph', 6.5))
        rainfall    = float(data.get('rainfall', 100))
        temperature = float(data.get('temperature', 25))
        humidity    = float(data.get('humidity', 65))
        land_area   = float(data.get('land_area', 10))

        # Validate soil type
        if soil_type not in soil_classes:
            return jsonify({'error': f'Unknown soil type: {soil_type}'}), 400

        # Encode soil
        soil_enc = soil_encoder.transform([soil_type])[0]

        # Build classification feature vector
        x_class = np.array([[soil_enc, ph, rainfall, temperature, humidity]])
        x_class_sc = scaler_class.transform(x_class)

        # Add cluster feature
        cluster = int(kmeans.predict(x_class_sc)[0])
        x_cls_km = np.column_stack([x_class_sc, [[cluster]]])

        # ── Predict TOP 3 crops (all classifiers) ──
        if hasattr(classifier, 'predict_proba'):
            proba = classifier.predict_proba(x_cls_km)[0]
            top3_idx  = np.argsort(proba)[::-1][:3]
            top3_crops = [
                {'crop': crop_classes[i], 'confidence': round(float(proba[i])*100, 1),
                 **CROP_INFO.get(crop_classes[i], {'icon':'🌱','color':'#10b981','tip':''})}
                for i in top3_idx
            ]
        else:
            pred_idx = int(classifier.predict(x_cls_km)[0])
            top3_crops = [{'crop': crop_classes[pred_idx], 'confidence': 100.0,
                           **CROP_INFO.get(crop_classes[pred_idx], {'icon':'🌱','color':'#10b981','tip':''})}]

        best_crop = top3_crops[0]['crop']
        best_crop_enc = int(crop_encoder.transform([best_crop])[0])

        # ── Yield prediction via LWR ──
        x_reg = np.array([[soil_enc, ph, rainfall, temperature, humidity, land_area, best_crop_enc]])
        x_reg_sc = scaler_reg.transform(x_reg)[0]
        lwr_yield = lwr_predict_one(x_reg_sc, lwr_X, lwr_y, lwr_tau)
        lwr_yield = float(np.clip(lwr_yield, 0.5, 12.0))

        # Also get LR yield for comparison
        lr_yield = float(np.clip(lr_ref.predict(x_reg_sc.reshape(1, -1))[0], 0.5, 12.0))

        # Estimated profit (simple: yield * land_area * ~price)
        PRICE_PER_TONNE = {
            'Rice': 15000, 'Wheat': 12000, 'Maize': 10000, 'Sugarcane': 3000,
            'Cotton': 55000, 'Soybean': 35000, 'Groundnut': 45000,
            'Tomato': 20000, 'Banana': 18000, 'Coffee': 200000,
            'Mango': 30000, 'Coconut': 15000,
        }
        price   = PRICE_PER_TONNE.get(best_crop, 20000)
        profit  = round(lwr_yield * land_area * price)

        # Save to history
        try:
            conn = sqlite3.connect('database.db')
            c = conn.cursor()
            c.execute('''
                INSERT INTO history (timestamp, soil_type, ph, rainfall, temperature, humidity, land_area, best_crop, yield_lwr, est_profit)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ''', (datetime.now().strftime("%Y-%m-%d %H:%M:%S"), soil_type, ph, rainfall, temperature, humidity, land_area, best_crop, round(lwr_yield, 3), profit))
            conn.commit()
            conn.close()
        except Exception as db_e:
            print("DB Error:", db_e)

        return jsonify({
            'success': True,
            'top3_crops': top3_crops,
            'best_crop':  best_crop,
            'cluster':    cluster,
            'yield_lwr':  round(lwr_yield, 3),
            'yield_lr':   round(lr_yield,  3),
            'land_area':  land_area,
            'total_yield': round(lwr_yield * land_area, 2),
            'est_profit': profit,
            'best_model': best_model_name,
            'best_accuracy': best_accuracy,
            'crop_info': CROP_INFO.get(best_crop, {'icon':'🌱','color':'#10b981','tip':''}),
        })

    except Exception as e:
        import traceback
        return jsonify({'error': str(e), 'trace': traceback.format_exc()}), 500


@app.route('/results', methods=['GET'])
def results():
    return jsonify({
        'best_model': best_model_name,
        'best_accuracy': best_accuracy,
        'all_results': all_results,
        'soil_types': soil_classes,
        'crop_classes': crop_classes,
    })


@app.route('/api/history', methods=['GET'])
def get_history():
    try:
        conn = sqlite3.connect('database.db')
        conn.row_factory = sqlite3.Row
        c = conn.cursor()
        c.execute('SELECT * FROM history ORDER BY id DESC LIMIT 50')
        rows = c.fetchall()
        conn.close()
        return jsonify([dict(ix) for ix in rows])
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/api/register', methods=['POST'])
def register():
    try:
        data = request.get_json(force=True)
        username = data.get('username')
        password = data.get('password')
        if not username or not password:
            return jsonify({'error': 'Username and password required'}), 400
        
        joined = datetime.now().strftime("%Y-%m-%d")
        conn = sqlite3.connect('database.db')
        c = conn.cursor()
        try:
            c.execute('INSERT INTO users (username, password, joined_date) VALUES (?, ?, ?)', (username, password, joined))
            conn.commit()
            user_id = c.lastrowid
        except sqlite3.IntegrityError:
            conn.close()
            return jsonify({'error': 'Username already exists'}), 400
        conn.close()
        return jsonify({'success': True, 'user_id': user_id, 'username': username})
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/api/login', methods=['POST'])
def login():
    try:
        data = request.get_json(force=True)
        username = data.get('username')
        password = data.get('password')
        conn = sqlite3.connect('database.db')
        conn.row_factory = sqlite3.Row
        c = conn.cursor()
        c.execute('SELECT * FROM users WHERE username = ? AND password = ?', (username, password))
        user = c.fetchone()
        conn.close()
        if user:
            return jsonify({'success': True, 'user': dict(user)})
        return jsonify({'error': 'Invalid credentials'}), 401
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/api/profile/<username>', methods=['GET', 'PUT'])
def profile(username):
    try:
        conn = sqlite3.connect('database.db')
        conn.row_factory = sqlite3.Row
        c = conn.cursor()
        
        if request.method == 'GET':
            c.execute('SELECT * FROM users WHERE username = ?', (username,))
            user = c.fetchone()
            conn.close()
            if user:
                return jsonify({'success': True, 'user': dict(user)})
            return jsonify({'error': 'User not found'}), 404
            
        if request.method == 'PUT':
            data = request.get_json(force=True)
            location = data.get('location')
            farm_area = data.get('farm_area')
            primary_soil = data.get('primary_soil')
            c.execute('''
                UPDATE users 
                SET location = ?, farm_area = ?, primary_soil = ? 
                WHERE username = ?
            ''', (location, farm_area, primary_soil, username))
            conn.commit()
            conn.close()
            return jsonify({'success': True})
    except Exception as e:
        return jsonify({'error': str(e)}), 500

if __name__ == '__main__':
    print(f"[INFO] Best model: {best_model_name} ({best_accuracy}%)")
    print("[INFO] Starting Flask server on http://127.0.0.1:5000")
    app.run(debug=True, host='0.0.0.0', port=5000)
