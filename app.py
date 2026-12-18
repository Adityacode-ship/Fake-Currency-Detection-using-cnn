from datetime import datetime
import base64
import os

import cv2
from flask import Flask, jsonify, render_template, request, send_file
from flask_cors import CORS
import numpy as np
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.platypus import Image as ReportImage, Paragraph, SimpleDocTemplate, Spacer
from tensorflow.keras.models import load_model
from werkzeug.utils import secure_filename

app = Flask(__name__)
CORS(app)

# Configuration
UPLOAD_FOLDER = 'uploads'
REPORTS_FOLDER = 'reports'
os.makedirs(UPLOAD_FOLDER, exist_ok=True)
os.makedirs(REPORTS_FOLDER, exist_ok=True)

app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER
app.config['MAX_CONTENT_LENGTH'] = 16 * 1024 * 1024  # 16MB max file size

# Global model variable (load once at startup)
model = None


def load_detection_model():
    """Load the trained model."""
    global model
    try:
        model_path = 'model.keras'
        model = load_model(model_path)
        print(f"Model loaded successfully from {model_path}")
        return True
    except Exception as e:
        print(f"Error loading model: {e}")
        return False


# Call at module level so Gunicorn and local Flask both load the model once
load_detection_model()


def preprocess_image(image_bgr):
    """Resize & normalize for the model."""
    image = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
    image = cv2.resize(image, (224, 224))
    image = image / 255.0
    return np.expand_dims(image, axis=0).astype(np.float32)


def predict_currency(image_bgr):
    """Return the probability of Fake currency (0–1)."""
    if model is None:
        raise RuntimeError("Model not loaded")

    processed = preprocess_image(image_bgr)
    pred = model.predict(processed, verbose=0)
    return float(pred[0][0])


def currency_prediction_majority(image_path, threshold=0.4):
    """Rotate image and predict with majority vote."""
    image_bgr = cv2.imread(image_path)
    if image_bgr is None:
        raise FileNotFoundError(f"Image not found: {image_path}")

    rotations = {
        "0°": image_bgr,
        "90°": cv2.rotate(image_bgr, cv2.ROTATE_90_CLOCKWISE),
        "180°": cv2.rotate(image_bgr, cv2.ROTATE_180),
        "270°": cv2.rotate(image_bgr, cv2.ROTATE_90_COUNTERCLOCKWISE),
    }

    rotation_scores = {}
    rotation_labels = {}

    for angle, img in rotations.items():
        score = predict_currency(img)
        label = "Fake Currency" if score >= threshold else "Real Currency"
        rotation_scores[angle] = score
        rotation_labels[angle] = label

    # Majority vote (breaks 2-2 tie using average score against threshold)
    fake_votes = sum(1 for lbl in rotation_labels.values() if lbl == "Fake Currency")
    real_votes = len(rotation_labels) - fake_votes
    avg_score = float(np.mean(list(rotation_scores.values())))

    if fake_votes > real_votes:
        final_label = "Fake Currency"
    elif real_votes > fake_votes:
        final_label = "Real Currency"
    else:
        final_label = "Fake Currency" if avg_score >= threshold else "Real Currency"

    return final_label, rotation_scores, rotation_labels, fake_votes, real_votes, avg_score


def generate_pdf_report(image_path, final_label, scores, labels, fake_votes, real_votes):
    """Generate PDF report."""
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    report_filename = f"currency_report_{timestamp}.pdf"
    report_path = os.path.join(REPORTS_FOLDER, report_filename)

    doc = SimpleDocTemplate(report_path, pagesize=letter)
    styles = getSampleStyleSheet()
    story = []

    story.append(Paragraph("Currency Authentication Report", styles['Title']))
    story.append(Spacer(1, 12))

    story.append(
        Paragraph(f"Generated on: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}", styles['Normal'])
    )
    story.append(Spacer(1, 12))

    color = "red" if final_label == "Fake Currency" else "green"
    story.append(
        Paragraph(f'<font color="{color}">RESULT: {final_label}</font>', styles['Heading2'])
    )
    story.append(Spacer(1, 12))

    story.append(
        Paragraph(f"Vote Summary: Fake votes: {fake_votes}, Real votes: {real_votes}", styles['Normal'])
    )
    story.append(Spacer(1, 12))

    scores_text = "Detailed Scores by Rotation:<br/><br/>"
    for angle, score in scores.items():
        scores_text += f"{angle}: Score {score:.3f} → {labels[angle]}<br/>"

    story.append(Paragraph(scores_text, styles['Normal']))
    story.append(Spacer(1, 12))

    try:
        story.append(ReportImage(image_path, width=3 * inch, height=3 * inch))
    except Exception:
        pass

    doc.build(story)
    return report_filename


@app.route('/')
def index():
    return render_template('index.html')


@app.route('/predict', methods=['POST'])
def predict():
    filepath = None
    try:
        if 'file' not in request.files:
            return jsonify({'error': 'No file uploaded'}), 400

        file = request.files['file']
        if file.filename == '':
            return jsonify({'error': 'No file selected'}), 400

        safe_name = secure_filename(file.filename)
        if not safe_name.lower().endswith(('.png', '.jpg', '.jpeg')):
            return jsonify({'error': 'Invalid file type. Please upload PNG, JPG, or JPEG'}), 400

        # Save uploaded file
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = f"upload_{timestamp}_{safe_name}"
        filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
        file.save(filepath)

        # Convert image to base64 for frontend display
        with open(filepath, 'rb') as img_file:
            img_base64 = base64.b64encode(img_file.read()).decode('utf-8')

        # Make prediction
        final_label, scores, labels, fake_votes, real_votes, avg_score = (
            currency_prediction_majority(filepath, threshold=0.4)
        )

        # Generate PDF report
        report_filename = generate_pdf_report(
            filepath, final_label, scores, labels, fake_votes, real_votes
        )

        # Align confidence with the predicted class
        confidence = (avg_score if final_label == "Fake Currency" else 1 - avg_score) * 100

        return jsonify({
            'final_label': final_label,
            'confidence': round(confidence, 1),
            'fake_votes': fake_votes,
            'real_votes': real_votes,
            'rotation_scores': scores,
            'rotation_labels': labels,
            'image_base64': img_base64,
            'report_filename': report_filename,
            'average_score': round(avg_score, 3),
        })

    except Exception as e:
        return jsonify({'error': str(e)}), 500

    finally:
        if filepath and os.path.exists(filepath):
            os.remove(filepath)


@app.route('/download_report/<filename>')
def download_report(filename):
    safe_name = secure_filename(filename)
    report_path = os.path.join(REPORTS_FOLDER, safe_name)
    if not os.path.exists(report_path):
        return jsonify({'error': 'Report not found'}), 404
    return send_file(report_path, as_attachment=True)


if __name__ == '__main__':
    print("Starting Currency Detection Flask App...")
    print("Server starting on http://localhost:5000")
    app.run(debug=True, host='0.0.0.0', port=5000)
