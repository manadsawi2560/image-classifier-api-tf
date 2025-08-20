from flask import Flask, request, jsonify
from flask_cors import CORS
from model_class import load_model, predict_topk, read_image_from_request

app = Flask(__name__)
CORS(app)

# โหลดโมเดลครั้งเดียวตอนสตาร์ท
model, input_size = load_model()

@app.route("/health", methods=["GET"])
def health():
    return {"status": "ok"}

@app.route("/predict", methods=["POST"])
def predict():
    try:
        image = read_image_from_request(request)
        if image is None:
            return jsonify({"error": "No image provided. Use form-data 'file' or JSON {'image_base64': ...}"}), 400
        
        topk = int(request.args.get("topk", 5))
        results = predict_topk(model, image, input_size=input_size, topk=topk)
        return jsonify({"topk": results})
    except Exception as e:
        return jsonify({"error": str(e)}), 500
    
if __name__ == "__main__":
    app.run(host="0.0.0.0", port=8000, debug=True)