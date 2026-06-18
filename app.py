import clip
import torch
import numpy as np
import requests
from io import BytesIO
from PIL import Image
from flask import Flask, request, jsonify

app = Flask(__name__)

device = "cuda" if torch.cuda.is_available() else "cpu"
model, preprocess = clip.load("ViT-B/32", device=device)

product_vectors = []
product_ids = []


def normalize(x):
    return x / (np.linalg.norm(x) + 1e-10)


@app.route("/")
def home():
    return "CLIP Running OK"


# ================= ADD PRODUCT =================
@app.route("/add-product", methods=["POST"])
def add_product():
    try:
        product_id = request.form.get("product_id")
        image_url = request.form.get("image_url")

        if not product_id:
            return jsonify({"success": False, "error": "product_id missing"})

        if image_url:
            img = Image.open(BytesIO(requests.get(image_url).content)).convert("RGB")
        else:
            img = Image.open(request.files["image"]).convert("RGB")

        img = preprocess(img).unsqueeze(0).to(device)

        with torch.no_grad():
            vec = model.encode_image(img).cpu().numpy()[0]

        vec = normalize(vec)

        product_vectors.append(vec)
        product_ids.append(product_id)

        print("Added:", product_id, "Total:", len(product_ids))

        return jsonify({"success": True})

    except Exception as e:
        return jsonify({"success": False, "error": str(e)})


# ================= SEARCH =================
@app.route("/search", methods=["POST"])
def search():
    try:
        img = Image.open(request.files["image"]).convert("RGB")
        img = preprocess(img).unsqueeze(0).to(device)

        with torch.no_grad():
            query = model.encode_image(img).cpu().numpy()[0]

        query = normalize(query)

        if len(product_vectors) == 0:
            return jsonify({"success": True, "products": []})

        scores = [float(np.dot(query, v)) for v in product_vectors]

        top = np.argsort(scores)[::-1][:5]

        results = [product_ids[i] for i in top]

        print("SEARCH RESULTS:", results)

        return jsonify({
            "success": True,
            "products": results
        })

    except Exception as e:
        return jsonify({"success": False, "error": str(e)})


if __name__ == "__main__":
    app.run(port=5001, debug=True)