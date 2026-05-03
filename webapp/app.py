from flask import Flask, request, jsonify
import torch
import numpy as np
from transformers import RobertaTokenizer
import onnxruntime as ort

app = Flask(__name__)
tokenizer = RobertaTokenizer.from_pretrained("roberta-base")
session = ort.InferenceSession("model.onnx")

@app.route("/predict", methods=["POST"])
def predict():
 data = request.get_json()
 text = data.get("text", "")
 inputs = tokenizer.encode_plus(text, return_tensors="np")
 ort_inputs = {session.get_inputs()[0].name: inputs['input_ids'],
               session.get_inputs()[1].name: inputs['attention_mask']}
 outputs = session.run(None, ort_inputs)
 prediction = np.argmax(outputs[0])
 result = {"positive": bool(prediction)}
 return jsonify(result)

if __name__ == "__main__":
 app.run(host="0.0.0.0", port=5000)