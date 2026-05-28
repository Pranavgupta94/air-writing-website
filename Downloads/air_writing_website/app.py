from flask import Flask, request, jsonify
from flask_cors import CORS
import numpy as np
import cv2
import base64
from tensorflow.keras.models import load_model

app = Flask(__name__)

CORS(app)

# Load Models
alpha_model = load_model("bModel.h5")
num_model = load_model("bestmodel.h5")

AlphaLABELS = {
    0:'a',1:'b',2:'c',3:'d',4:'e',
    5:'f',6:'g',7:'h',8:'i',9:'j',
    10:'k',11:'l',12:'m',13:'n',
    14:'o',15:'p',16:'q',17:'r',
    18:'s',19:'t',20:'u',21:'v',
    22:'w',23:'x',24:'y',25:'z',
    26:''
}

NumLABELS = {
    0:'0',1:'1',2:'2',3:'3',4:'4',
    5:'5',6:'6',7:'7',8:'8',9:'9'
}

@app.route("/")
def home():
    return "Backend Running"

@app.route("/predict", methods=["POST"])
def predict():

    data = request.json

    image_data = data["image"]
    mode = data["mode"]

    encoded = image_data.split(",")[1]

    nparr = np.frombuffer(
        base64.b64decode(encoded),
        np.uint8
    )

    img = cv2.imdecode(nparr, cv2.IMREAD_GRAYSCALE)

    img = cv2.resize(img, (28, 28))

    img = img / 255.0

    img = img.reshape(1, 28, 28, 1)

    if mode == "alpha":

        prediction = alpha_model.predict(img)

        label = AlphaLABELS[np.argmax(prediction)]

    else:

        prediction = num_model.predict(img)

        label = NumLABELS[np.argmax(prediction)]

    return jsonify({
        "prediction": label
    })

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000)