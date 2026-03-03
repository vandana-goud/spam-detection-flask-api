from flask import Flask, render_template, request, jsonify
import joblib

app = Flask(__name__)

# Load model & vectorizer once
model = joblib.load("model.pkl")
vectorizer = joblib.load("vectorizer.pkl")

@app.route('/')
def home():
    return render_template('home.html')

@app.route('/predict', methods=['POST'])
def predict():
    message = request.form['message']
    data = [message]
    vect = vectorizer.transform(data)
    prediction = model.predict(vect)[0]
    return render_template('result.html', prediction=prediction)

# 🔥 New JSON API endpoint
@app.route('/api/predict', methods=['POST'])
def api_predict():
    data = request.get_json()
    text = data.get("text", "")
    vect = vectorizer.transform([text])
    prediction = int(model.predict(vect)[0])
    return jsonify({"prediction": prediction})

if __name__ == '__main__':
    app.run(debug=True)