import os
import pickle
from pathlib import Path

import pandas as pd
from flask import Flask, jsonify, render_template_string, request

app = Flask(__name__)

with open(Path(__file__).with_name("knnregression.pkl"), "rb") as f:
    model = pickle.load(f)

# column name: (label, min, max, step, default)
FIELDS = {
    "Square_Footage": ("Square footage", 503, 4999, 1, 2500),
    "Num_Bedrooms": ("Bedrooms", 1, 5, 1, 3),
    "Num_Bathrooms": ("Bathrooms", 1, 3, 1, 2),
    "Year_Built": ("Year built", 1950, 2022, 1, 1995),
    "Lot_Size": ("Lot size", 0.52, 4.98, 0.01, 2.5),
    "Garage_Size": ("Garage spaces", 0, 2, 1, 1),
    "Neighborhood_Quality": ("Neighbourhood quality (1–10)", 1, 10, 1, 5),
}

PAGE = """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>House Price Estimator</title>
<link href="https://fonts.googleapis.com/css2?family=Sora:wght@400;600;700&display=swap" rel="stylesheet">
<style>
:root{--ink:#12343b;--teal:#0f766e;--sand:#fbbf24;--bg:#ecf5f3}
*{box-sizing:border-box}
body{margin:0;font-family:Sora,sans-serif;background:var(--bg);color:var(--ink)}
header{background:var(--ink);color:#fff;padding:40px 16px 90px}
.wrap{max-width:1000px;margin:auto}
h1{margin:0 0 8px;font-size:clamp(1.6rem,4vw,2.4rem)}
header p{margin:0;color:#a7d8d0}
main{display:grid;grid-template-columns:1.2fr 1fr;gap:20px;margin-top:-55px;padding:0 16px 40px}
form,aside{background:#fff;border-radius:16px;padding:26px;box-shadow:0 12px 30px #12343b1c;min-width:0}
label{display:block;font-weight:600;font-size:.85rem;margin-bottom:22px}
output{float:right;color:var(--teal)}
input{width:100%;margin-top:10px;accent-color:var(--teal)}
button{width:100%;border:0;border-radius:10px;padding:15px;background:var(--sand);color:var(--ink);font:700 1rem Sora,sans-serif;cursor:pointer}
button:hover{filter:brightness(.94)}
button:focus-visible{outline:3px solid var(--ink);outline-offset:2px}
aside{align-self:start;position:sticky;top:16px}
h2{font-size:.95rem;margin:0}
#price{font-size:clamp(2rem,5vw,3rem);font-weight:700;color:var(--teal);margin:8px 0 24px}
ul{list-style:none;padding:0;margin:14px 0 0}
li{margin-bottom:14px;font-size:.8rem}
li b{float:right}
.bar{height:8px;border-radius:4px;background:var(--teal);margin-top:6px;transition:width .4s}
@media(max-width:760px){main{grid-template-columns:1fr}aside{position:static}}
</style>
</head>
<body>
<header><div class="wrap">
  <h1>House Price Estimator</h1>
  <p>Describe a house to get a price based on the {{ k }} most similar houses.</p>
</div></header>
<main class="wrap">
  <form id="form">
    {% for name, f in fields.items() %}
    <label>{{ f[0] }} <output>{{ f[4] }}</output>
      <input type="range" name="{{ name }}" min="{{ f[1] }}" max="{{ f[2] }}" step="{{ f[3] }}" value="{{ f[4] }}">
    </label>
    {% endfor %}
    <button>Estimate price</button>
  </form>
  <aside aria-live="polite">
    <h2>Estimated price</h2>
    <div id="price">—</div>
    <h2>Similar houses used</h2>
    <ul id="list"><li>Select Estimate price to see them.</li></ul>
  </aside>
</main>
<script>
const form = document.getElementById('form');
const price = document.getElementById('price'), list = document.getElementById('list');
const fmt = n => Math.round(n).toLocaleString('en-US');

form.addEventListener('input', e => {
  e.target.parentElement.querySelector('output').textContent = e.target.value;
  price.textContent = '—';
  list.innerHTML = '<li>Select Estimate price to update.</li>';
});
form.addEventListener('submit', async e => {
  e.preventDefault();
  price.textContent = '…';
  try {
    const res = await fetch('/predict', {method: 'POST', body: new FormData(form)});
    const data = await res.json();
    if (!res.ok) throw new Error(data.error);
    price.textContent = fmt(data.price);
    const top = Math.max(...data.neighbors.map(n => n.price));
    list.innerHTML = data.neighbors.map(n =>
      `<li>${fmt(n.sqft)} sq ft, built ${n.year}<b>${fmt(n.price)}</b>
       <div class="bar" style="width:${n.price / top * 100}%"></div></li>`).join('');
  } catch (err) {
    price.textContent = '—';
    list.innerHTML = '<li>Could not estimate. Please try again.</li>';
  }
});
</script>
</body>
</html>"""


@app.route("/")
def home():
    return render_template_string(PAGE, fields=FIELDS, k=model.n_neighbors)


@app.route("/predict", methods=["POST"])
def predict():
    row = {}
    for name, (_, low, high, _, _) in FIELDS.items():
        try:
            value = float(request.form[name])
        except (KeyError, ValueError):
            return jsonify(error=f"Invalid value for {name}"), 400
        if not low <= value <= high:
            return jsonify(error=f"{name} is out of range"), 400
        row[name] = value

    X = pd.DataFrame([row], columns=model.feature_names_in_)
    _, indices = model.kneighbors(X)
    neighbors = [
        {"sqft": float(model._fit_X[i][0]), "year": int(model._fit_X[i][3]),
         "price": float(model._y[i])}
        for i in indices[0]
    ]
    return jsonify(price=float(model.predict(X)[0]), neighbors=neighbors)


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=int(os.environ.get("PORT", 5000)))