from flask import Flask, render_template, request
import joblib

app = Flask(__name__)
model = joblib.load('pipeline.pkl')

# Cluster descriptions
cluster_labels = {
    0: "High spenders, loyal customers",
    1: "Budget-conscious, average visits",
    2: "Low spenders, infrequent shoppers"
}

@app.route("/", methods=["GET", "POST"])
def index():
    if request.method == "POST":
        try:
            features = [
                float(request.form['visits_per_month']),
                float(request.form['avg_monthly_spend']),
                float(request.form['categories_visited']),
                float(request.form['discount_usage']),
                float(request.form['loyalty_score'])
            ]
            prediction = model.predict([features])[0]
            label = cluster_labels.get(prediction, "Unknown group")
            return render_template("index.html", cluster=prediction, label=label)
        except Exception as e:
            return f"Error: {e}"
    return render_template("index.html")
    
if __name__ == "__main__":
    app.run(debug=True)

