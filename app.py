from flask import Flask, render_template, request
from recommend import recommend_internships
import pandas as pd

app = Flask(__name__)

# Load cities from internships.csv
internships_df = pd.read_csv("internships.csv")
internships_df.columns = internships_df.columns.str.strip()
cities_list = sorted(internships_df['Cities'].dropna().unique().tolist())
job_types_list = sorted(internships_df['Job Type'].dropna().unique().tolist())

@app.route("/")
def home():
    return render_template("index.html", cities=cities_list, job_types=job_types_list)

@app.route('/recommend', methods=['POST'])
def recommend():
    name = request.form.get("name")
    education = request.form.get("education")
    skills = request.form.get("skills")
    sector = request.form.get("sector")
    location = request.form.get("location")

    # Call your recommend_internships function with form data
    results = recommend_internships(
        name=name,
        education=education,
        skills=skills,
        sector=sector,
        location=location
    )
    results = results[:4]

    return render_template('result.html', results=results)

if __name__ == "__main__":
    app.run(debug=True)
