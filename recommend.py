import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# Load internships data
internships_df = pd.read_csv("internships.csv")
internships_df.columns = internships_df.columns.str.strip()

def recommend_internships(name, education, skills, sector, location):
    """
    name: string, candidate's name
    education: string, candidate's education details
    skills: string, comma-separated skills
    sector: string, candidate's desired sector
    location: string, candidate's desired location
    """
    # Combine relevant columns for matching
    internships_df['combined'] = (
        internships_df['Job Type'].astype(str) + ' ' +
        internships_df['Job Title'].astype(str) + ' ' +
        internships_df['Cities'].astype(str) + ' ' +
        internships_df['States'].astype(str)
    )

    # User input combined string
    user_profile = f"{sector} {skills} {location}"

    # Vectorize
    vectorizer = TfidfVectorizer()
    vectors = vectorizer.fit_transform(internships_df['combined'].tolist() + [user_profile])
    cosine_sim = cosine_similarity(vectors[-1], vectors[:-1]).flatten()

    # Get top 5 indices
    top_indices = cosine_sim.argsort()[-5:][::-1]

    # Prepare results
    results = []
    for idx in top_indices:
        row = internships_df.iloc[idx]
        match_percent = round(cosine_sim[idx] * 100, 2)
        results.append({
            'Job Title': row['Job Title'],
            'Company Name': row['Company Name'],
            'Job Type': row['Job Type'],
            'Cities': row['Cities'],
            'States': row['States'],
            'Stipend': row['Stipend'],
            'Duration': row['Duration'],
            'Start Date': row['Start Date'],
            'Last Date': row['Late date to apply'],
            'Match': f"{match_percent}%"  # Match percentage
        })
    return results
