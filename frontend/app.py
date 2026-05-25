import streamlit as st
import requests
import streamlit.components.v1 as components

# 1. BAUHAUS THEME
def inject_bauhaus_theme():
    st.markdown("""
        <style>
        @import url('https://fonts.googleapis.com/css2?family=Outfit:wght@400;500;700;900&display=swap');
        .stApp { background-color: #F0F0F0; font-family: 'Outfit', sans-serif; color: #121212; }
        h1 { font-family: 'Outfit', sans-serif !important; font-weight: 900 !important; font-size: 4rem !important;
             text-transform: uppercase; letter-spacing: -0.05em; color: #121212 !important;
             border-bottom: 4px solid #121212; padding-bottom: 1rem; margin-bottom: 2rem; }
        h3 { font-family: 'Outfit', sans-serif !important; font-weight: 900 !important;
             text-transform: uppercase; color: #121212 !important; font-size: 1.5rem !important; }
        [data-testid="stWidgetLabel"] p { color: #121212 !important; font-family: 'Outfit', sans-serif !important;
             font-weight: 800 !important; font-size: 1.1rem !important; text-transform: uppercase !important; }
        .stTextArea textarea { background-color: white !important; border: 4px solid #121212 !important;
             border-radius: 0px !important; box-shadow: 6px 6px 0px 0px #121212 !important;
             font-family: 'Outfit', sans-serif !important; font-weight: 500 !important;
             color: #121212 !important; padding: 1rem !important; font-size: 1.1rem !important; }
        .stTextArea textarea:focus { box-shadow: 8px 8px 0px 0px #1040C0 !important; border-color: #1040C0 !important; }
        [data-testid="baseButton-secondaryFormSubmit"], .stButton > button {
             background-color: #D02020 !important; border: 4px solid #121212 !important;
             border-radius: 0px !important; box-shadow: 6px 6px 0px 0px #121212 !important;
             padding: 0.75rem 2rem !important; width: 100%; }
        [data-testid="baseButton-secondaryFormSubmit"] p, .stButton > button p {
             color: #FFFFFF !important; font-family: 'Outfit', sans-serif !important;
             font-weight: 900 !important; text-transform: uppercase !important;
             letter-spacing: 0.05em !important; font-size: 1.2rem !important; }
        </style>
    """, unsafe_allow_html=True)

# 2. PAGE CONFIG
st.set_page_config(page_title="Resume Matcher", layout="centered")
inject_bauhaus_theme()

# 3. UI
st.markdown("<h1>SYSTEM: ATS EVALUATOR</h1>", unsafe_allow_html=True)

with st.form("search_form"):
    st.markdown("<h3>TARGET JOB DESCRIPTION</h3>", unsafe_allow_html=True)
    job_description = st.text_area(
        label="JD Input", label_visibility="collapsed",
        placeholder="ENTER TECHNICAL REQUIREMENTS. MINIMUM 20 WORDS.", height=200
    )
    top_k = st.slider("CANDIDATES TO RETRIEVE", min_value=1, max_value=10, value=5)
    submitted = st.form_submit_button("EXECUTE SEARCH")

# 4. API + RENDER
if submitted:
    if len(job_description.split()) < 20:
        st.error("ERROR: DESCRIPTION MUST CONTAIN AT LEAST 20 WORDS.")
    else:
        with st.spinner("ANALYZING VECTORS..."):
            try:
                response = requests.post(
                    "http://localhost:8000/search",
                    json={"job_description": job_description, "top_k": top_k}
                )

                if response.status_code == 200:
                    data = response.json()
                    metrics = data["performance_metrics"]
                    candidates = data["ranked_candidates"]
                    candidates.sort(key=lambda x: x['technical_score'] + x['experience_score'], reverse=True)

                    # Metrics bar
                    st.markdown(
                        f'<div style="background-color:#F0C020;border:4px solid #121212;padding:16px;'
                        f'margin-top:2rem;margin-bottom:2rem;font-weight:900;text-transform:uppercase;'
                        f'font-size:1.1rem;box-shadow:4px 4px 0px 0px #121212;font-family:Outfit,sans-serif;">'
                        f'⏱️ EXECUTION: {metrics["processing_time_ms"]}ms &nbsp;|&nbsp; '
                        f'🔍 RETRIEVED: {metrics["total_retrieved"]} &nbsp;|&nbsp; '
                        f'⚡ SPEED: {metrics["candidates_processed_per_sec"]} / SEC</div>',
                        unsafe_allow_html=True
                    )

                    # Build ALL cards into one big HTML blob and render once
                    all_cards = """
                    <link href="https://fonts.googleapis.com/css2?family=Outfit:wght@400;500;700;900&display=swap" rel="stylesheet">
                    <style>
                        * { font-family: 'Outfit', sans-serif; box-sizing: border-box; }
                        .card { background:white; border:4px solid #121212; box-shadow:8px 8px 0px 0px #121212;
                                padding:24px; margin-bottom:24px; position:relative; }
                        .deco { position:absolute; top:-4px; right:-4px; width:20px; height:20px;
                                background:#F0C020; border:4px solid #121212; }
                        .badge { display:inline-block; font-weight:800; padding:6px 14px;
                                 text-transform:uppercase; font-size:0.9rem; margin-right:8px;
                                 margin-bottom:16px; border:2px solid #121212; }
                        .badge-name { background:#F0C020; color:#121212; }
                        .badge-tech { background:#1040C0; color:white; }
                        .badge-exp  { background:#D02020; color:white; }
                        .card-title { font-weight:900; font-size:1.3rem; text-transform:uppercase;
                                      margin:0 0 8px 0; color:#121212; }
                        .card-meta  { font-weight:700; margin-bottom:16px; color:#121212; font-size:0.95rem; }
                        .card-body  { border-top:4px solid #121212; padding-top:16px;
                                      font-weight:500; line-height:1.6; color:#121212; font-size:0.95rem; }
                    </style>
                    """

                    for idx, candidate in enumerate(candidates, 1):
                        tech_score = candidate['technical_score']
                        exp_score  = candidate['experience_score']
                        meta       = candidate['metadata']
                        name       = candidate.get('candidate_name', f'CANDIDATE #{idx}').upper()
                        category   = meta.get('category', 'ENGINEER').upper()
                        exp_years  = meta.get('experience_years', 0)
                        skills     = ', '.join(meta.get('skills', [])[:6])
                        explanation = candidate['explanation']

                        all_cards += (
                            f'<div class="card">'
                            f'<div class="deco"></div>'
                            f'<span class="badge badge-name">{name}</span>'
                            f'<span class="badge badge-tech">TECH: {tech_score}/100</span>'
                            f'<span class="badge badge-exp">EXP: {exp_score}/100</span>'
                            f'<p class="card-title">{category}</p>'
                            f'<p class="card-meta">EXPERIENCE: {exp_years} YEARS &nbsp;|&nbsp; SKILLS: {skills}</p>'
                            f'<div class="card-body">{explanation}</div>'
                            f'</div>'
                        )

                    # This bypasses Streamlit's markdown parser completely
                    components.html(all_cards, height=400 * len(candidates), scrolling=True)

                else:
                    st.error(f"API ERROR: {response.text}")

            except Exception as e:
                st.error(f"CONNECTION ERROR: IS THE FASTAPI SERVER RUNNING? ({str(e)})")