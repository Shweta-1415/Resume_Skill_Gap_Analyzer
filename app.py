import streamlit as st
import pandas as pd
import pickle
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
import re
import string
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
import nltk
from reportlab.lib.pagesizes import letter
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer
from reportlab.lib.styles import getSampleStyleSheet
import io
import plotly.express as px
import plotly.graph_objects as go
import joblib
import PyPDF2
import docx
from streamlit_option_menu import option_menu

def generate_tailored_resume(resume_text, job, matched_skills):
    """Generate a tailored resume draft for a selected job."""
    job_title = job.get('Job Title', 'N/A')
    company = job.get('company', 'N/A')
    job_desc = job.get('description', job.get('job_description', ''))
    keywords = ', '.join(matched_skills)
    tailored_intro = (
        f"Resume tailored for: {job_title} at {company}\n\n"
        f"Summary:\n"
        f"Experienced professional with proven skills in {keywords}.\n"
        f"Seeking to contribute to {company} as a {job_title}.\n\n"
        f"Relevant Experience & Skills:\n"
        f"{keywords}\n\n"
        f"---\n"
    )
    # Optionally, highlight keywords in the resume
    highlighted_resume = resume_text
    for skill in matched_skills:
        highlighted_resume = re.sub(f"(?i)({re.escape(skill)})", r"**\1**", highlighted_resume)
    return tailored_intro + highlighted_resume

def compute_features(resume_text, jobs_df, vectorizer):
    # Vectorize resume and jobs
    resume_vec = vectorizer.transform([resume_text])
    job_vecs = vectorizer.transform(jobs_df['combined'])

    # tfidf_sim: Cosine similarity between resume and each job
    tfidf_sim = cosine_similarity(resume_vec, job_vecs).flatten()

    # skill_overlap: Overlap between resume and job skills
    resume_tokens = set(resume_text.lower().split())
    skill_overlap = []
    title_match = []
    for _, row in jobs_df.iterrows():
        job_skills = set(row['skills'].lower().split())
        job_title = set(row['Job Title'].lower().split())
        skill_overlap.append(len(resume_tokens & job_skills))
        title_match.append(len(resume_tokens & job_title))

    features = pd.DataFrame({
        'tfidf_sim': tfidf_sim,
        'skill_overlap': skill_overlap,
        'title_match': title_match
    })
    return features

@st.cache_resource
def download_nltk_data():
    try:
        nltk.data.find('tokenizers/punkt')
    except LookupError:
        nltk.download('punkt')
    
    try:
        nltk.data.find('corpora/stopwords')
    except LookupError:
        nltk.download('stopwords')
    
    try:
        nltk.data.find('corpora/wordnet')
    except LookupError:
        nltk.download('wordnet')

download_nltk_data()

@st.cache_resource
def load_models_and_data():
    """Load the trained model, vectorizer, and job dataset"""
    try:
        model = None
        vectorizer = None
        
        try:
            model = joblib.load('best_model.pkl')
        except:
            pass
        
        try:
            vectorizer = joblib.load('tfidf_vectorizer.pkl')
        except:
            pass
        
        if model is None:
            for protocol in [None, 4, 3, 2]:
                try:
                    with open('best_model.pkl', 'rb') as f:
                        if protocol is None:
                            model = pickle.load(f)
                        else:
                            model = pickle.load(f, encoding='latin1')
                    break
                except Exception as e:
                    continue
        
        if vectorizer is None:
            for protocol in [None, 4, 3, 2]:
                try:
                    with open('tfidf_vectorizer.pkl', 'rb') as f:
                        if protocol is None:
                            vectorizer = pickle.load(f)
                        else:
                            vectorizer = pickle.load(f, encoding='latin1')
                    break
                except Exception as e:
                    continue
        
        jobs_df = pd.read_csv('cleaned_jobs_deduped.csv')
        jobs_df['combined'] = jobs_df['combined'].fillna('')
        if model is None or vectorizer is None:
            return None, None, None
        
        return model, vectorizer, jobs_df
        
    except Exception as e:
        return None, None, None

def preprocess_text(text):
    if not text:
        return ""
    text = text.lower()
    text = text.translate(str.maketrans('', '', string.punctuation))
    text = ' '.join(text.split())
    words = text.split()
    stop_words = set(stopwords.words('english'))
    lemmatizer = WordNetLemmatizer()
    processed_words = [
        lemmatizer.lemmatize(word) 
        for word in words 
        if word not in stop_words and len(word) > 2
    ]
    return ' '.join(processed_words)

def get_learning_resources(skill):
    resources = {
        "power bi": [
            {"title": "Power BI Full Course (YouTube)", "url": "https://www.youtube.com/watch?v=AGrl-H87pRU", "type": "Free"},
            {"title": "Microsoft Power BI Learning Path", "url": "https://learn.microsoft.com/en-us/training/powerplatform/power-bi", "type": "Free"},
            {"title": "Power BI for Beginners (Coursera)", "url": "https://www.coursera.org/learn/power-bi", "type": "Paid"}
        ],
        "sql": [
            {"title": "SQL for Beginners (YouTube)", "url": "https://www.youtube.com/watch?v=HXV3zeQKqGY", "type": "Free"},
            {"title": "SQL Tutorial (W3Schools)", "url": "https://www.w3schools.com/sql/", "type": "Free"},
            {"title": "Databases and SQL for Data Science (Coursera)", "url": "https://www.coursera.org/learn/sql-data-science", "type": "Paid"}
        ],
    }
    return resources.get(skill.lower(), [
        {"title": f"Search {skill} on YouTube", "url": f"https://www.youtube.com/results?search_query={skill}+tutorial", "type": "Free"},
        {"title": f"Search {skill} on Coursera", "url": f"https://www.coursera.org/search?query={skill}", "type": "Paid"}
    ])

def extract_skills(text):
    skill_patterns = [
        r'\b(?:python|java|javascript|c\+\+|sql|html|css|react|angular|vue|node\.js|django|flask|tensorflow|pytorch|pandas|numpy|scikit-learn|docker|kubernetes|aws|azure|gcp|git|github|linux|windows|mysql|postgresql|mongodb|redis|elasticsearch|spark|hadoop|tableau|powerbi|excel|r|scala|go|rust|swift|kotlin|php|ruby|perl|bash|shell|ci/cd|devops|agile|scrum|jira|confluence|slack|trello|photoshop|illustrator|figma|sketch|autocad|solidworks|matlab|sas|spss|salesforce|sap|oracle|microsoft office|word|powerpoint|outlook|teams|zoom|slack)\b',
        r'\b(?:machine learning|deep learning|artificial intelligence|data science|data analysis|web development|mobile development|frontend|backend|full stack|software engineering|quality assurance|project management|product management|business analysis|digital marketing|social media|content creation|graphic design|ui/ux|user experience|database administration|network administration|cybersecurity|information security|cloud computing|big data|data mining|statistical analysis|financial modeling|risk management|supply chain|logistics|human resources|customer service|sales|marketing|accounting|finance)\b'
    ]
    skills = set()
    text_lower = text.lower()
    for pattern in skill_patterns:
        matches = re.findall(pattern, text_lower, re.IGNORECASE)
        skills.update(matches)
    return list(skills)

def get_top_jobs(resume_vector, job_vectors, jobs_df, top_n=20):
    similarities = cosine_similarity(resume_vector, job_vectors).flatten()
    top_indices = similarities.argsort()[-top_n:][::-1]
    top_jobs = jobs_df.iloc[top_indices].copy()
    top_jobs['similarity_score'] = similarities[top_indices]
    return top_jobs

def analyze_resume(resume_text, model, vectorizer, jobs_df, top_n=10):
    processed_resume = preprocess_text(resume_text)
    jobs_df['combined'] = jobs_df['combined'].fillna('')
    resume_vector = vectorizer.transform([processed_resume])

    job_text_column = None
    for col in ['description', 'job_description', 'text', 'content', 'job_text']:
        if col in jobs_df.columns:
            job_text_column = col
            break

    if job_text_column is None:
        return None

    job_vectors = vectorizer.transform(jobs_df[job_text_column].fillna(''))
    features = compute_features(processed_resume, jobs_df, vectorizer)
    compatibility_scores = model.predict_proba(features)[:, 1]

    jobs_df = jobs_df.copy()
    jobs_df['compatibility_score'] = compatibility_scores

    similarities = cosine_similarity(resume_vector, job_vectors).flatten()
    jobs_df['similarity_score'] = similarities

    top_jobs = jobs_df.sort_values('compatibility_score', ascending=False).head(top_n)

    resume_skills = extract_skills(resume_text)
    job_skills = []
    for _, job in top_jobs.iterrows():
        skills = extract_skills(job[job_text_column])
        job_skills.append(skills)

    all_job_skills = set()
    for skills in job_skills:
        all_job_skills.update(skills)

    resume_skills_set = set([skill.lower() for skill in resume_skills])
    job_skills_set = set([skill.lower() for skill in all_job_skills])

    matched_skills = list(resume_skills_set.intersection(job_skills_set))
    missing_skills = list(job_skills_set - resume_skills_set)

    return {
        'top_jobs': top_jobs,
        'resume_skills': resume_skills,
        'matched_skills': matched_skills,
        'missing_skills': missing_skills,
        'processed_resume': processed_resume
    }

def create_match_report(results, resume_text):
    report_content = f"""
JOB MATCHING ANALYSIS REPORT
============================

RESUME ANALYSIS
--------------
Total Resume Skills Identified: {len(results['resume_skills'])}
Resume Skills: {', '.join(results['resume_skills']) if results['resume_skills'] else 'None identified'}

SKILL ANALYSIS
--------------
Matched Skills: {len(results['matched_skills'])}
{', '.join(results['matched_skills']) if results['matched_skills'] else 'None'}

Missing Skills (Skill Gaps): {len(results['missing_skills'])}
{', '.join(results['missing_skills'][:20]) if results['missing_skills'] else 'None'}
{'...' if len(results['missing_skills']) > 20 else ''}

TOP JOB MATCHES
--------------
"""
    for idx, (_, job) in enumerate(results['top_jobs'].head(10).iterrows(), 1):
        title = job.get('Job Title', 'N/A')
        company = job.get('company', 'N/A')
        compatibility = job['compatibility_score']
        similarity = job['similarity_score']
        report_content += f"""
{idx}. {title} at {company}
   Compatibility Score: {compatibility:.3f}
   Similarity Score: {similarity:.3f}
"""
    report_content += f"""

RECOMMENDATIONS
--------------
1. Focus on developing the missing skills identified above
2. Highlight your matched skills prominently in your resume
3. Consider the top-ranked positions for your job search
4. Tailor your resume to include more keywords from your target jobs

Generated on: {pd.Timestamp.now().strftime('%Y-%m-%d %H:%M:%S')}
"""
    return report_content

def create_demo_results(resume_text):
    resume_skills = extract_skills(resume_text)
    demo_jobs = pd.DataFrame({
        'Job Title': [
            'Senior Data Scientist', 'Machine Learning Engineer', 'Python Developer',
            'Software Engineer', 'Data Analyst', 'Backend Developer',
            'AI Research Scientist', 'Full Stack Developer', 'DevOps Engineer', 'Product Manager'
        ],
        'company': [
            'TechCorp Inc.', 'AI Solutions Ltd.', 'DataFlow Systems',
            'InnovateTech', 'Analytics Pro', 'CodeBase Solutions',
            'Research Labs', 'WebDev Corp', 'CloudOps Inc.', 'Product Innovations'
        ],
        'compatibility_score': np.random.uniform(0.4, 0.95, 10),
        'similarity_score': np.random.uniform(0.3, 0.9, 10),
        'description': [
            'Looking for a senior data scientist with Python and machine learning experience...',
            'Machine learning engineer role requiring TensorFlow and deep learning skills...',
            'Python developer position for backend development and API creation...',
            'Software engineer role with focus on scalable system design...',
            'Data analyst position requiring SQL and statistical analysis skills...',
            'Backend developer role using Python, Django, and PostgreSQL...',
            'AI research scientist position for cutting-edge machine learning research...',
            'Full stack developer role with React, Node.js, and MongoDB...',
            'DevOps engineer position requiring Docker, Kubernetes, and AWS...',
            'Product manager role for technical products and data-driven decisions...'
        ]
    })
    demo_jobs = demo_jobs.sort_values('compatibility_score', ascending=False)
    common_skills = [
        'python', 'javascript', 'sql', 'machine learning', 'data analysis',
        'react', 'django', 'postgresql', 'aws', 'docker', 'git', 'linux',
        'tensorflow', 'pandas', 'numpy', 'scikit-learn', 'html', 'css'
    ]
    resume_skills_lower = [skill.lower() for skill in resume_skills]
    matched_skills = [skill for skill in common_skills if any(rs in skill or skill in rs for rs in resume_skills_lower)]
    missing_skills = [skill for skill in common_skills if skill not in matched_skills]
    return {
        'top_jobs': demo_jobs,
        'resume_skills': resume_skills,
        'matched_skills': matched_skills,
        'missing_skills': missing_skills,
        'processed_resume': preprocess_text(resume_text)
    }

def create_pdf_report(results, resume_text):
    buffer = io.BytesIO()
    doc = SimpleDocTemplate(buffer, pagesize=letter)
    styles = getSampleStyleSheet()
    story = []
    
    title = Paragraph("Job Matching Analysis Report", styles['Title'])
    story.append(title)
    story.append(Spacer(1, 12))
    
    story.append(Paragraph("Resume Skills Identified", styles['Heading2']))
    skills_text = ', '.join(results['resume_skills']) if results['resume_skills'] else 'None identified'
    story.append(Paragraph(f"<b>Skills:</b> {skills_text}", styles['Normal']))
    story.append(Spacer(1, 12))
    
    story.append(Paragraph("Matched Skills", styles['Heading2']))
    matched_text = ', '.join(results['matched_skills']) if results['matched_skills'] else 'None'
    story.append(Paragraph(f"<b>Matched:</b> {matched_text}", styles['Normal']))
    story.append(Spacer(1, 12))
    
    story.append(Paragraph("Skill Gaps", styles['Heading2']))
    missing_text = ', '.join(results['missing_skills'][:20]) if results['missing_skills'] else 'None'
    story.append(Paragraph(f"<b>Missing Skills:</b> {missing_text}", styles['Normal']))
    story.append(Spacer(1, 12))
    
    story.append(Paragraph("Top Job Matches", styles['Heading2']))
    for idx, (_, job) in enumerate(results['top_jobs'].head(5).iterrows(), 1):
        title = job.get('Job Title', 'N/A')
        company = job.get('company', 'N/A')
        compatibility = job['compatibility_score']
        job_text = f"{idx}. {title} at {company} (Compatibility: {compatibility:.3f})"
        story.append(Paragraph(job_text, styles['Normal']))
    
    doc.build(story)
    buffer.seek(0)
    return buffer

# Custom CSS for UI redesign
def add_custom_css():
    st.markdown("""
        <style>
        .badge-green {
            display: inline-block;
            padding: 5px 15px;
            margin: 5px;
            border-radius: 20px;
            background-color: #e6f4ea;
            color: #1e8e3e;
            border: 1px solid #1e8e3e;
            font-weight: 500;
        }
        .badge-red {
            display: inline-block;
            padding: 5px 15px;
            margin: 5px;
            border-radius: 20px;
            background-color: #fce8e6;
            color: #d93025;
            border: 1px solid #d93025;
            font-weight: 500;
        }
        .badge-career {
            display: inline-block;
            padding: 5px 15px;
            margin: 5px;
            border-radius: 5px;
            background-color: #e6f4ea;
            color: #1e8e3e;
            border: 1px solid #1e8e3e;
            font-weight: 500;
        }
        
        [data-testid="stSidebar"] {
            background-color: #0f172a !important;
        }
        [data-testid="stSidebar"] * {
            color: #f8fafc;
        }
        </style>
    """, unsafe_allow_html=True)

# Page rendering functions
def render_dashboard():
    st.title("Dashboard")
    st.markdown("Get an overview of your resume analysis")
    
    if not st.session_state.analysis_results:
        st.info("Please upload and analyze a resume first in the 'Resume Upload' section.")
        return
        
    results = st.session_state.analysis_results
    
    # Top metrics
    col1, col2, col3, col4 = st.columns(4)
    avg_compatibility = results['top_jobs']['compatibility_score'].mean() * 100
    col1.metric("ATS Score", f"{avg_compatibility:.0f}%", "Good Match")
    col2.metric("Matched Skills", f"{len(results['matched_skills'])}", f"Out of {len(results['resume_skills'])}")
    col3.metric("Missing Skills", f"{len(results['missing_skills'])}", "Need Improvement")
    col4.metric("Recommended Jobs", f"{len(results['top_jobs'])}", "Best Matches")
    
    # Analysis Overview
    st.subheader("Analysis Overview")
    colA, colB = st.columns(2)
    
    with colA:
        st.markdown("**Skills Match Overview**")
        skills_data = {
            'Category': ['Matched Skills', 'Missing Skills'],
            'Count': [len(results['matched_skills']), len(results['missing_skills'])]
        }
        fig_skills = px.pie(
            values=skills_data['Count'],
            names=skills_data['Category'],
            color=skills_data['Category'],
            color_discrete_map={'Matched Skills': 'green', 'Missing Skills': 'red'},
            hole=0.4
        )
        st.plotly_chart(fig_skills, use_container_width=True)
        
    with colB:
        st.markdown("**Compatibility Score**")
        fig_gauge = go.Figure(go.Indicator(
            mode = "gauge+number",
            value = avg_compatibility,
            number = {'suffix': "%"},
            domain = {'x': [0, 1], 'y': [0, 1]},
            gauge = {
                'axis': {'range': [None, 100]},
                'bar': {'color': "darkorange"},
                'steps': [
                    {'range': [0, 50], 'color': "lightgray"},
                    {'range': [50, 80], 'color': "gray"}
                ]
            }
        ))
        st.plotly_chart(fig_gauge, use_container_width=True)

def render_resume_upload(model, vectorizer, jobs_df, top_n):
    st.title("Resume Upload")
    st.markdown("Upload your resume and extract skills")
    
    input_method = st.radio("Choose input method:", ["Upload File", "Paste Text"], horizontal=True)
    resume_text = ""
    
    if input_method == "Paste Text":
        resume_text = st.text_area("Paste your resume text here:", height=200)
    else:
        uploaded_file = st.file_uploader("Choose a file (PDF, DOCX, TXT)", type=['txt', 'pdf', 'docx'])
        if uploaded_file is not None:
            if uploaded_file.type == "text/plain":
                resume_text = str(uploaded_file.read(), "utf-8")
            elif uploaded_file.type == "application/pdf":
                try:
                    pdf_reader = PyPDF2.PdfReader(io.BytesIO(uploaded_file.read()))
                    extracted = []
                    for page in pdf_reader.pages:
                        extracted.append(page.extract_text())
                    resume_text = "\\n".join(extracted)
                except Exception as e:
                    st.error(f"Error reading PDF: {e}")
            elif uploaded_file.type == "application/vnd.openxmlformats-officedocument.wordprocessingml.document":
                try:
                    doc = docx.Document(io.BytesIO(uploaded_file.read()))
                    resume_text = "\\n".join([para.text for para in doc.paragraphs])
                except Exception as e:
                    st.error(f"Error reading DOCX: {e}")
            else:
                st.warning("Unsupported file format! Please upload TXT, PDF, or DOCX.")
                
    col_btn, _ = st.columns([1, 4])
    with col_btn:
        analyze_btn = st.button("Upload / Analyze", type="primary", use_container_width=True)
        
    if analyze_btn and resume_text.strip():
        st.session_state.resume_text = resume_text
        with st.spinner("Analyzing your resume..."):
            if model is None or vectorizer is None:
                st.warning("Models not found, running in demo mode")
                results = create_demo_results(resume_text)
            else:
                results = analyze_resume(resume_text, model, vectorizer, jobs_df, top_n)
            
            if results is not None:
                st.session_state.analysis_results = results
                st.success("Analysis complete! Navigate to other sections to see the results.")
            else:
                st.error("Analysis failed.")
                
    if st.session_state.resume_text:
        st.subheader("Extracted Text Preview")
        st.text_area("Preview", st.session_state.resume_text, height=300, disabled=True)

def render_skill_gap_analysis():
    st.title("Skill Gap Analysis")
    st.markdown("Compare your skills with job requirements")
    
    if not st.session_state.analysis_results:
        st.info("Please upload and analyze a resume first in the 'Resume Upload' section.")
        return
        
    results = st.session_state.analysis_results
    add_custom_css()
    
    st.subheader("Your Skills")
    matched_html = "".join([f'<span class="badge-green">{skill}</span>' for skill in results['matched_skills']])
    if matched_html:
        st.markdown(matched_html, unsafe_allow_html=True)
    else:
        st.write("No matched skills found.")
        
    st.markdown("---")
    
    st.subheader("Missing Skills")
    missing_html = "".join([f'<span class="badge-red">{skill}</span>' for skill in results['missing_skills'][:20]])
    if missing_html:
        st.markdown(missing_html, unsafe_allow_html=True)
        if len(results['missing_skills']) > 20:
            st.markdown(f"*(and {len(results['missing_skills']) - 20} more)*")
    else:
        st.write("No missing skills identified.")
        
    st.markdown("---")
    
    st.subheader("Skills Gap Overview")
    fig = go.Figure(data=[
        go.Bar(name='Matched Skills', x=['Matched Skills'], y=[len(results['matched_skills'])], marker_color='green'),
        go.Bar(name='Missing Skills', x=['Missing Skills'], y=[len(results['missing_skills'])], marker_color='red')
    ])
    fig.update_layout(yaxis_title="No. of Skills", showlegend=False, width=400)
    st.plotly_chart(fig, use_container_width=False)

def render_job_matching():
    st.title("Job Matching")
    st.markdown("Top job roles matching your profile")
    
    if not st.session_state.analysis_results:
        st.info("Please upload and analyze a resume first in the 'Resume Upload' section.")
        return
        
    results = st.session_state.analysis_results
    resume_text = st.session_state.resume_text
    
    col1, col2, col3, col4 = st.columns([3, 2, 3, 1])
    col1.markdown("**Job Role**")
    col2.markdown("**Match Score**")
    col3.markdown("**Company**")
    col4.markdown("**Action**")
    
    for idx, (_, job) in enumerate(results['top_jobs'].iterrows()):
        c1, c2, c3, c4 = st.columns([3, 2, 3, 1])
        title = job.get('Job Title', job.get('title', 'N/A'))
        company = job.get('company', 'N/A')
        score = job['compatibility_score'] * 100
        
        c1.write(title)
        c2.write(f"{score:.0f}%")
        c3.write(company)
        with c4:
            if st.button("View", key=f"view_{idx}"):
                st.session_state.selected_job_idx = idx
                
    st.markdown("---")
    
    if len(results['top_jobs']) > 0:
        best_job = results['top_jobs'].iloc[0]
        best_title = best_job.get('Job Title', best_job.get('title', 'N/A'))
        best_score = best_job['compatibility_score'] * 100
        
        st.subheader(f"Best Match: {best_title}")
        st.markdown("**Match Score**")
        st.progress(int(best_score), text=f"{best_score:.0f}%")
        
    st.markdown("---")
    st.subheader("🎯 One-Click Resume Tailoring")
    job_options = [f"{idx+1}. {job.get('Job Title', job.get('title', 'N/A'))} at {job.get('company', 'N/A')}" 
        for idx, (_, job) in enumerate(results['top_jobs'].iterrows())]
    selected_job_idx = st.selectbox("Select a job to tailor your resume:", options=list(range(len(job_options))), format_func=lambda i: job_options[i])
    if st.button("Generate Tailored Resume"):
        selected_job = results['top_jobs'].iloc[selected_job_idx]
        tailored_resume = generate_tailored_resume(resume_text, selected_job, results['matched_skills'])
        st.text_area("Tailored Resume Draft", tailored_resume, height=400)
        st.download_button("Download Tailored Resume", tailored_resume, file_name="tailored_resume.txt")

def render_recommendations():
    st.title("Recommendations")
    st.markdown("Improve your skills and career opportunities")
    
    if not st.session_state.analysis_results:
        st.info("Please upload and analyze a resume first in the 'Resume Upload' section.")
        return
        
    results = st.session_state.analysis_results
    
    st.subheader("Skill Improvement Recommendations")
    if results['missing_skills']:
        for skill in results['missing_skills'][:5]:
            st.markdown(f"• Learn **{skill.title()}** to improve your profile.")
            resources = get_learning_resources(skill)
            for res in resources[:2]:
                st.markdown(f"  - [{res['title']}]({res['url']})")
    else:
        st.write("You have a great profile with no immediate skill gaps identified!")
        
    st.markdown("---")
    
    st.subheader("Career Recommendations")
    unique_titles = list(set([job.get('Job Title', job.get('title', 'N/A')) for _, job in results['top_jobs'].iterrows()]))
    
    add_custom_css()
    career_html = "".join([f'<span class="badge-career">{title}</span>' for title in unique_titles[:5]])
    if career_html:
        st.markdown(career_html, unsafe_allow_html=True)

def render_reports():
    st.title("Reports")
    st.markdown("Download your analysis reports")
    
    if not st.session_state.analysis_results:
        st.info("Please upload and analyze a resume first in the 'Resume Upload' section.")
        return
        
    results = st.session_state.analysis_results
    resume_text = st.session_state.resume_text
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.markdown("""
        <div style="border:1px solid #e0e0e0; padding:20px; border-radius:5px; text-align:center;">
            <h3>Analysis Report (PDF)</h3>
            <p>Comprehensive analysis of your resume, skills, and job matching.</p>
        </div>
        <br>
        """, unsafe_allow_html=True)
        pdf_buffer = create_pdf_report(results, resume_text)
        st.download_button("Download PDF", data=pdf_buffer.getvalue(), file_name="job_match_report.pdf", mime="application/pdf", use_container_width=True, type="primary")
        
    with col2:
        st.markdown("""
        <div style="border:1px solid #e0e0e0; padding:20px; border-radius:5px; text-align:center;">
            <h3>Analysis Report (TXT)</h3>
            <p>Detailed report in text format.</p>
        </div>
        <br>
        """, unsafe_allow_html=True)
        report_text = create_match_report(results, resume_text)
        st.download_button("Download TXT", data=report_text, file_name="job_match_report.txt", mime="text/plain", use_container_width=True, type="primary")

    st.markdown("---")
    st.subheader("Report Preview")
    st.text_area("Resume Skill Gap Analyzer Report", report_text, height=300, disabled=True)

def render_about():
    st.title("About")
    st.markdown("""
    **Resume Skill Gap Analyzer** is a tool designed to help you align your resume with job requirements. 
    It identifies key skills, finds skill gaps, and matches your profile with the best job opportunities.
    """)

# Main Application Entry Point
def main():
    st.set_page_config(page_title="Resume Skill Gap Analyzer", page_icon="📊", layout="wide")
    
    add_custom_css()
    
    if 'analysis_results' not in st.session_state:
        st.session_state.analysis_results = None
    if 'resume_text' not in st.session_state:
        st.session_state.resume_text = ""
        
    with st.sidebar:
        st.markdown("<h2 style='text-align: center; color: white;'>Resume Skill Gap Analyzer</h2>", unsafe_allow_html=True)
        
        page = option_menu(
            menu_title=None, 
            options=["Dashboard", "Resume Upload", "Job Matching", "Skill Gap Analysis", "Recommendations", "Reports", "About"],
            icons=["speedometer2", "cloud-upload", "briefcase", "check2-square", "star", "file-earmark-text", "info-circle"],
            menu_icon="cast",
            default_index=0,
            styles={
                "container": {"padding": "0!important", "background-color": "#0f172a"},
                "icon": {"color": "white", "font-size": "18px"}, 
                "nav-link": {"color": "white", "font-size": "16px", "text-align": "left", "margin":"0px", "--hover-color": "#1e293b"},
                "nav-link-selected": {"background-color": "#2563eb"},
            }
        )
        
        st.markdown("---")
        st.markdown("<h3 style='color: white;'>Settings</h3>", unsafe_allow_html=True)
        top_n = st.slider("Number of jobs to analyze", 5, 50, 10)
        
    try:
        model, vectorizer, jobs_df = load_models_and_data()
    except:
        model, vectorizer, jobs_df = None, None, None

    if page == "Dashboard":
        render_dashboard()
    elif page == "Resume Upload":
        render_resume_upload(model, vectorizer, jobs_df, top_n)
    elif page == "Job Matching":
        render_job_matching()
    elif page == "Skill Gap Analysis":
        render_skill_gap_analysis()
    elif page == "Recommendations":
        render_recommendations()
    elif page == "Reports":
        render_reports()
    elif page == "About":
        render_about()

if __name__ == "__main__":
    main()
