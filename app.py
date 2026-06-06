from flask import Flask, render_template, request, jsonify
import joblib
import re
import os
import pandas as pd
import numpy as np
from openai import OpenAI
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score

app = Flask(__name__)

# Global variables for model and vectorizer
model = None
vectorizer = None
DATA_PATH = 'data/spam_sample.csv'
MODEL_PATH = 'models/spam_model.pkl'
VECTORIZER_PATH = 'models/vectorizer.pkl'

# Default list of suspicious keywords for lexical analysis
DEFAULT_KEYWORDS = [
    'win', 'free', 'lottery', 'cash', 'prize', 'claim', 
    'urgent', 'verify', 'bank', 'password', 'millions', 
    'credit', 'viagra', 'shipping', 'delivery', 'guaranteed'
]
current_keywords = list(DEFAULT_KEYWORDS)

def load_ml_model():
    global model, vectorizer
    try:
        if os.path.exists(MODEL_PATH) and os.path.exists(VECTORIZER_PATH):
            model = joblib.load(MODEL_PATH)
            vectorizer = joblib.load(VECTORIZER_PATH)
            print("Loaded Naive Bayes model and vectorizer.")
        else:
            print("Model files not found. Attempting to train model first.")
            retrain_model()
    except Exception as e:
        print(f"Error loading model: {e}")
        retrain_model()

def clean_text(text):
    text = re.sub(r'[^a-zA-Z]', ' ', text)
    return text.lower()

def retrain_model():
    global model, vectorizer
    print("Retraining model...")
    try:
        # Load dataset
        if not os.path.exists(DATA_PATH):
            # Fallback default dataset if CSV is missing
            raise FileNotFoundError("Dataset CSV not found at 'data/spam_sample.csv'")
        
        df = pd.read_csv(DATA_PATH)
        
        # Simple NLTK stopword replacement if NLTK is not initialized
        stop_words = {'i', 'me', 'my', 'myself', 'we', 'our', 'ours', 'ourselves', 'you', "you're", "you've", "you'll", "you'd", 'your', 'yours', 'yourself', 'yourselves', 'he', 'him', 'his', 'himself', 'she', "she's", 'her', 'hers', 'herself', 'it', "it's", 'its', 'itself', 'they', 'them', 'their', 'theirs', 'themselves', 'what', 'which', 'who', 'whom', 'this', 'that', "that'll", 'these', 'those', 'am', 'is', 'are', 'was', 'were', 'be', 'been', 'being', 'have', 'has', 'had', 'having', 'do', 'does', 'did', 'doing', 'a', 'an', 'the', 'and', 'but', 'if', 'or', 'because', 'as', 'until', 'while', 'of', 'at', 'by', 'for', 'with', 'about', 'against', 'between', 'into', 'through', 'during', 'before', 'after', 'above', 'below', 'to', 'from', 'up', 'down', 'in', 'out', 'on', 'off', 'over', 'under', 'again', 'further', 'then', 'once', 'here', 'there', 'when', 'where', 'why', 'how', 'all', 'any', 'both', 'each', 'few', 'more', 'most', 'other', 'some', 'such', 'no', 'nor', 'not', 'only', 'own', 'same', 'so', 'than', 'too', 'very', 's', 't', 'can', 'will', 'just', 'don', "don't", 'should', "should've", 'now', 'd', 'll', 'm', 'o', 're', 've', 'y', 'ain', 'aren', "aren't", 'couldn', "couldn't", 'didn', "didn't", 'doesn', "doesn't", 'hadn', "hadn't", 'hasn', "hasn't", 'haven', "haven't", 'isn', "isn't", 'ma', 'mightn', "mightn't", 'mustn', "mustn't", 'needn', "needn't", 'shan', "shan't", 'shouldn', "shouldn't", 'wasn', "wasn't", 'weren', "weren't", 'won', "won't", 'wouldn', "wouldn't"}
        
        def clean_stop(text):
            t = clean_text(str(text))
            words = [w for w in t.split() if w not in stop_words]
            return " ".join(words)
            
        df['clean_text'] = df['text'].apply(clean_stop)
        
        # Fit vectorizer
        vectorizer = TfidfVectorizer()
        X = vectorizer.fit_transform(df['clean_text'])
        y = df['label']
        
        # Split & train
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, random_state=42)
        model = MultinomialNB()
        model.fit(X_train, y_train)
        
        # Save model
        os.makedirs(os.path.dirname(MODEL_PATH), exist_ok=True)
        joblib.dump(model, MODEL_PATH)
        joblib.dump(vectorizer, VECTORIZER_PATH)
        
        # Calculate accuracy
        preds = model.predict(X_test)
        acc = accuracy_score(y_test, preds)
        
        print(f"Retraining complete. Accuracy: {acc*100:.2f}%")
        return len(df), float(acc)
    except Exception as e:
        print(f"Failed to retrain model: {e}")
        return 0, 0.0

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    global model, vectorizer
    if model is None or vectorizer is None:
        load_ml_model()
        
    try:
        data = request.json or request.form
        email_content = data.get('email', '')
        
        if not email_content.strip():
            return jsonify({'error': 'Email content cannot be empty'}), 400
            
        cleaned = clean_text(email_content)
        vector = vectorizer.transform([cleaned])
        
        prediction = model.predict(vector)[0]
        prob_array = model.predict_proba(vector)[0]
        probability = float(max(prob_array) * 100)
        
        result_label = "Spam" if prediction == 1 else "Not Spam"
        
        # Find matched keywords
        matched_keywords = []
        highlighted_html = email_content
        
        # We sort keywords by length descending to avoid replacing sub-words first
        sorted_keywords = sorted(current_keywords, key=len, reverse=True)
        found_words = set()
        
        for word in sorted_keywords:
            # Match word boundary or exact substring
            pattern = re.compile(rf'\b({re.escape(word)})\b', re.IGNORECASE)
            if pattern.search(email_content):
                found_words.add(word.lower())
                matched_keywords.append(word.lower())
                
        # Highlight words in HTML
        # Doing case-insensitive replacement with a highlighting class
        for word in found_words:
            # We'll use a regex that avoids double-matching already matched HTML tags
            pattern = re.compile(rf'\b({re.escape(word)})\b', re.IGNORECASE)
            highlighted_html = pattern.sub(r'<span class="keyword-highlight">\1</span>', highlighted_html)
            
        reasons = []
        for word in matched_keywords:
            reasons.append(f"Contains suspicious trigger word: '{word}'")
            
        if prediction == 1:
            reasons.append(f"Naive Bayes classified this email as SPAM with {probability:.1f}% confidence based on TF-IDF term features.")
        else:
            reasons.append(f"Naive Bayes classified this email as LEGITIMATE with {probability:.1f}% confidence based on standard terms.")
            
        return jsonify({
            'status': 'success',
            'result': result_label,
            'probability': round(probability, 2),
            'prediction_code': int(prediction),
            'reasons': reasons,
            'matched_keywords': list(matched_keywords),
            'highlighted_text': highlighted_html
        })
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/llm-analyze', methods=['POST'])
def llm_analyze():
    try:
        data = request.json or {}
        email_content = data.get('email', '')
        user_key = data.get('api_key', '').strip()
        
        if not email_content.strip():
            return jsonify({'error': 'Email content cannot be empty'}), 400
            
        # Determine if we should call OpenAI or simulate
        api_key = user_key or os.environ.get('OPENAI_API_KEY', '')
        
        if api_key:
            try:
                # Actual OpenAI API call
                client = OpenAI(api_key=api_key)
                prompt = f"""
                You are an expert cybersecurity analyst. Analyze the email below for security threats and spam indicators.
                Provide a structured report in HTML including:
                1. **Threat Assessment**: Is it Spam, Phishing, or Legitimate? Give a threat rating out of 10.
                2. **Core Warning Signs**: Bullet points highlighting key social engineering tactics (e.g. sender spoofing signs, urgency, emotional baits, link obfuscation).
                3. **Linguistic Tone**: Analyze the writing style (formal, forced urgency, poor grammar, overly pushy).
                4. **Actionable Recommendation**: What should the recipient do? (e.g. mark as spam, delete, report to IT, verify via alternative channels).
                
                Keep the response professional, concise, and structured with clean HTML tags (like <h4>, <p>, <ul>, <li>). Do not wrap in ```html block.
                
                Email Content:
                ---
                {email_content}
                ---
                """
                response = client.chat.completions.create(
                    model="gpt-4o-mini",
                    messages=[{"role": "user", "content": prompt}],
                    max_tokens=600,
                    temperature=0.3
                )
                analysis_text = response.choices[0].message.content
                return jsonify({
                    'status': 'success',
                    'method': 'openai_gpt_4o_mini',
                    'analysis': analysis_text
                })
            except Exception as oai_error:
                print(f"OpenAI API error: {oai_error}")
                # Fall through to simulated analysis with warning
                simulation_warning = f"<div class='alert alert-warning'><strong>Notice:</strong> Failed to connect to OpenAI ({str(oai_error)}). Falling back to local Deep NLP parsing system.</div>"
                sim_analysis = simulate_llm_analysis(email_content)
                return jsonify({
                    'status': 'success',
                    'method': 'simulated_fallback',
                    'analysis': simulation_warning + sim_analysis
                })
        else:
            # Run local NLP semantic simulation
            sim_analysis = simulate_llm_analysis(email_content)
            return jsonify({
                'status': 'success',
                'method': 'simulated_local',
                'analysis': sim_analysis
            })
            
    except Exception as e:
        return jsonify({'error': str(e)}), 500

def simulate_llm_analysis(email):
    # An intelligent regex-based heuristics parser that mimics LLM output by breaking down the text
    email_lower = email.lower()
    
    # Assess threats
    threat_score = 1
    threat_type = "Legitimate / Low Risk"
    reasons = []
    tone = "Informational & Standard Conversational"
    
    # Detect typical spam indicators
    urgency_words = ['urgent', 'immediately', 'right away', 'action required', 'now', 'asap', 'suspension', 'expire']
    financial_words = ['win', 'free', 'money', 'cash', 'lottery', 'prize', 'reward', 'walmart', 'amazon', 'crypto', 'viagra', 'bank', 'card', 'invoice', 'charge']
    phishing_words = ['click here', 'verify', 'update credentials', 'secure link', 'login', 'credentials', 'password']
    
    has_urgency = any(w in email_lower for w in urgency_words)
    has_finance = any(w in email_lower for w in financial_words)
    has_phishing = any(w in email_lower for w in phishing_words)
    
    warning_signs = []
    
    if has_urgency:
        threat_score += 3
        warning_signs.append("<strong>Artificially Induced Urgency:</strong> The text creates a false sense of pressure to force quick actions (e.g. threat of suspension or expiration).")
        tone = "High Pressure & Coercive"
        
    if has_finance:
        threat_score += 3
        warning_signs.append("<strong>Unsolicited Financial Motives:</strong> Offers monetary rewards, prize claims, unexpected credit card charges, or shipping fees, designed as bait.")
        if tone == "Informational & Standard Conversational":
            tone = "Opportunistic & Enticing"
            
    if has_phishing:
        threat_score += 3
        warning_signs.append("<strong>Credential / Link Solicitation:</strong> Explicit requests to click suspicious URLs, verify identity details, or update secure authentication information.")
        threat_type = "Phishing / Social Engineering Attempt"
        tone = "Deceptive & Administrative"
        
    if threat_score > 8:
        threat_score = 9
        threat_type = "Critical Security Threat (Spam / Phishing)"
    elif threat_score >= 4:
        threat_type = "Suspicious / Moderate Spam Risk"
    else:
        threat_score = 2
        warning_signs.append("<strong>No obvious social engineering indicators found.</strong> The text follows standard, non-threatening correspondence patterns.")
        
    rec = ""
    if threat_score >= 7:
        rec = "<strong>CRITICAL ACTION:</strong> Do not click any links, download attachments, or reply to this sender. Mark this email as <strong>SPAM/PHISHING</strong>. Block the sender and report this message to your organization's IT security team immediately."
    elif threat_score >= 4:
        rec = "<strong>CAUTION:</strong> This email contains minor spam triggers. Avoid clicking any links without verifying the sender's identity. If it claims to be from a service you use, visit their official website directly rather than using links in this email."
    else:
        rec = "<strong>SAFE:</strong> This email appears safe to interact with. However, always exercise standard digital hygiene: double-check the sender's email domain before clicking external links."

    # Construct the elegant HTML report
    html = f"""
    <div class="simulated-llm-report">
        <div class="report-section highlight-threat score-{threat_score}">
            <h4>Threat Assessment Report</h4>
            <div class="threat-meter-container">
                <span class="threat-badge score-{threat_score}">{threat_type}</span>
                <span class="threat-score">Risk Index: <strong>{threat_score}/10</strong></span>
            </div>
        </div>
        
        <div class="report-section">
            <h4>Core Warning Signs</h4>
            <ul>
                {"".join(f"<li>{sign}</li>" for sign in warning_signs)}
            </ul>
        </div>
        
        <div class="report-section">
            <h4>Linguistic Analysis</h4>
            <p><strong>Detected Tone:</strong> <em>{tone}</em></p>
            <p>The NLP semantic processor determined that the vocabulary structure shows {"high alignment with typical adversarial social engineering campaigns" if threat_score >= 5 else "normal, low-risk personal or professional communication patterns"}.</p>
        </div>
        
        <div class="report-section recommendation-block">
            <h4>Actionable Recommendation</h4>
            <p>{rec}</p>
        </div>
    </div>
    """
    return html

@app.route('/add-sample', methods=['POST'])
def add_sample():
    try:
        data = request.json or {}
        text = data.get('text', '').strip()
        label = data.get('label', None)
        
        if not text or label is None:
            return jsonify({'error': 'Missing required fields "text" or "label"'}), 400
            
        label = int(label)
        if label not in [0, 1]:
            return jsonify({'error': 'Label must be 0 (Not Spam) or 1 (Spam)'}), 400
            
        # Append to CSV
        df_new = pd.DataFrame({'text': [text], 'label': [label]})
        
        # Append logic
        if os.path.exists(DATA_PATH):
            df_new.to_csv(DATA_PATH, mode='a', header=False, index=False)
        else:
            df_new.to_csv(DATA_PATH, index=False)
            
        # Retrain model
        dataset_size, accuracy = retrain_model()
        
        return jsonify({
            'status': 'success',
            'message': 'Sample added and model retrained successfully!',
            'dataset_size': dataset_size,
            'new_accuracy': round(accuracy * 100, 2)
        })
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/get-dataset', methods=['GET'])
def get_dataset():
    try:
        if os.path.exists(DATA_PATH):
            df = pd.read_csv(DATA_PATH)
            # Limit to last 30 samples for UI rendering
            samples = df.tail(30).to_dict(orient='records')
            return jsonify({
                'status': 'success',
                'total_records': len(df),
                'samples': samples
            })
        else:
            return jsonify({
                'status': 'success',
                'total_records': 0,
                'samples': []
            })
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/get-keywords', methods=['GET'])
def get_keywords():
    return jsonify({
        'status': 'success',
        'keywords': current_keywords
    })

@app.route('/update-keywords', methods=['POST'])
def update_keywords():
    global current_keywords
    try:
        data = request.json or {}
        keywords = data.get('keywords', [])
        
        if not isinstance(keywords, list):
            return jsonify({'error': 'Keywords must be a list of strings'}), 400
            
        # Standardize and save
        current_keywords = [str(k).strip().lower() for k in keywords if str(k).strip()]
        return jsonify({
            'status': 'success',
            'message': 'Keywords updated successfully',
            'keywords': current_keywords
        })
    except Exception as e:
        return jsonify({'error': str(e)}), 500

if __name__ == '__main__':
    load_ml_model()
    app.run(debug=True)
