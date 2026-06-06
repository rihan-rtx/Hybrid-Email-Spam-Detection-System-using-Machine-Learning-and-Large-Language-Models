
import pandas as pd
import re
import nltk
import joblib
import os

from nltk.corpus import stopwords
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

# Ensure NLTK data directory exists and download stopwords
try:
    nltk.download('stopwords', quiet=True)
except Exception as e:
    print("NLTK download error:", e)

# Expanded dataset representing diverse real-world spam and ham emails
spam_ham_data = {
    "text": [
        # Spam (1)
        "Congratulations! You've been selected to win a free $1000 Walmart gift card. Click here to claim your prize now.",
        "URGENT: Verify your bank account credentials immediately to avoid account suspension. Click the secure link below.",
        "Dear customer, your credit card has been charged $499.99. If this was not you, please call our toll free support hotline.",
        "Get rich quick! Make $5000 a day working from the comfort of your home. No experience required, sign up today!",
        "Exclusive deal: Buy high-quality replica watches and luxury bags at 90% off. Limited stock available, buy now.",
        "You have a pending package delivery from FedEx. Please confirm your address details and pay the $1.50 shipping fee.",
        "Make money fast with guaranteed returns on cryptocurrency investing. Join our secret VIP telegram group today.",
        "Claim your free lottery ticket. You are only one click away from winning millions of dollars in our grand jackpot!",
        "Save big on your prescription meds! Get cheap Viagra and other drugs online without a doctor visit. Overnight delivery.",
        "Hot singles in your neighborhood want to meet you! Click here to register your free online dating profile.",
        "Dear winner, you have won a brand new luxury SUV! Send your details to our claim office immediately.",
        "URGENT response needed: Secure your inheritance of $10.5 million from a deceased relative. Reply now.",
        
        # Ham / Not Spam (0)
        "Hey, are we still meeting for lunch at 12:30 PM tomorrow? Let me know if that location works for you.",
        "Hi team, please find attached the weekly project progress report and action items for our review meeting.",
        "Your RSVP for the National Tech Conference has been successfully confirmed. We look forward to seeing you there.",
        "Can you review the attached resume and let me know if we should invite this candidate for an interview?",
        "Thanks for the quick response. I will follow up with the client and schedule our next alignment call.",
        "Hey mom, I'll be coming home a bit late tonight due to some traffic. Don't wait up for dinner.",
        "Here is the invoice and receipt for your recent monthly subscription payment. Thank you for your business.",
        "Let's catch up this weekend for some coffee. It has been a while since we last hung out!",
        "The lecture slides for Week 5 have been uploaded to the course portal. Please read chapter 3 before next class.",
        "Your Amazon order has been shipped and is scheduled to arrive this Thursday. You can track your package here.",
        "Could you send me the updated contact information for the vendor? We need to send them the agreement.",
        "Just wanted to let you know that the meeting has been rescheduled to 3 PM. Let me know if that conflicts."
    ],
    "label": [
        1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1,  # 12 Spam
        0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0   # 12 Ham
    ]
}

# Create Dataframe
df = pd.DataFrame(spam_ham_data)

# Ensure data directory exists and save CSV
os.makedirs('data', exist_ok=True)
df.to_csv('data/spam_sample.csv', index=False)
print("Saved dataset to data/spam_sample.csv")

# Clean text function
try:
    stop_words = set(stopwords.words('english'))
except Exception:
    stop_words = set()

def clean_text(text):
    text = re.sub(r'[^a-zA-Z]', ' ', text)
    text = text.lower()
    words = text.split()
    words = [w for w in words if w not in stop_words]
    return " ".join(words)

df['clean_text'] = df['text'].apply(clean_text)

# Feature extraction
vectorizer = TfidfVectorizer()
X = vectorizer.fit_transform(df['clean_text'])
y = df['label']

# Train test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.25, random_state=42
)

# Train model
model = MultinomialNB()
model.fit(X_train, y_train)

# Evaluation
predictions = model.predict(X_test)
accuracy = accuracy_score(y_test, predictions)
print(f"Model Training Accuracy: {accuracy * 100:.2f}%")
print("\nClassification Report:\n", classification_report(y_test, predictions))

# Ensure models directory exists and save
os.makedirs('models', exist_ok=True)
joblib.dump(model, 'models/spam_model.pkl')
joblib.dump(vectorizer, 'models/vectorizer.pkl')

print("Model and vectorizer saved successfully to 'models/'!")

