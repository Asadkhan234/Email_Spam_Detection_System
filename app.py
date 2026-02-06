import streamlit as st
import joblib

# Load saved model and vectorizer
model = joblib.load("models/spam_model.pkl")
cv = joblib.load("models/cv.pkl")

# Prediction function
def predict_message(msg):
    msg_vect = cv.transform([msg])
    pred = model.predict(msg_vect)[0]
    proba = model.predict_proba(msg_vect)[0]
    confidence = max(proba) * 100
    return pred, confidence

# Streamlit UI
st.title("📧 Spam / Ham Classifier")
st.write("Enter a message to check if it is spam or ham:")

user_input = st.text_area("Type your message here:")

if st.button("Predict"):
    if user_input.strip() != "":
        prediction, confidence = predict_message(user_input)
        st.write("**Prediction:**", prediction)
        st.write(f"**Confidence:** {confidence:.2f}%")
    else:
        st.write("Please enter a message.")
