import streamlit as st
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
from sklearn.feature_extraction.text import TfidfVectorizer
from datasets import load_dataset
from sklearn.naive_bayes import MultinomialNB


dataset = load_dataset("locuoco/the-biggest-spam-ham-phish-email-dataset-300000")

text = dataset["train"]["text"][:50000]
labels = dataset["train"]["label"][:50000]

vectorizer = TfidfVectorizer(stop_words="english", ngram_range=(1,2), lowercase= True)
X = vectorizer.fit_transform(text)
y = labels 

X_train,X_test,y_train,y_test = train_test_split(X, y, test_size=0.2, random_state=41)

model = MultinomialNB()
model.fit(X_train, y_train)
y_pred = model.predict(X_test)
acc = accuracy_score(y_test, y_pred)


st.title("Email spam Detector ")
sample_text = st.text_area("Enter your email here: ")

if st.button("predict"):
    sample = vectorizer.transform([sample_text])
    pred = model.predict(sample)

    if pred[0] == 1 or pred[0] == 2:
        st.error("Spam Email!!!")
    else :
        st.success("Not Spam Email")


st.write("Model Accuracy is ",acc)