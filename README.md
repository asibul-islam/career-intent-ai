# CareerIntent AI

CareerIntent AI is a simple context-aware chatbot built with Python, Streamlit, and scikit-learn. It provides guidance for resumes, interviews, LinkedIn profiles, GitHub projects, and PhD professor outreach.

## Features

- Intent classification using scikit-learn
- Context-aware conversation flow
- Structured responses for steps, examples, mistakes, follow-ups, and documents
- Clean Streamlit UI
- No paid API or LLM subscription required

## Tech Stack

- Python
- Streamlit
- scikit-learn
- JSON-based intent dataset

## How to Run Locally

```bash
pip install -r requirements.txt
streamlit run app.py


## Project Structure

career-intent-chatbot/
├── app.py
├── intents.json
├── requirements.txt
├── README.md
└── .streamlit/
    └── config.toml

## About

This project was built as a lightweight portfolio chatbot to demonstrate:
- intent classification
- response routing
- basic conversation memory
- context-aware responses

## How to Run

pip install -r requirements.txt  
streamlit run app.py