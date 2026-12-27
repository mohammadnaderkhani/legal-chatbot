# Legal Assistance Chatbot

An educational legal question-answering chatbot built with Python.

## Project Overview

This project retrieves relevant answers to legal questions from a
LegalQA dataset available on Hugging Face.

The system uses TF-IDF vectorization and cosine similarity to find
the most relevant question-answer pair.

## Features

- Legal question classification
- Question preprocessing
- TF-IDF based information retrieval
- Cosine similarity ranking
- Ambiguous question handling
- Category-based filtering
- Streamlit web interface
- Command-line interface
- Automated unit tests

## Dataset

Hugging Face dataset:

MeeraR/legal-qa-dataset

The dataset contains approximately 2,380 records.

The dataset includes question, answer, source, and metadata fields.

Important: The dataset contains synthetic generated content.
Its answers may be inaccurate and must not be treated as authoritative
legal information.

## Technologies

- Python
- Pandas
- Scikit-learn
- Hugging Face Datasets
- Streamlit
- Pytest

## Installation

Install dependencies:

```bash
pip install -r requirements.txt