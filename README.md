AI MRI Diagnosician: Advanced Alzheimer's Detection System

A modern, user-friendly Streamlit web application designed to help healthcare professionals analyze MRI scans for Alzheimer's detection using Artificial Intelligence.

The application provides a sleek UI to upload an MRI scan image, processes it securely through a backend machine learning model, and returns a diagnostic prediction along with a statistical confidence score.
🚀 Features

    Beautiful UI Customization: Features a modern, gradient-styled title interface utilizing custom embedded HTML and CSS.

    Streamlit Forms Workflow: Uses st.form to ensure the image processing pipeline only triggers when the user explicitly clicks the "Run AI Diagnosis" button, optimizing server resource use.

    Safe Temporal File Handling: Automatically creates and destroys secure temporary paths (tempfile) to process images on the fly without cluttering the server's storage disk.

    Robust Error Handling: Integrated try-except safeguards that catch internal prediction issues gracefully without crashing the frontend.

    Typo Protection: Fully responsive error/warning states if a user attempts to run a diagnostic check without uploading an image first.

🛠️ Tech Stack

    Frontend Framework: Streamlit

    Image Processing: Pillow (PIL)

    Core Logic: Python (Standard os and tempfile modules)

    Machine Learning Backend: Custom predict_image module (imported from predict.py)

📂 Project Structure

To make this app work, ensure your repository layout looks similar to this:
Plaintext

├── app.py                 # The main Streamlit web application code (provided)
├── predict.py             # Contains your ML model logic and the predict_image() function
└── requirements.txt       # List of python dependencies

⚙️ Setup & Installation
1. Clone the Repository
Bash

git clone <your-repository-url>
cd <repository-folder-name>

2. Set Up a Virtual Environment (Recommended)
Bash

# Windows
python -m venv venv
venv\Scripts\activate

# macOS/Linux
python3 -m venv venv
source venv/bin/activate

3. Install Dependencies

Install the required packages. Ensure you have streamlit and Pillow along with any framework your model uses (like tensorflow, torch, or scikit-learn inside your predict.py file):
Bash

pip install streamlit Pillow

4. Run the Application

Launch the Streamlit server locally by executing:
Bash

streamlit run app.py

The app will automatically open in a new tab in your default web browser (typically at http://localhost:8501).
