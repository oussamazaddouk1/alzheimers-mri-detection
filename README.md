Alzheimer_Detection_Project/
│
├── data/                      # 🗄️ All dataset files
│   ├── raw/                   # Immutable original images (4 classes)
│   │   ├── NonDemented/
│   │   ├── MildDemented/
│   │   ├── ...
│   └── processed/             # Resized/normalized data (optional)
│
├── notebooks/                 # 📓 Jupyter notebooks for experimentation
│   └── 01_data_exploration.ipynb
│
├── src/                       # 🛠️ Source code (Python scripts)
│   ├── __init__.py
│   ├── data_loader.py         # Scripts to load/normalize data
│   ├── model.py               # CNN architecture definition
│   └── train.py               # Training loop script
│
├── models/                    # 💾 Saved model checkpoints (.h5 or SavedModel)
│
├── reports/                   # 📊 LaTeX/Beamer source files and output
│   ├── figures/               # Source images used in Beamer
│   │   ├── raw_mri.png
│   │   ├── augmented_mri.png
│   │   └── architecture_diagram.png
│   └── main.tex               # Your Beamer presentation file
│
├── README.md                  # Project documentation
└── requirements.txt           # Python libraries needed