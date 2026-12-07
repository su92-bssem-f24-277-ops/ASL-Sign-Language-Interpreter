# ASL Sign Language Interpreter

A webcam-based American Sign Language (ASL) alphabet recognition app powered by a trained CNN model. The Streamlit interface displays live predictions and builds text from held signs.

> **Scope:** This project recognizes individual alphabet-style hand signs. It is a learning and demonstration project, not a complete translator for continuous ASL, grammar, or facial expressions.

## Features

- Live webcam preview with a marked hand-positioning area
- Top five model predictions with confidence scores
- Stability-based sign detection to help avoid adding transient predictions
- Text building with controls to add a space, delete a character, or clear the text
- Streamlit web interface

## Requirements

- Python version supported by the installed TensorFlow release
- Webcam and permission for Python to access it
- Dependencies listed in `requirements_streamlit.txt`

## Setup and Run

The application and its model files are in the `Code` directory. Run the following commands from the repository root.

### Windows (PowerShell)

```powershell
cd .\Code
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements_streamlit.txt
streamlit run app.py
```

If PowerShell prevents environment activation, use Command Prompt and activate with:

```bat
.venv\Scripts\activate.bat
```

### macOS or Linux

```bash
cd Code
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements_streamlit.txt
streamlit run app.py
```

Streamlit will print a local URL (usually `http://localhost:8501`) to open in your browser. Keep the terminal running while you use the app.

## Using the App

1. Open the local Streamlit page and allow webcam access if prompted.
2. Select **Start** to begin the camera feed.
3. Position one hand inside the outlined area, with good lighting and a clear background.
4. Hold a sign steadily; once the prediction is stable, the app adds the recognized character.
5. Use **Pause**, **Clear**, or **Space** as needed.

The model also includes `del`, `nothing`, and `space` labels. The app handles `del` as a backspace; use the **Space** button to enter a space.

## Troubleshooting

- **Camera cannot be accessed:** Close other apps using the webcam, check OS camera permissions, and restart the app.
- **Predictions are inconsistent:** Improve front lighting, use a plain background, keep the hand within the outlined area, and hold each sign still.
- **Model files not found:** Run `streamlit run app.py` from the `Code` directory so the app can locate `cnn_model_kaggle_best.h5` and `label_map.pkl`.
- **Dependency installation fails:** Check that your Python version is supported by TensorFlow, then retry in a fresh virtual environment.

## Project Structure

```text
ASL-Sign-Language-Interpreter/
├── Code/
│   ├── app.py
│   ├── requirements_streamlit.txt
│   ├── cnn_model_kaggle_best.h5
│   ├── label_map.pkl
│   └── asl_alphabet_dataset/
├── README.md
└── LICENSE
```

## License

This project is made available under the [MIT License](https://opensource.org/licenses/MIT). Use, modification, and redistribution are permitted provided that the copyright and license notice are retained.

## Author

**Malik Lateef**  
Software Engineering Student · Lahore, Pakistan  
[immaliklateef@gmail.com](mailto:immaliklateef@gmail.com)

## Acknowledgments

- ASL Alphabet dataset contributors
- The teams behind TensorFlow, Keras, OpenCV, and Streamlit
