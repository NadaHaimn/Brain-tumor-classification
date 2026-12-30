# Brain-tumor-classification

[![Live Streamlit Demo](https://img.shields.io/badge/🚀_Live_Demo-Streamlit_App-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white)](https://brain-tumor-classification-n6sw9gzc2qzhipwlvuw2vt.streamlit.app/)

> **Try it live:** https://brain-tumor-classification-n6sw9gzc2qzhipwlvuw2vt.streamlit.app/


## Streamlit app

Install the app dependencies and launch the interface:

```bash
pip install -r requirements.txt
streamlit run streamlit_app.py
```

To enable predictions, place a compatible four-class Keras model at
`model/brain_tumor_model.keras`, or set `BRAIN_TUMOR_MODEL` to the model file
path before starting Streamlit. The model should use the class order shown in
the notebook: glioma, meningioma, no tumor, and pituitary tumor.

The app is for educational use only and is not a medical diagnostic tool.

## Train the model

The MRI dataset is expected to be extracted under `data/`, with `Training/`
and `Testing/` directories and one folder per class. This repository's dataset
is already extracted in that layout. Train the model and generate evaluation
artifacts with:

```bash
python train.py
```

By default, the script trains for 20 epochs, saves the model to
`model/brain_tumor_model.keras` for the Streamlit app, and writes the training
history plot, test-set confusion matrix, and classification report under
`artifacts/`. Use `--epochs`, `--batch-size`, `--data-dir`, `--model-path`, or
`--artifacts-dir` to override those defaults.