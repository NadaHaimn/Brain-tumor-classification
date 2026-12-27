# Brain-tumor-classification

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