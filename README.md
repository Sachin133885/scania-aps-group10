# Scania APS Inspection Priorities

CSE431 Machine Learning · Group 10 · Daffodil International University

The Streamlit app scores Scania truck fault records with the tuned Extra Trees
model and ranks them for air pressure system inspection. The bundled demo scores
100 records and flags seven. Record 32 appears first with a score of 0.941864.

## Run locally

Use Python 3.12.

```sh
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

## Deploy on Streamlit Community Cloud

Upload the extracted contents to the root of a GitHub repository, including
the .streamlit directory for the theme. At https://share.streamlit.io, create
an app from that repository. Select branch main, main file path app.py and
Python 3.12. The deployable model is already bundled.

## Data

The sample and fitted model use the [UCI APS Failure at Scania Trucks dataset](https://doi.org/10.24432/C51S51).
Upload a CSV with the same 170 feature columns as the sample. Input rows are
scored in the running Streamlit session. The demo flags are inspection priorities.
