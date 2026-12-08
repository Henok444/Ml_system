"""Smoke tests for the crop recommendation API.

Run from the repo root:  python -m pytest -q api
"""
import importlib
import os
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

API_DIR = Path(__file__).resolve().parent


@pytest.fixture(scope="module")
def client():
    # app.py loads "crop_model.pkl" relative to the working directory.
    cwd = os.getcwd()
    os.chdir(API_DIR)
    try:
        app_module = importlib.import_module("app")
    finally:
        os.chdir(cwd)
    return TestClient(app_module.app)


def test_health(client):
    response = client.get("/")
    assert response.status_code == 200
    assert response.json() == {"message": "Crop Recommendation API is running"}


def test_predict_readme_example(client):
    # Example request documented in api/README.md.
    params = dict(N=90, P=42, K=43, temperature=20.8, humidity=82.0, ph=6.5, rainfall=202.9)
    response = client.post("/predict", params=params)
    assert response.status_code == 200
    assert response.json() == {"recommended_crop": "rice"}


def test_predict_rejects_missing_feature(client):
    response = client.post("/predict", params=dict(N=90, P=42, K=43))
    assert response.status_code == 422
