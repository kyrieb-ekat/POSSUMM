#paths.py to automatically update paths

import os

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# Go one level up from config/ to backend/
BACKEND_DIR = os.path.abspath(os.path.join(BASE_DIR, ".."))

# Useful paths
MODEL_PATH = os.path.join(BACKEND_DIR, "..", "models", "saved_model.pt")
STATIC_DIR = os.path.join(BACKEND_DIR, "static")
TEMPLATE_DIR = os.path.join(BACKEND_DIR, "templates")

# for ensuing items insert the below with other imported libraries:
# from config.paths import MODEL_PATH, STATIC_DIR, etc. other set paths as necessary
