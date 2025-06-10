# test_preprocessing.py
from preprocess import ManuscriptPreprocessor

preprocessor = ManuscriptPreprocessor(
    dataset_dir="/Users/ekaterina/documents/possumm/backend/dataset/test_unified",
    output_dir="/Users/ekaterina/documents/possumm/backend/dataset/test_output",
    exclude_ambiguous=True,
)

preprocessor.preprocess_dataset()
