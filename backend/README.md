# POSSUMM

Paleographical Object Sorting System Using Machine Methods (POSSUMM) - A dual-pathway deep learning system for manuscript analysis.
AKA the Pretty Ordinary Script Sorter bUt Medieval Music (POSSUMM).

## Project Structure

```
POSSUMM/
├── config/             # Configuration files
├── logs/              # Training and runtime logs
├── models/            # Saved model checkpoints
├── src/               # Source code
│   ├── interface/     # User interface components
│   ├── preprocessing/ # Data preprocessing modules
│   ├── training/      # Training modules
│   ├── utils/        # Utility functions
│   ├── visualization/ # Visualization tools
│   └── models/       # Model architectures
├── requirements.txt   # Python dependencies
└── README.md         # Project documentation
```

## Setup

1. Create a virtual environment:
```bash
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
```

2. Install dependencies:
```bash
pip install -r requirements.txt
```

## Usage

1. Preprocess data:
```bash
python src/preprocess_data.py --raw_dir /path/to/raw/data --output_dir /path/to/output
```

2. Train model:
```bash
python src/dual_path_training.py --architecture resnet50
```

3. Classify images:
```bash
python src/classify.py --input_image /path/to/image
```