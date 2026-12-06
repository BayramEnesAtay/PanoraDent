# Local data directory

Raw DENTEX files and generated datasets are kept outside Git. Download `training_data.zip` from the location linked in the `main` branch README, then extract it under `data/raw/`. Keep the archive's internal directory structure; `src/convert_dentex.py` searches subdirectories for JSON annotations and images.

```text
data/
├── raw/         Downloaded and extracted source data (ignored by Git)
└── processed/   Output from convert_dentex.py (ignored by Git)
```

The Colab workflow reads `datasets/teeth_v1.zip` from Drive directly and does not depend on the local `data/processed/` directory.
