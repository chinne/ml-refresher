from pathlib import Path

PARENT_DIR = Path(__file__).parent.resolve().parent

DATA_DIR = PARENT_DIR / 'data'
RAW_DATA_DIR = DATA_DIR / 'raw'
TRANSFORMED_DATA_DIR = DATA_DIR / 'transformed'

for directory in [DATA_DIR, RAW_DATA_DIR, TRANSFORMED_DATA_DIR]:
    directory.mkdir(parents=True, exist_ok=True)