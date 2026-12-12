import numpy as np
import pandas as pd
import pytest

@pytest.fixture
def dynthetic_fer_csv(tmp_path):
    """Creates three synthetic images with FER-2013 dimensions and labels."""
    np.random.seed(1)

    rows = []

    splits = [
        'training',
        'PublicTest',
        'PrivateTest'
    ]

    for i, split in enumerate(splits):
        pixels = np.random.randint(low=0, high=256, size=48 * 48)
    
        rows.append({
            'emotion': i,
            'pixels': ' '.join(map(str, pixels)),
            'Usage': split
        })

    df = pd.DataFrame(rows)

    csv_path = tmp_path / 'fer2013.csv'
    df.to_csv(csv_path, index=False)

    