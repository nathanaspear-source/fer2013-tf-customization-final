import numpy as np
import pandas as pd
import pytest

@pytest.fixture
def synthetic_fer_csv(tmp_path):
    """Creates three synthetic images with FER-2013 dimensions and labels."""
    np.random.seed(1)

    rows = []

    # Splits the dataset according to its predefined partitions
    splits = [
        'Training',
        'PublicTest',
        'PrivateTest'
    ]

    # Creating three synthetic 48x48 images with labels
    for i, split in enumerate(splits):
        pixels = np.random.randint(low=0, high=256, size=48 * 48)
    
        rows.append({
            'emotion': i,
            'pixels': ' '.join(map(str, pixels)),
            'Usage': split
        }) 
    
    # Converting rows to DataFrame, then CSV
    df = pd.DataFrame(rows)

    csv_path = tmp_path / 'fer2013.csv'
    df.to_csv(csv_path, index=False)
    
    return csv_path

    