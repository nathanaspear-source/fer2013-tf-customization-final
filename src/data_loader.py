import numpy as np
import pandas as pd
import tensorflow as tf

def load_fer2013_csv(csv_path, split='Training', batch_size=32, normalize=True):
    """Loads one split of FER2013 dataset CSV in a batched tf.data.Dataset."""
    df = pd.read_csv(csv_path)

    # Only keeping rows in dataset that belong to the split
    df = df[df['Usage'] == split]

    # Raising error if no rows found for split
    if df.empty:
        raise ValueError(f'No rows found.')
    
    # Parsing each pixel string into (48, 48, 1) image
    images = np.array([
        np.array(p.split(), dtype=np.float32).reshape(48, 48, 1)
        for p in df['pixels']
    ])

    labels = df['emotion'].to_numpy(dtype=np.int64)

    # Normalizing pixel values to range [0, 1]
    if normalize:
        images = images / 255.0

    return (
        tf.data.Dataset.from_tensor_slices((images, labels))
        .batch(batch_size)
        .prefetch(tf.data.AUTOTUNE)
    )
    
