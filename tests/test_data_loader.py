import tensorflow as tf
import numpy as np

from src.data_loader import load_fer2013_csv

def test_dataset_loads_successfully(synthetic_fer_csv):
    dataset = load_fer2013_csv(
        synthetic_fer_csv,
        split='Training',
        batch_size=1
    )

    assert dataset is not None

    images, labels = next(iter(dataset))

    assert images.shape == (1, 48, 48, 1)
    assert labels.shape == (1,)

def test_image_normalization(synthetic_fer_csv):
    dataset = load_fer2013_csv(
        synthetic_fer_csv,
        split='Training',
        batch_size=1,
        normalize=True
    )

    images, _ = next(iter(dataset))

    assert tf.reduce_min(images) >= 0.0
    assert tf.reduce_max(images) <= 1.0

def test_image_values_are_finite(synthetic_fer_csv):
    dataset = load_fer2013_csv(
        synthetic_fer_csv,
        split='Training',
        batch_size=1
    )

    images, _ = next(iter(dataset))

    assert tf.reduce_all(tf.math.is_finite(images))

def test_label_range(syntehtic_fer_csv):
    dataset = load_fer2013_csv(
        synthetic_fer_csv,
        split='Training',
        batch_size=1
    )

    _, labels = next(iter(dataset))

    assert tf.reduce_all(labels >= 0)
    assert tf.reduce_all(labels < 7)

def test_dataset_split_filtering(synthetic_fer_csv):
    dataset = load_fer2013_csv(
        synthetic_fer_csv,
        split='PublicTest',
        batch_size=1
    )

    images, labels = next(iter(dataset))

    assert images.shape[0]
    assert labels.numpy()[0] == 1

def test_grayscale_channel(synthetic_fer_csv):
    dataset = load_fer2013_csv(
        synthetic_fer_csv,
        split='Training',
        batch_size=1
    )

    images, _ = next(iter(dataset))

    assert images.shape[-1] == 1