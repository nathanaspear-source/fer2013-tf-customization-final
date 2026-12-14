import tensorflow as tf

from data_loader import load_fer2013_csv

def test_dataset_loads_successfully(synthetic_fer_csv):
    """Ensures that FER2013 CSV dataset can be loaded."""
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
    """Ensures normalized images have range [0, 1]."""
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
    """Tests that image values are finite."""
    dataset = load_fer2013_csv(
        synthetic_fer_csv,
        split='Training',
        batch_size=1
    )

    images, _ = next(iter(dataset))

    assert tf.reduce_all(tf.math.is_finite(images))

def test_label_range(synthetic_fer_csv):
    """Tests that there is the correct number of labels for the FER2013 dataset."""
    dataset = load_fer2013_csv(
        synthetic_fer_csv,
        split='Training',
        batch_size=1
    )

    _, labels = next(iter(dataset))

    assert tf.reduce_all(labels >= 0)
    assert tf.reduce_all(labels < 7)

def test_dataset_split_filtering(synthetic_fer_csv):
    """Tests that dataset is split with only the requested rows."""
    dataset = load_fer2013_csv(
        synthetic_fer_csv,
        split='PublicTest',
        batch_size=1
    )

    images, labels = next(iter(dataset))

    assert images.shape[0] == 1
    assert labels.numpy()[0] == 1

def test_grayscale_channel(synthetic_fer_csv):
    """Tests loaded images have 1 color channel (grayscale not RGB)."""
    dataset = load_fer2013_csv(
        synthetic_fer_csv,
        split='Training',
        batch_size=1
    )

    images, _ = next(iter(dataset))

    assert images.shape[-1] == 1