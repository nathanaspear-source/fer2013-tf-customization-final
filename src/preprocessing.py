import random
from pathlib import Path
import numpy as np
import pandas as pd
import tensorflow as tf
from tensorflow.keras import layers


def preprocessing(transfer_learning=False, seed=1):
    """Runs preprocessing pipeline."""
    set_seed(seed)

    # Getting file path to dataset
    script_dir = Path(__file__).resolve().parent
    csv_path = script_dir / '../data' / 'fer2013.csv'

    # Loading dataset into Pandas DataFrame
    df = pd.read_csv(csv_path)

    # Converting all rows into (N, 48, 48) NumPy array
    images = np.array([
        np.fromstring(p, dtype=np.uint8, sep=' ').reshape(48, 48)
        for p in df['pixels']
    ])
    
    labels = df['emotion'].to_numpy(dtype=np.int64)

    # Adding color channel dimension for CNN models
    images = np.expand_dims(images, axis=-1)

    # Normalizing pixel values [0, 1]
    images = images.astype('float32') / 255.0

    # Splitting dataset using predefined groups
    train_mask = df['Usage'] == 'Training'
    val_mask = df['Usage'] == 'PublicTest'
    test_mask = df['Usage'] == 'PrivateTest'

    X_train, y_train = images[train_mask], labels[train_mask]
    X_val, y_val = images[val_mask], labels[val_mask]
    X_test, y_test = images[test_mask], labels[test_mask]

    # Printing number of observations for each label
    print_class_counts(y_train, y_val, y_test)

    # Converts images to RGB if transfer learning is used
    if transfer_learning:
        X_train = tf.image.grayscale_to_rgb(X_train).numpy()
        X_val = tf.image.grayscale_to_rgb(X_val).numpy()
        X_test = tf.image.grayscale_to_rgb(X_test).numpy()

        X_train = tf.image.resize(X_train, [224, 224]).numpy()
        X_val = tf.image.resize(X_val, [224, 224]).numpy()
        X_test = tf.image.resize(X_test, [224, 224]).numpy()

    # Standardizing images
    mean = np.mean(X_train)
    std = np.std(X_train)

    X_train = standardize_images(X_train, mean, std)
    X_val = standardize_images(X_val, mean, std)
    X_test = standardize_images(X_test, mean, std)

    return (X_train, y_train), (X_val, y_val), (X_test, y_test)

def standardize_images(images, mean, std):
    """Standardizes inputted images. Use only on training set."""
    images = (images - mean) / (std + 1e-7)

    return images

def print_class_counts(y_train, y_val, y_test):
    """Prints the number of obseration with each label in train, 
    validation, and test sets."""
    EMOTIONS = {
        0: 'Angry',
        1: 'Disgust',
        2: 'Fear',
        3: 'Happy',
        4: 'Sad',
        5: 'Surprise',
        6: 'Neutral',
    }

    # Calculating number of observation with each label in all splits
    train_counts = np.bincount(y_train, minlength=7)
    val_counts = np.bincount(y_val, minlength=7)
    test_counts = np.bincount(y_test, minlength=7)

    # Printing number of observations with each label
    print("Training Emotions:")
    for i, emotion in EMOTIONS.items():
        print(f'{emotion}: {train_counts[i]}')

    print('\nValidation Emotions:')
    for i, emotion in EMOTIONS.items():
        print(f'{emotion}: {val_counts[i]}')
    
    print('\nTest Emotions:')
    for i, emotion in EMOTIONS.items():
        print(f'{emotion}: {test_counts[i]}')
    
def set_seed(seed):
    """Sets seed in Python, NumPy, and TensorFlow."""
    # Setting seed
    random.seed(seed)
    np.random.seed(seed)
    tf.random.set_seed(seed)

def one_hot_encode(y_train, y_val, y_test):
    # One-hot encoding train, validation, and test labels
    y_train_one_hot = tf.one_hot(y_train, depth=7)
    y_val_one_hot = tf.one_hot(y_val, depth=7)
    y_test_one_hot = tf.one_hot(y_test, depth=7)

    return y_train_one_hot, y_val_one_hot, y_test_one_hot

def dataset_pipeline(
        x_train, y_train,
        x_val, y_val,
        x_test, y_test,
        seed=1,
        batch_size=128,
):
    """Creates training, validation, and test datasets."""
    AUTOTUNE = tf.data.AUTOTUNE

    y_train, y_val, y_test = one_hot_encode(
        y_train, y_val, y_test
    )

    augmentation = tf.keras.Sequential([
        tf.keras.layers.RandomFlip('horizontal', seed=seed),
        tf.keras.layers.RandomRotation(
            0.05,
            fill_mode='nearest',
            seed=seed),
        tf.keras.layers.RandomZoom(
            0.05,
            fill_mode='nearest',
            seed=seed
            )
    ])

    def augment(image, label):
        image = augmentation(image, training=True)
        return image, label
    
    train_ds = (
        tf.data.Dataset.from_tensor_slices((x_train, y_train))
        .shuffle(
            buffer_size=4096,
            seed=seed,
            reshuffle_each_iteration=True
        )
        .map(augment, num_parallel_calls=AUTOTUNE)
        .batch(batch_size)
        .prefetch(AUTOTUNE)
    )

    val_ds = (
        tf.data.Dataset.from_tensor_slices((x_val, y_val))
        .batch(batch_size)
        .prefetch(AUTOTUNE)
    )

    test_ds = (
        tf.data.Dataset.from_tensor_slices((x_test, y_test))
        .batch(batch_size)
        .prefetch(AUTOTUNE)
    )

    return train_ds, val_ds, test_ds

def baseline_dataset_pipeline(
        x_train, y_train,
        x_val, y_val,
        x_test, y_test,
        seed=1,
        batch_size=128,
):
    """Creates training, validation, and test datasets for baseline model."""
    AUTOTUNE = tf.data.AUTOTUNE
    
    y_train, y_val, y_test = one_hot_encode(
        y_train, y_val, y_test
    )

    train_ds = (
        tf.data.Dataset.from_tensor_slices((x_train, y_train))
        .shuffle(
            buffer_size=4096,
            seed=seed,
            reshuffle_each_iteration=True
        )
        .batch(batch_size)
        .prefetch(AUTOTUNE)
    )

    val_ds = (
        tf.data.Dataset.from_tensor_slices((x_val, y_val))
        .batch(batch_size)
        .prefetch(AUTOTUNE)
    )

    test_ds = (
        tf.data.Dataset.from_tensor_slices((x_test, y_test))
        .batch(batch_size)
        .prefetch(AUTOTUNE)
    )

    return train_ds, val_ds, test_ds