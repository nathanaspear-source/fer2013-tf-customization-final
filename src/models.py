import random
from pathlib import Path
import numpy as np
import pandas as pd
import tensorflow as tf
from tensorflow.keras import layers, models
from tensorflow.keras.applications import EfficientNetB0

def BaselineCNN():
    """Builds baseline CNN model."""
    inputs = layers.Input(shape=(48, 48))
    x = layers.Reshape((48, 48, 1))(inputs)
    x = layers.Conv2D(32, 3, activation='relu')(x)
    x = layers.BatchNormalization()(x)
    x = layers.Conv2D(64, 3, activation='relu')(x)
    x = layers.BatchNormalization()(x)
    x = layers.MaxPooling2D(2)(x)
    x = layers.Flatten()(x)
    x = layers.Dense(128, activation='relu')(x)
    logits = layers.Dense(7, dtype='float32', name='logits')(x)

    return models.Model(inputs, logits, name='BaselineCNN')

def CustomNET(activation='swish', block='residual', squeeze_excite=True):
    """Builds the custom CNN used for the parameter count and for training."""
    def selected_activation(name):
        if name == 'relu':
            return layers.ReLU()
            
        if name == 'swish':
            return Swish(learnable_beta=False)
            
        if name == 'hardswish':
            return HardSwishLayer()
        raise ValueError(name)

    def conv_stage(x, filters, name):
        if block == 'residual':
            x = ResidualConv(
                units=filters,
                kernel_size=3,
                padding='valid',
                activation=selected_activation(activation),
                dropout=0.0,
                name=f'residual_{name}',
            )(x)
            
        else:
            x = layers.Conv2D(filters, 3, padding='valid', name=f'conv_{name}')(x)
            x = selected_activation(activation)(x)
            
        if squeeze_excite:
            x = SqueezeExcite2d(name=f'se_{name}')(x)
        return x

    inputs = layers.Input(shape=(48, 48))
    x = layers.Reshape((48, 48, 1))(inputs)
    x = conv_stage(x, 32, '32')
    x = conv_stage(x, 64, '64')
    x = layers.GlobalAveragePool2D()(x)
    x = layers.Flatten()(x)
    x = layers.Dense(7)(x)
    x = selected_activation(activation)(x)
    logits = layers.Dense(7, dtype='float32', name='logits')(x)
    return models.Model(inputs, logits, name='CustomCNN')

def Transfer_Learning():
    # Using EfficientNet-B3 trained on the ImageNet dataset as the base for the model without its top
    base = EfficientNetB3(
        include_top=False,
        weights='imagenet',
        input_shape=(224, 224, 3)
    )

    # Freezing the top convolutional layer to retain its feature extraction abilities
    base.trainable = False

    # Building new classifier head for model
    inputs = layers.Input(shape=(224, 224, 3))
    x = data_augmentation(inputs)
    x = base(x, training=False)
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dropout(0.2)(x)
    logits = layers.Dense(7, dtype='float32', name='logits')

    return models.Model(inputs, logits, name="Transfer_Learning")

    #testing