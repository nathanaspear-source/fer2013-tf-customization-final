from tensorflow.keras import layers, models
from tensorflow.keras.applications import EfficientNetB0
from activations_and_losses import Swish, HardSwishLayer, ResidualConv, SqueezeExcite2d

def BaselineCNN():
    """Builds baseline CNN model."""
    # First stage with 32 filters
    inputs = layers.Input(shape=(48, 48, 1))
    x = layers.Conv2D(32, 3, padding='same', use_bias=False)(inputs)
    x = layers.BatchNormalization()(x)
    x = layers.ReLU()(x)
    x = layers.MaxPooling2D(2)(x)

    # Second stage with 64 filters
    x = layers.Conv2D(64, 3, padding='same', use_bias=False)(x)
    x = layers.BatchNormalization()(x)
    x = layers.ReLU()(x)
    x = layers.MaxPooling2D(2)(x)

    # Third stage with 128 filters
    x = layers.Conv2D(128, 3, padding='same', use_bias=False)(x)
    x = layers.BatchNormalfization()(x)
    x = layers.ReLU()(x)
    
    x = layers.GlobalAveragePooling2D()(x)
    logits = layers.Dense(7, dtype='float32', name='logits')(x)

    return models.Model(inputs, logits, name='BaselineCNN')

def CustomNET(activation='swish', block='residual', squeeze_excite=True):
    """Builds the custom CNN used for the parameter count and for training."""
    def selected_activation(name):
        """Returns selected activation function (ReLU or custom Swish or Hard Swish)."""
        if name == 'relu':
            return layers.ReLU()
            
        if name == 'swish':
            return Swish(learnable_beta=False)
            
        if name == 'hardswish':
            return HardSwishLayer()
        raise ValueError(name)

    def conv_stage(x, filters, name):
        """Builds single convolution stage of the custom model."""
        # Uses custom residual block
        if block == 'residual':
            x = ResidualConv(
                units=filters,
                kernel_size=3,
                padding='valid',
                activation=selected_activation(activation),
                dropout=0.0,
                name=f'residual_{name}',
            )(x)
        
        # Uses plain convolution with batch normalization and activation
        else:
            x = layers.Conv2D(filters, 3, padding='valid', name=f'conv_{name}')(x)
            x = layers.BatchNormalization(name=f'bn_{name}')(x)
            x = selected_activation(activation)(x)
            
        # Applying squeeze and excitation
        if squeeze_excite:
            x = SqueezeExcite2d(name=f'se_{name}')(x)
        return x

    inputs = layers.Input(shape=(48, 48, 1))
    x = conv_stage(inputs, 32, '32')
    x = layers.MaxPooling2D(2)(x)
    x = conv_stage(x, 64, '64')
    x = layers.MaxPooling2D(2)(x)
    x = conv_stage(x, 128, '128')
    x = layers.GlobalAveragePooling2D()(x)
    logits = layers.Dense(7, dtype='float32', name='logits')(x)
    return models.Model(inputs, logits, name='CustomCNN')

def Transfer_Learning(fine_tune=False):
    """Defines transfer learning model."""
    # Using EfficientNet-B0 trained on the ImageNet dataset as the base for the model without its top
    base = EfficientNetB0(
        include_top=False,
        weights='imagenet',
        input_shape=(224, 224, 3)
    )

    # Freezing the base to retain its feature extraction abilities
    base.trainable = False

    # If fine tuning is true, then train the base, otherwise don't
    if fine_tune:
        base.trainable = True

        # Freezing all layers except last 30 so feature recognition is preserved
        for layer in base.layers[:-30]:
            layer.trainable = False

        # Freezing only batch normalized layers to avoid training destabilization
        for layer in base.layers[-30:]:
            if isinstance(layer, layers.BatchNormalization):
                layer.trainable = False

    # Building new classifier head for model
    inputs = layers.Input(shape=(224, 224, 3))
    x = base(inputs, training=False)
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dropout(0.2)(x)
    logits = layers.Dense(7, dtype='float32', name='logits')(x)

    return models.Model(inputs, logits, name="Transfer_Learning")

def build_model(name='custom', **kwargs):
    """Returns the model matching the inputted name."""
    if name in ('baseline', 'augmented'):
        return BaselineCNN()
    
    if name == 'custom':
        return CustomNET(**kwargs)
    
    if name == 'transfer':
        return Transfer_Learning(**kwargs) 
    
    raise ValueError(f'Unknown model name: {name}')

