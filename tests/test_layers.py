import pytest
import tensorflow as tf

from activations_and_losses import ResidualConv, SqueezeExcite2d

def test_residual_conv_keeps_shape():
    """Tests that ResidualConv preserves input shape with same padding."""
    # Makes a batch of synthetic feature maps
    x = tf.random.normal((4, 12, 12, 8))

    y = ResidualConv()(x)

    assert y.shape == x.shape

def test_residual_conv_changes_channels():
    """Tests that setting units changes the number of output channels."""
    x = tf.random.normal((4, 12, 12, 8))

    y = ResidualConv(units=16)(x)

    assert y.shape == (4, 12, 12, 16)

def test_residual_conv_valid_padding():
    """Tests that valid padding shrinks height and width by 2 for a 3x3 kernel."""
    x = tf.random.normal((4, 12, 12, 8))

    y = ResidualConv(padding='valid')(x)

    assert y.shape == (4, 10, 10, 8)

def test_residual_conv_output_is_finite():
    """Tests that ResidualConv output is finite in training and inference modes."""
    x = tf.random.normal((4, 12, 12, 8))
    layer = ResidualConv()

    # Checking both modes since batch normalization and dropout behave differently
    assert tf.reduce_all(tf.math.is_finite(layer(x, training=True)))
    assert tf.reduce_all(tf.math.is_finite(layer(x, training=False)))

def test_residual_conv_gradient_flow():
    """Tests that all ResidualConv trainable weights receive finite gradients."""
    x = tf.random.normal((4, 12, 12, 8))
    layer = ResidualConv()

    # Calculating loss from forward pass
    with tf.GradientTape() as tape:
        loss = tf.reduce_mean(tf.square(layer(x, training=True)))

    # Calculating gradients for all trainable weights, including alpha
    gradients = tape.gradient(loss, layer.trainable_variables)

    assert len(gradients) > 0

    # Checking all gradients exist and are finite
    for gradient in gradients:
        assert gradient is not None
        assert tf.reduce_all(tf.math.is_finite(gradient))


def test_residual_conv_has_learnable_alpha():
    """Tests that learnable alpha exists as a trainable weight and starts near 1."""
    x = tf.random.normal((4, 12, 12, 8))
    layer = ResidualConv(learnable_alpha=True, alpha_init=1.0)

    # Calling layer once so its weights are built
    layer(x)

    names = [variable.name for variable in layer.trainable_variables]

    # Checking alpha_raw is trainable and alpha equals its initial value
    assert any('alpha_raw' in name for name in names)
    tf.debugging.assert_near(layer.alpha, 1.0, atol=1e-3)


def test_squeeze_excite_keeps_shape():
    """Tests that SqueezeExcite2d preserves input shape."""
    x = tf.random.normal((4, 12, 12, 32))

    y = SqueezeExcite2d()(x)

    assert y.shape == x.shape


def test_squeeze_excite_gate_range():
    """Tests that the squeeze and excitation gate never increases output magnitude."""
    x = tf.random.normal((4, 12, 12, 32))

    y = SqueezeExcite2d()(x)

    # Gate is a sigmoid between 0 and 1, so output cannot exceed input
    assert tf.reduce_all(tf.math.is_finite(y))
    assert tf.reduce_all(tf.abs(y) <= tf.abs(x))


def test_squeeze_excite_gradient_flow():
    """Tests that all SqueezeExcite2d trainable weights receive finite gradients."""
    x = tf.random.normal((4, 12, 12, 32))
    layer = SqueezeExcite2d()

    # Calculating loss from forward pass
    with tf.GradientTape() as tape:
        loss = tf.reduce_mean(tf.square(layer(x)))

    gradients = tape.gradient(loss, layer.trainable_variables)

    assert len(gradients) > 0

    # Checking all gradients exist and are finite
    for gradient in gradients:
        assert gradient is not None
        assert tf.reduce_all(tf.math.is_finite(gradient))


def test_squeeze_excite_rejects_wrong_input_shape():
    """Tests that SqueezeExcite2d raises an error for input that is not 4-dimensional."""
    # Makes a 2-dimensional input with no height or width
    x = tf.random.normal((4, 32))

    with pytest.raises(ValueError):
        SqueezeExcite2d()(x)
