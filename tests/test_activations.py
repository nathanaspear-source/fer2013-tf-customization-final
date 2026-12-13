import pytest
import tensorflow as tf
from activations_and_losses import Swish, HardSwishLayer


@pytest.mark.parametrize('layer_class', [Swish, HardSwishLayer])
def test_activation_keeps_shape(layer_class):
    """Tests that each activation's output shape matches its input shape."""
    # Makes a batch of synthetic feature maps
    x = tf.random.normal((4, 12, 12, 8))

    y = layer_class()(x)

    # Checking shape is unchanged
    assert y.shape == x.shape

@pytest.mark.parametrize('layer_class', [Swish, HardSwishLayer])
def test_activation_output_is_finite(layer_class):
    """Tests that each activation's output is finite for very large and very small inputs."""
    # Using extreme values and the hard swish boundaries -3 and 3
    x = tf.constant([-1000.0, -3.0, 0.0, 3.0, 1000.0])

    y = layer_class()(x)

    assert tf.reduce_all(tf.math.is_finite(y))

def test_swish_matches_formula():
    """Tests that Swish with beta of 1 equals x * sigmoid(x)."""
    x = tf.random.normal((4, 8))

    y = Swish()(x)

    # Comparing layer output to the Swish formula
    tf.debugging.assert_near(y, x * tf.sigmoid(x), atol=1e-6)

def test_hard_swish_known_values():
    """Tests hard swish output at known points in each of its three regions."""
    x = tf.constant([-4.0, -3.0, 0.0, 3.0, 4.0])

    y = HardSwishLayer()(x)

    # Expecting 0 at or below -3, 0 at 0, and x at or above 3
    tf.debugging.assert_near(y, [0.0, 0.0, 0.0, 3.0, 4.0], atol=1e-6)

@pytest.mark.parametrize('layer_class', [Swish, HardSwishLayer])
def test_activation_gradient_is_finite(layer_class):
    """Tests that gradients flow through each activation and are finite."""
    x = tf.random.normal((4, 8))
    layer = layer_class()

    with tf.GradientTape() as tape:
        # Watching x since it is not a trainable variable
        tape.watch(x)
        y = layer(x)

    # Calculating gradient of output with respect to input
    gradient = tape.gradient(y, x)

    # Checking gradient exists and is finite
    assert gradient is not None
    assert tf.reduce_all(tf.math.is_finite(gradient))

def test_hard_swish_custom_gradient():
    """Tests the custom backward pass of hard swish against its expected gradients."""
    x = tf.constant([-4.0, 0.0, 1.5, 4.0])
    layer = HardSwishLayer()

    with tf.GradientTape() as tape:
        tape.watch(x)
        y = layer(x)

    gradient = tape.gradient(y, x)

    # Expecting 0 below -3, x / 3 + 0.5 between -3 and 3, and 1 above 3
    tf.debugging.assert_near(gradient, [0.0, 0.5, 1.0, 1.0], atol=1e-6)


def test_swish_learnable_beta():
    """Tests that learnable beta adds one trainable weight that receives a gradient."""
    x = tf.random.normal((4, 8))

    # Checking Swish has no trainable weights when beta is fixed
    fixed = Swish(learnable_beta=False)
    fixed(x)
    assert len(fixed.trainable_variables) == 0

    learnable = Swish(learnable_beta=True)

    with tf.GradientTape() as tape:
        loss = tf.reduce_mean(learnable(x))

    # Calculating gradient of loss with respect to beta
    gradients = tape.gradient(loss, learnable.trainable_variables)

    # Checking beta is the only trainable weight and its gradient is finite
    assert len(learnable.trainable_variables) == 1
    assert gradients[0] is not None
    assert tf.math.is_finite(gradients[0])
