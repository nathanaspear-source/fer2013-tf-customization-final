import math
import tensorflow as tf
from tensorflow import keras
from activations_and_losses import LabelSmoothingCrossEntropy, LabelSmoothingCE

def test_lsce_matches_built_in():
    """Tests that custom label smoothing matches Keras built-in alternative."""
    # Producing random logits and one-hot encoded labels to test losses.
    logits = tf.random.normal((16, 7))
    labels = tf.one_hot(tf.random.uniform((16,), 0, 7, tf.int32), 7)

    custom = LabelSmoothingCrossEntropy(0.1)(labels, logits)
    built_in = LabelSmoothingCE(0.1)(labels, logits)

    assert math.isclose(float(custom), float(built_in), abs_tol=1e-5), "Custom and Keras built-in losses differ."

def test_lsce_zero_epsilon_matches_ce():
    """Tests that custom and built-in categorical crossentropy losses produce same value with e=0."""
    # Producing random logits and one-hot encoded labels to test losses.
    logits = tf.random.normal((16, 7))
    labels = tf.one_hot(tf.random.uniform((16,), 0, 7, tf.int32), 7)

    loss = keras.losses.CategoricalCrossentropy(from_logits=True)(labels, logits)
    custom_loss = LabelSmoothingCrossEntropy(0.0)(labels, logits)

    assert math.isclose(float(custom_loss), float(loss), abs_tol=1e-5), "Custom and Keras built-in losses differ when epsilon is 0."
    

def test_extreme_finite_logits():
    """Tests if loss is finite with extremely large logits."""
    # Producing random logits and one-hot encoded labels to test losses.

    logits = tf.random.normal((16, 7))
    labels = tf.one_hot(tf.random.uniform((16,), 0, 7, tf.int32), 7)
    
    loss = LabelSmoothingCrossEntropy(0.1)(labels, logits * 1000)
    assert math.isfinite(float(loss)), "Loss is not finite."