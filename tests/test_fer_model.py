import tensorflow as tf
from models import build_model

def test_fer_input_shape():
    model = build_model()

    x = tf.random.uniform((4, 48, 48, 1))

    output = model(x, training=False)
    
    assert output.shape == (4, 7)

def test_fer_output_is_finite():
    model = build_model()

    x = tf.random.uniform((4, 48, 48, 1))

    output = model(x, training=False)

    assert tf.reduce_all(tf.math.is_finite(output))

def test_fer_training_steps():
    model = build_model()

    x = tf.random.uniform((4, 48, 48, 1))
    y = tf.constant([0, 1, 2, 3])

    with tf.GradientTape() as tape:
        predictions = model(x, training=True)

        loss = tf.keras.loss