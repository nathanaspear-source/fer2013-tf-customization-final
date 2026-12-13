import tensorflow as tf
from models import build_model

def test_fer_input_shape():
    """Tests dataset has correct input shape."""
    model = build_model()

    x = tf.random.uniform((4, 48, 48, 1))

    output = model(x, training=False)
    
    assert output.shape == (4, 7)

def test_fer_output_is_finite():
    """Tests that the output of the model is finite."""
    model = build_model()

    x = tf.random.uniform((4, 48, 48, 1))

    output = model(x, training=False)

    assert tf.reduce_all(tf.math.is_finite(output))

def test_fer_training_steps():
    """Tests all training steps for model, inlcuding gradient calculations."""
    model = build_model()

    # Makes a batch of synthetic data
    x = tf.random.uniform((4, 48, 48, 1))
    y = tf.constant([0, 1, 2, 3])

    with tf.GradientTape() as tape:
        predictions = model(x, training=True)

        # Calculating loss
        loss = tf.keras.losses.sparse_categorical_crossentropy(
        y,
        predictions,
        from_logits=True
        )

        loss = tf.math.reduce_mean(loss)

    # Calculating and applying gradients
    gradients = tape.gradient(loss, model.trainable_variables)
    optimizer = tf.keras.optimizers.Adam(learning_rate=1e-3)
    optimizer.apply_gradients(zip(gradients, model.trainable_variables))

    # Checking loss is finite
    assert tf.math.is_finite(loss)

    # Checking all graidents exist and are finite
    for variable, gradient in zip(model.trainable_variables, gradients):
        assert gradient is not None
        assert tf.reduce_all(tf.math.is_finite(gradient))


        