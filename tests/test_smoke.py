import tensorflow as tf
from models import build_model

NUM_CLASSES = 7
IMAGE_SHAPE = (48, 48, 1)
BATCH_SIZE = 4

def test_model_initialization():
    model = build_model()

    assert model is not None
    assert len(model.layers) > 0

def test_model_forward_pass():
    model = build_model()

    x = tf.random.uniform(
        (BATCH_SIZE, *IMAGE_SHAPE)
    )

    output = model(x, training=False)

    assert output.shape == (BATCH_SIZE, NUM_CLASSES)

def test_model_predictions_are_valid():
    model = build_model()

    x = tf.random.uniform(
        (BATCH_SIZE, *IMAGE_SHAPE)
    )

    predictions = model(x, training=False)
    probabilities = tf.nn.softmax(predictions, axis=-1)

    assert tf.reduce_all(
        tf.math.is_finite(predictions)
    )

    assert tf.reduce_all(probabilities >= 0.0)
    assert tf.reduce_all(probabilities <= 1.0)

    sums = tf.reduce_sum(probabilities, axis=1)

    tf.debugging.assert_near(
        sums,
        tf.ones(BATCH_SIZE),
        atol=1e-5
    )

def test_model_loss_calculation():
    model = build_model()

    x = tf.random.uniform(
        (BATCH_SIZE, *IMAGE_SHAPE)
    )

    labels = tf.constant([0, 1, 2, 3])

    predictions = model(x, training=False)

    loss = tf.keras.losses.sparse_categorical_crossentropy(
        labels,
        predictions,
        from_logits=True
    )

    assert tf.reduce_all(tf.math.is_finite(loss))

def test_model_gradient_flow():
    model = build_model()

    x = tf.Variable(
        tf.random.uniform(
            (BATCH_SIZE, *IMAGE_SHAPE)
        )
    )

    labels = tf.constant([0, 1, 2, 3])

    with tf.GradientTape() as tape:
        predictions = model(x, training=True)

        loss = tf.reduce_mean(
            tf.keras.losses.sparse_categorical_crossentropy(
                labels,
                predictions
            )
        )

    gradients = tape.gradient(
        loss,
        model.trainable_variables
    )

    assert len(gradients) > 0
    assert all(g is not None for g in gradients)

    for gradient in gradients:
        assert tf.reduce_all(
            tf.math.is_finite(gradient)
        )