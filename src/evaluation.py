import tensorflow as tf
from activations_and_losses import MacroF1Meter

def evaluate_split(model, dataset):
    """Returns model evaluation metrics for inputted model and dataset."""
    accuracy = tf.keras.metrics.CategoricalAccuracy()
    top1 = tf.keras.metrics.TopKCategoricalAccuracy(k=1)
    top5 = tf.keras.metrics.TopKCategoricalAccuracy(k=5)
    macro_f1 = MacroF1Meter(num_classes=7)
    true_ids, pred_ids, images, confidence = [], [], [], []

    # Looping through each batch
    for x, y in dataset:
        logits = model(x, training=False)
        probs = tf.nn.softmax(logits, axis=-1)
        accuracy.update_state(y, logits)
        top1.update_state(y, logits)
        top5.update_state(y, logits)
        macro_f1.update_state(y, logits)
        true_ids.append(tf.argmax(y, axis=-1, output_type=tf.int32))
        pred_ids.append(tf.argmax(logits, axis=-1, output_type=tf.int32))
        images.append(x)
        confidence.append(tf.reduce_max(probs, axis=-1))

    # Calculating and returning model evaluation metrics
    return {
            'accuracy': float(accuracy.result()),
            'macro_f1': float(macro_f1.result()),
            'top1': float(top1.result()),
            'top5': float(top5.result()),
            'y_true': tf.concat(true_ids, axis=0).numpy(),
            'y_pred': tf.concat(pred_ids, axis=0).numpy(),
            'images': tf.concat(images, axis=0).numpy(),
            'confidence': tf.concat(confidence, axis=0).numpy()
    }