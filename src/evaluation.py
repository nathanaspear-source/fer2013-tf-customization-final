import time
import json
import argparse
import numpy as np
from pathlib import Path
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix, classification_report
import tensorflow as tf
from activations_and_losses import MacroF1Meter
from models import build_model
from preprocessing import preprocessing, baseline_dataset_pipeline
from preprocessing import transfer_dataset_pipeline

ROOT = Path(__file__).resolve().parent.parent

CLASS_NAMES = [
        'Angry',
        'Disgust',
        'Fear',
        'Happy',
        'Sad',
        'Surprise',
        'Neutral'
    ]


def evaluate_split(model, dataset, keep_images=True):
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

        if keep_images:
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
            'images': tf.concat(images, axis=0).numpy() if keep_images else None,
            'confidence': tf.concat(confidence, axis=0).numpy()
    }

def rebuild_model(run_name):
    """Rebuilds model based on run name."""
    # Retrieving CLI terminal inputs that defined model
    with open(ROOT/ 'results' / f'{run_name}.json', 'r', encoding='utf-8') as file:
        results = json.load(file)
        args = results['args']

    # Building model architecture
    if args['model'] == 'custom':
        model = build_model(
            'custom',
            activation=args['activation'],
            block=args['block'],
            squeeze_excite=not args['no_se']
        )
    
    elif args['model'] == 'transfer':
        model = build_model('transfer', fine_tune=args['fine_tune'])


    else:
        model = build_model(args['model'])
    
    # Loading best weights saved during training
    model.load_weights(str(ROOT / 'checkpoints' / f'{run_name}.weights.h5'))

    return model

def retrieve_test_dataset(transfer=False, batch=128):
    """Retrieves test dataset for inputted model type."""
    # Preprocessing and splitting dataset
    (x_train, y_train), (x_val, y_val), (x_test, y_test) = preprocessing(transfer_learning=transfer)

    if transfer:
        _, _, test_ds = transfer_dataset_pipeline(x_train, y_train, x_val, y_val, x_test, y_test, batch_size=batch)

    else:
        _, _, test_ds = baseline_dataset_pipeline(x_train, y_train, x_val, y_val, x_test, y_test, batch_size=batch)

    return test_ds

def save_confusion_matrix(y_true, y_pred, run_name):
    """Creates and saves confusion matrix using seaborn and matplotlib."""
    # Generating confusion matrix
    cm = confusion_matrix(y_true, y_pred, labels=list(range(7)))

    # Creating directory for confusion matrices to be saved if it doesn't already exist
    (ROOT / 'results' / 'figures').mkdir(parents=True, exist_ok=True)

    # Generating and saving confusion matrix plot
    plt.figure(figsize=(8, 6))
    sns.heatmap(
        cm,
        annot=True,
        fmt='d',
        cmap='Blues',
        xticklabels=CLASS_NAMES,
        yticklabels=CLASS_NAMES
    )

    plt.xlabel('Predicted')
    plt.ylabel('True')
    plt.title(run_name)
    plt.savefig(ROOT / 'results' / 'figures' / f'{run_name}_confusion.png', bbox_inches='tight')
    plt.close()

    return cm

def measure_latency(model, dataset, runs=100):
    """Measures time it takes model to classify one image in millisecond"""
    # Keeps single image from 1 batch in dataset
    for x, _ in dataset.take(1):
        image = x[:1]

    # Calling model before timing so setup doesn't affect classification time
    model(image, training=False)

    # Timing model classification
    start = time.perf_counter()
    for r in range(runs):
        model(image, training=False)
    
    # Calculating time and converting it to milliseconds
    ms_run_times = ((time.perf_counter() - start) / runs) * 1000
    
    return ms_run_times

def save_error_samples(metrics, run_name, count=12):
    """Creates and saves error analysis plot."""
    # Retrieving model metrics
    y_true = metrics['y_true']
    y_pred = metrics['y_pred']
    images = metrics['images']
    confidence = metrics['confidence']


    # Finding wrong predictions and sorting from most to least confident
    wrong = np.where(y_true != y_pred)[0]
    wrong = wrong[np.argsort(-confidence[wrong])]

    # Only keeping count number of wrong predictions
    wrong = wrong[:count]

    # Generating error analysis plot
    fig, axes = plt.subplots(3, 4, figsize=(10,8))

    for ax, i in zip(axes.flat, wrong):
        ax.imshow(images[i].squeeze(), cmap='gray')
        ax.set_title(f'{CLASS_NAMES[y_true[i]]} -> {CLASS_NAMES[y_pred[i]]} ({confidence[i]:.2f})', fontsize=9)
        ax.axis('off')

    # Saving and closing plot
    plt.savefig(ROOT / 'results' / 'figures' / f'{run_name}_errors.png', bbox_inches='tight')
    plt.close()

def main():
    """Runs evaluation metrics."""
    # Creating parser to read CLI terminal commands
    parser = argparse.ArgumentParser(description='Evaluates a trained FER-2013 model.')
    parser.add_argument('--run-name', required=True)
    parser.add_argument('--export', action='store_true')

    # Retrieving information about run from CLI terminal arguments
    args = parser.parse_args()
    run_name = args.run_name

    is_transfer = run_name.startswith('transfer')

    # Retrieving metrics
    model = rebuild_model(run_name)
    test_ds = retrieve_test_dataset(transfer=is_transfer)
    metrics = evaluate_split(model, test_ds, keep_images=not is_transfer)
    cm = save_confusion_matrix(metrics['y_true'], metrics['y_pred'], run_name)
    report = classification_report(metrics['y_true'], metrics['y_pred'], labels=list(range(7)), target_names=CLASS_NAMES, output_dict=True, zero_division=0)
    params = model.count_params()
    checkpoint_path = ROOT / 'checkpoints' / f'{run_name}.weights.h5'
    size_mb = checkpoint_path.stat().st_size / 1e6
    latency_ms = measure_latency(model, test_ds)

    if not is_transfer:
        save_error_samples(metrics, run_name)

    # Saving and exporting model
    if args.export:
        export_path = ROOT / 'exports' / run_name
        model.export(str(export_path))
        print(f'Exported model to {export_path}')

    # Compiling metrics into dictionary
    results = {
        'run_name': run_name,
        'accuracy': metrics['accuracy'],
        'macro_f1': metrics['macro_f1'],
        'top1': metrics['top1'],
        'top5': metrics['top5'],
        'params': params,
        'size_mb': size_mb,
        'latency_ms': latency_ms,
        'report': report,
        'cm': cm.tolist()
    }

    # Saving metrics to json file
    (ROOT / 'results' / 'eval').mkdir(parents=True, exist_ok=True)

    with open((ROOT / 'results' / 'eval' / f'{run_name}.json'), 'w', encoding='utf-8') as file:
        json.dump(results, file, indent=2)

    print(f'Accuracy: {metrics["accuracy"]}')
    print(f'Macro-F1: {metrics["macro_f1"]}')
    print(f'Number of Parameters: {params}')
    print(f'Size: {size_mb}')
    print(f'Latency: {latency_ms}')

if __name__ == '__main__':
    main()