import argparse
import json
import time
from pathlib import Path
import tensorflow as tf
from tensorflow import keras


from activations_and_losses import LabelSmoothingCrossEntropy, FocalLossMultiClass, MacroF1Meter
from models import build_model
from preprocessing import preprocessing, set_seed, dataset_pipeline, baseline_dataset_pipeline, transfer_dataset_pipeline

ROOT = Path(__file__).resolve().parent.parent

def get_loss(name):
    """Returns the loss function matching the inputted name."""
    if name == 'ce':
        return keras.losses.CategoricalCrossentropy(from_logits=True)
    
    if name == 'ls':
        return LabelSmoothingCrossEntropy(0.1)
    
    if name == 'focal':
        return FocalLossMultiClass(gamma=2.0, alpha=None)
    
    raise ValueError(f'Unknown loss name: {name}.')

def parse_args():
    """Reads command-line inputs for model training."""
    parser = argparse.ArgumentParser(description='Trains a FER-2013 model.')

    # Defining CLI terminal arguments for model training
    parser.add_argument(
        '--model',
        choices=['baseline', 'augmented', 'custom', 'transfer'],
        default='custom',
    )

    parser.add_argument(
        '--fine_tune',
        action='store_true'
    )

    parser.add_argument(
        '--activation',
        choices=['relu', 'swish', 'hardswish'],
        default='swish'
    )

    parser.add_argument(
        '--loss',
        choices=['ce', 'ls', 'focal'],
        default='ce'
    )

    parser.add_argument(
        '--block',
        choices=['residual', 'plain'],
        default='residual'
    )

    parser.add_argument(
        '--no-se',
        action='store_true'
    )

    parser.add_argument(
        '--batch-size',
        type=int,
        choices=[32, 64, 128],
        default=128
    )

    parser.add_argument(
        '--epochs',
        type=int,
        default=20,
    )

    parser.add_argument(
        '--lr',
        type=float,
        default=0.001
    )

    parser.add_argument(
        '--seed',
        type=int,
        default=1
    )

    return parser.parse_args()

def get_run_name(args):
    """Builds a unique name for a model training run based on its arguments."""
    if args.model == 'custom':
        se = 'no_se' if args.no_se else 'se'
        
        return f'{args.model}_{args.activation}_{args.loss}_{args.block}_{se}'

    if args.model == 'transfer' and args.fine_tune:
        return f'transfer_finetune_{args.loss}'

    return f'{args.model}_{args.loss}'

def main():
    """Runs training defined by CLI terminal input arguments"""
    args = parse_args()
    run_name = get_run_name(args)
    set_seed(args.seed)

    # Preprocessing and splitting dataset
    (x_train, y_train), (x_val, y_val), (x_test, y_test) = preprocessing(transfer_learning=(args.model == 'transfer'))

    # Determining model pipeline (augmentation or not)
    if args.model == 'baseline':
        pipeline = baseline_dataset_pipeline
    
    elif args.model == 'transfer':
        pipeline = transfer_dataset_pipeline
    
    else:
        pipeline = dataset_pipeline

    # Applying data pipeline
    train_ds, val_ds, test_ds = pipeline(
        x_train, y_train,
        x_val, y_val,
        x_test, y_test,
        seed=args.seed,
        batch_size=args.batch_size
    )

    # Building model architecture
    if args.model == 'custom':
        model = build_model(
            'custom',
            activation=args.activation,
            block=args.block,
            squeeze_excite=not args.no_se
        )

    elif args.model == 'transfer':
        model = build_model('transfer', fine_tune=args.fine_tune)

        # Starting fine-tuning from the weights of the frozen run
        if args.fine_tune:
            frozen_path = ROOT / 'checkpoints' / f'transfer_{args.loss}.weights.h5'
            model.load_weights(str(frozen_path))

    else:
        model = build_model(args.model)

    # Compiling model
    model.compile(
        optimizer=keras.optimizers.Adam(args.lr),
        loss=get_loss(args.loss),
        metrics=[keras.metrics.CategoricalAccuracy(name='accuracy'),
                 MacroF1Meter(num_classes=7), keras.metrics.TopKCategoricalAccuracy(k=5, name='top5')]
                 )
    
    # Creating output folders if they do not exist
    (ROOT / 'checkpoints').mkdir(parents=True, exist_ok=True)
    (ROOT / 'logs').mkdir(parents=True, exist_ok=True)
    (ROOT / 'results').mkdir(parents=True, exist_ok=True)

    # Saving best model weights
    checkpoint_path = ROOT / 'checkpoints' / f'{run_name}.weights.h5'

    checkpoint = keras.callbacks.ModelCheckpoint(
        str(checkpoint_path),
        monitor='val_accuracy',
        mode='max',
        save_best_only=True,
        save_weights_only=True
    )

    # Logging training curves for TensorBoard
    tensorboard = keras.callbacks.TensorBoard(
        log_dir=str(ROOT / 'logs' / run_name)
    )

    # Timing model training
    start = time.time()

    # Training model
    history = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=args.epochs,
        callbacks=[checkpoint, tensorboard]
    )

    # Ending model training time
    train_seconds = time.time() - start

    # Saving model weights
    model.load_weights(str(checkpoint_path))

    # Evaluating model
    test_metrics = model.evaluate(test_ds, return_dict=True)
    
    # Saving training results
    results = {
        'run_name': run_name,
        'args': vars(args),
        'params': model.count_params(),
        'train_seconds': train_seconds,
        'history': {
            name: [float(value) for value in values]
            for name, values in history.history.items()
        },
        'test': {
            name: float(value)
            for name, value in test_metrics.items()
        }
    }

    results_path = ROOT / 'results' / f'{run_name}.json'

    with open(results_path, 'w') as file:
        json.dump(results, file, indent=2)

    print(f'Saved results to {results_path}')


if __name__ == '__main__':
    main()