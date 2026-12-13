import json
from pathlib import Path
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator

# Getting Root file path to more easily get to other directories
ROOT = Path(__file__).resolve().parent.parent

# Model every other model will be compared against in ablation table
REFERENCE_RUN = 'custom_swish_ce_residual_se'

# Compares different model types (baseline, augmented, transfer frozen + fine tuned, and custom)
MODEL_RUNS = [
    ('Baseline CNN', 'baseline_ce'),
    ('Augmented CNN', 'augmented_ce'),
    ('EfficientNet-B0 (frozen)', 'transfer_ce'),
    ('EfficientNet-B0 (fine-tuned)', 'transfer_finetune_ce'),
    ('Custom (Swish, CE, ResidualConv + SE)', REFERENCE_RUN)
]

# Compares all of the different activation functions
ACTIVATION_RUNS = [
    ('ReLU', 'custom_relu_ce_residual_se'),
    ('Swish', REFERENCE_RUN),
    ('Hard-Swish', 'custom_hardswish_ce_residual_se')
]

# Compares different loss functions
LOSS_RUNS = [
    ('Cross-entropy', REFERENCE_RUN),
    ('Label smoothing (0.1)', 'custom_swish_ls_residual_se'),
    ('Focal (gamma 2)', 'custom_swish_focal_residual_se')
]

# Compares plain vs custom layers with ResidualConv and SqeezeExcite2d
LAYER_RUNS = [
    ('ResidualConv + SE', REFERENCE_RUN),
    ('Plain conv, no SE', 'custom_swish_ce_plain_no_se')
]

# Labels for all custom model runs (only used if they are the best performing custom model)
CUSTOM_LABELS = {
    'custom_relu_ce_residual_se': 'Custom (ReLU, CE, ResidualConv + SE)',
    'custom_hardswish_ce_residual_se': 'Custom (Hard-Swish, CE, ResidualConv + SE)',
    'custom_swish_ls_residual_se': 'Custom (Swish, LS, ResidualConv + SE)',
    'custom_swish_focal_residual_se': 'Custom (Swish, Focal, ResidualConv + SE)',
    'custom_swish_ce_plain_no_se': 'Custom (Swish, CE, plain, no SE)'
}

MODEL_HEADER = ['Model', 'Params', 'Best val acc', 'Test acc', 'Test macro-F1', 'Test top-5', 'Size (MB)', 'Latency (ms/img)', 'Train time (min)']
ABLATION_HEADER = ['Variant', 'Params', 'Best val acc', 'Test acc', 'Test macro-F1', 'Test top-5']


def load_json(path):
    """Loads json file and returns None if it does not exist."""
    if not path.exists():
        return None

    with open(path, 'r', encoding='utf-8') as file:
        return json.load(file)

def load_runs(runs):
    """Returns training and evaluation results for each run that has a results file."""
    loaded = []

    # Skipping runs that have not been trained yet
    for label, run_name in runs:
        results = load_json(ROOT / 'results' / f'{run_name}.json')

        if results is None:
            print(f'Skipping {run_name}: no results file found.')
            continue

        evaluation = load_json(ROOT / 'results' / 'eval' / f'{run_name}.json')
        loaded.append((label, results, evaluation))

    return loaded

def find_best_custom_run():
    """Returns name of custom run with highest best validation accuracy."""
    best_name, best_val = None, -1.0

    # Comparing best validation accuracy across all custom runs
    for path in sorted((ROOT / 'results').glob('custom_*.json')):
        results = load_json(path)
        val = max(results['history']['val_accuracy'])

        if val > best_val:
            best_name, best_val = results['run_name'], val

    return best_name

def percent(value):
    """Formats a fraction as a percentage with one decimal."""
    return f'{value * 100:.1f}%'

def ablation_row(label, results):
    """Builds table row of accuracy metrics for one run."""
    test = results['test']

    return [
        label,
        f'{results["params"]:,}',
        percent(max(results['history']['val_accuracy'])),
        percent(test['accuracy']),
        f'{test["macro_f1"]:.3f}',
        percent(test['top5'])
    ]

def model_row(label, results, evaluation):
    """Builds model comparison table row including size, latency and training time."""
    row = ablation_row(label, results)

    # Showing a dash when the run has not been evaluated yet
    if evaluation is None:
        row += ['-', '-']
    else:
        row += [f'{evaluation["size_mb"]:.2f}', f'{evaluation["latency_ms"]:.2f}']

    row.append(f'{results["train_seconds"] / 60:.1f}')

    return row

def markdown_table(title, header, rows):
    """Returns markdown table with a heading as a string."""
    lines = [f'## {title}', '', '| ' + ' | '.join(header) + ' |']
    lines.append('|' + '---|' * len(header))

    for row in rows:
        lines.append('| ' + ' | '.join(row) + ' |')

    return '\n'.join(lines) + '\n'

def plot_training_curves(groups):
    """Creates and saves validation accuracy curves with one subplot per group."""
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))

    # Plotting validation accuracy per epoch for each run in each group
    for ax, (title, loaded) in zip(axes.flat, groups):
        for label, results, _ in loaded:
            val_acc = results['history']['val_accuracy']
            epochs = range(1, len(val_acc) + 1)
            ax.plot(epochs, [value * 100 for value in val_acc], label=label)

        ax.set_title(title)
        ax.set_xlabel('Epoch')
        ax.xaxis.set_major_locator(MaxNLocator(integer=True))
        ax.set_ylabel('Validation accuracy (%)')
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8)

    # Creating directory for figures to be saved if it doesn't already exist
    (ROOT / 'results' / 'figures').mkdir(parents=True, exist_ok=True)

    # Saving and closing plot
    figure_path = ROOT / 'results' / 'figures' / 'training_curves.png'
    plt.tight_layout()
    plt.savefig(figure_path, bbox_inches='tight')
    plt.close(fig)

    return figure_path

def main():
    """Builds ablation tables and training curve figure from saved results."""
    # Adding best custom run to model comparison if it is not the reference run
    model_runs = list(MODEL_RUNS)
    best_run = find_best_custom_run()

    if best_run is not None and best_run != REFERENCE_RUN:
        model_runs.append((CUSTOM_LABELS.get(best_run, best_run) + ' (best custom)', best_run))

    # Loading results for each group
    models = load_runs(model_runs)
    activations = load_runs(ACTIVATION_RUNS)
    losses = load_runs(LOSS_RUNS)
    layers = load_runs(LAYER_RUNS)

    # Building markdown tables
    tables = [
        markdown_table('Model comparison', MODEL_HEADER, [model_row(*run) for run in models]),
        markdown_table('Activation ablation (CE, ResidualConv + SE)', ABLATION_HEADER, [ablation_row(label, results) for label, results, _ in activations]),
        markdown_table('Loss ablation (Swish, ResidualConv + SE)', ABLATION_HEADER, [ablation_row(label, results) for label, results, _ in losses]),
        markdown_table('Layer ablation (Swish, CE)', ABLATION_HEADER, [ablation_row(label, results) for label, results, _ in layers])
    ]
    text = '\n'.join(tables)
    print('\n' + text)

    # Saving tables to markdown file
    tables_path = ROOT / 'results' / 'tables.md'

    with open(tables_path, 'w', encoding='utf-8') as file:
        file.write('# Results\n\n' + text)

    # Plotting training curves
    figure_path = plot_training_curves([
        ('Model comparison', models),
        ('Activation ablation', activations),
        ('Loss ablation', losses),
        ('Layer ablation', layers)
    ])

    print(f'Saved tables to {tables_path}')
    print(f'Saved figure to {figure_path}')

if __name__ == '__main__':
    main()
