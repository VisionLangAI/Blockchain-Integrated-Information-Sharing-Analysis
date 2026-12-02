# HMAT Two-Dataset Implementation

## 1. Overview

This project provides a Python implementation of a Hierarchical Multi-Head Attention Transformer (HMAT) pipeline for two wireless sensor network datasets:

- A binary WSN malicious-activity dataset.
- The five-class WSN-DS dataset.

The script loads both CSV files, preprocesses numerical predictors, creates k-nearest-neighbour-derived features, trains HMAT, evaluates test predictions, trains selected machine-learning baselines, and saves metrics, predictions, and figures.


## 2. Project files

```text
project/
├── hmat_two_datasets_pipeline.py
├── binary_wsn.csv
├── wsnds.csv
└── hmat_outputs/
```

The two CSV files are input data. The output directory is created automatically.

## 3. Requirements

- Python 3.9 or later
- pandas
- NumPy
- scikit-learn
- Matplotlib
- PyTorch

Install the packages:

```bash
pip install pandas numpy scikit-learn matplotlib torch
```

For a CUDA-enabled PyTorch installation, install the build compatible with the installed NVIDIA driver and CUDA runtime from the official PyTorch installation selector.

## 4. Input datasets

### 4.1 Binary WSN dataset

The default target column is:

```text
malicious_activity_flag
```

The target must contain exactly two classes. The script automatically excludes columns named `node_id`, `blockchain_tx_id`, and `ipfs_data_hash` from the numeric predictor set. Review all remaining columns before training to ensure that identifiers, post-event fields, or target-derived variables do not cause data leakage.

### 4.2 WSN-DS dataset

The WSN-DS target column must be supplied if it is not automatically detected. Common candidate names checked by the script include:

- `class`
- `attack_type`
- `label`
- `category`
- `target`

The target should contain the five intended categories: Normal, Blackhole, Grayhole, Flooding, and Scheduling. Check the actual CSV schema and class labels before running the script.

## 5. Run the pipeline

Place both CSV files and the Python script in the same directory. Run:

```bash
python hmat_two_datasets_pipeline.py --binary_csv binary_wsn.csv --wsnds_csv wsnds.csv --binary_target malicious_activity_flag --wsnds_target class
```

Replace `class` with the actual WSN-DS target column name.

To change the output directory:

```bash
python hmat_two_datasets_pipeline.py --binary_csv binary_wsn.csv --wsnds_csv wsnds.csv --binary_target malicious_activity_flag --wsnds_target class --output results
```

To change the main training settings:

```bash
python hmat_two_datasets_pipeline.py --binary_csv binary_wsn.csv --wsnds_csv wsnds.csv --binary_target malicious_activity_flag --wsnds_target class --epochs 50 --batch_size 128 --learning_rate 0.001 --neighbors 8 --patience 10 --seed 42
```

## 6. Available command-line arguments

| Argument | Default | Description |
|---|---|---|
| `--binary_csv` | Required | Path to the binary WSN CSV file |
| `--wsnds_csv` | Required | Path to the WSN-DS CSV file |
| `--binary_target` | `malicious_activity_flag` | Binary dataset target column |
| `--wsnds_target` | Automatic detection | WSN-DS target column |
| `--output` | `hmat_outputs` | Output directory |
| `--test_size` | `0.20` | Test-set proportion |
| `--seed` | `42` | Random seed |
| `--epochs` | `50` | Maximum training epochs |
| `--batch_size` | `128` | Training batch size |
| `--learning_rate` | `0.001` | AdamW learning rate |
| `--neighbors` | `8` | Number of nearest neighbours used for graph-derived features |
| `--patience` | `10` | Early-stopping patience |

## 7. Processing workflow

For each dataset, the script performs the following operations:

1. Loads the CSV file.
2. Locates and encodes the target column.
3. Selects numerical and Boolean predictor columns.
4. Removes constant predictors and selected identifier/metadata fields.
5. Creates a stratified training and test split.
6. Fits median imputation and standardization on the training partition.
7. Constructs k-nearest-neighbour-derived features using the training partition as the reference.
8. Groups predictors according to feature-name patterns.
9. Creates a stratified validation partition from the training data.
10. Trains HMAT using AdamW, class-weighted cross-entropy, gradient clipping, and early stopping.
11. Generates test probabilities and predicted classes.
12. Calculates classification metrics and saves model outputs.
13. Trains the included tree-based baseline models.
14. Saves figures, CSV files, JSON metrics, and the trained model checkpoint.

## 8. HMAT architecture

The implementation contains:

- Feature-group projection layers.
- Multi-head self-attention over feature-group tokens.
- Hierarchical attention over the projected group representations.
- A graph-feature projection branch.
- Residual connections and layer normalization.
- A feature-refinement block.
- A final classification head.

The feature groups are assigned using column-name patterns. These rules are generic defaults and should be checked against the exact feature-group definitions used in the research methodology.

## 9. Output files

The script creates one output subdirectory for each dataset.

```text
hmat_outputs/
├── binary/
│   ├── hmat_metrics.json
│   ├── hmat_model.pt
│   ├── test_predictions.csv
│   ├── test_probabilities.csv
│   ├── baseline_results.csv
│   ├── feature_list.csv
│   ├── confusion_matrix.png
│   ├── roc_curve.png
│   ├── class_distribution.png
│   ├── class_distribution.csv
│   ├── correlation_heatmap.png
│   └── correlation_heatmap.csv
└── wsnds/
    └── ...
```

The files contain:

- `hmat_metrics.json`: overall metrics, classification report, confusion matrix, data counts, feature columns, and training information.
- `hmat_model.pt`: trained PyTorch model state and architecture metadata.
- `test_predictions.csv`: actual and predicted class labels.
- `test_probabilities.csv`: actual labels and predicted class probabilities.
- `baseline_results.csv`: metrics and timing for the included baseline models.
- `feature_list.csv`: selected predictor names.
- `confusion_matrix.png`: test-set confusion matrix.
- `roc_curve.png`: binary ROC curve or one-vs-rest class curves.
- `class_distribution.png` and `.csv`: class counts for the full input dataset.
- `correlation_heatmap.png` and `.csv`: Pearson correlations among selected numeric predictors.


## 11. Reproducibility checklist

Before using the outputs in a paper, verify:

- The target column is selected for each dataset.
- Class names and class counts match the source datasets.
- No target leakage or post-event predictors are included.
- The train/test split matches the experimental protocol.
- Feature groups match the methodology.
- Graph construction matches the intended kNN definition and uses no test labels.
- Hyperparameters, random seed, and stopping criteria are recorded.
- All baseline models use the same data partitions.
- ROC-AUC is calculated from probability outputs.
- Cross-validation and statistical tests use paired and appropriately separated predictions.

