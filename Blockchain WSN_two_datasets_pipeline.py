import argparse
import json
import random
import time
import warnings
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.ensemble import ExtraTreesClassifier, GradientBoostingClassifier, HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, precision_recall_fscore_support, roc_auc_score, roc_curve
from sklearn.model_selection import train_test_split
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import LabelEncoder, StandardScaler, label_binarize
from sklearn.utils.class_weight import compute_class_weight

warnings.filterwarnings("ignore")


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def normalize_name(value):
    return str(value).strip().lower().replace(" ", "_").replace("-", "_")


def find_column(frame, candidates):
    lookup = {normalize_name(c): c for c in frame.columns}
    for candidate in candidates:
        key = normalize_name(candidate)
        if key in lookup:
            return lookup[key]
    for candidate in candidates:
        key = normalize_name(candidate)
        for normalized, original in lookup.items():
            if key in normalized:
                return original
    return None


def encode_target(series):
    encoder = LabelEncoder()
    encoded = encoder.fit_transform(series.astype(str).str.strip())
    return encoded, encoder


def numeric_feature_frame(frame, target_column, excluded):
    data = frame.drop(columns=[target_column] + [c for c in excluded if c in frame.columns], errors="ignore")
    data = data.select_dtypes(include=[np.number, "bool"]).replace([np.inf, -np.inf], np.nan)
    data = data.loc[:, data.nunique(dropna=True) > 1]
    if data.shape[1] == 0:
        raise ValueError("No usable numeric predictor columns were found.")
    return data.astype(float)


def split_and_scale(x, y, test_size, seed):
    indices = np.arange(len(y))
    train_idx, test_idx = train_test_split(indices, test_size=test_size, random_state=seed, stratify=y)
    imputer = SimpleImputer(strategy="median")
    scaler = StandardScaler()
    x_train = scaler.fit_transform(imputer.fit_transform(x[train_idx])).astype(np.float32)
    x_test = scaler.transform(imputer.transform(x[test_idx])).astype(np.float32)
    return train_idx, test_idx, x_train, x_test


def graph_features(reference, query, k=8):
    k = max(1, min(int(k), len(reference)))
    knn = NearestNeighbors(n_neighbors=k, metric="euclidean").fit(reference)
    ref_dist, ref_idx = knn.kneighbors(reference)
    qry_dist, qry_idx = knn.kneighbors(query)
    ref_neighbour_mean = reference[ref_idx].mean(axis=1)
    qry_neighbour_mean = reference[qry_idx].mean(axis=1)
    ref_neighbour_std = reference[ref_idx].std(axis=1)
    qry_neighbour_std = reference[qry_idx].std(axis=1)
    ref_graph = np.concatenate([
        np.full((len(reference), 1), k, dtype=np.float32),
        np.abs(reference - ref_neighbour_mean),
        ref_neighbour_std,
        ref_dist.mean(axis=1, keepdims=True)
    ], axis=1)
    qry_graph = np.concatenate([
        np.full((len(query), 1), k, dtype=np.float32),
        np.abs(query - qry_neighbour_mean),
        qry_neighbour_std,
        qry_dist.mean(axis=1, keepdims=True)
    ], axis=1)
    return ref_graph.astype(np.float32), qry_graph.astype(np.float32)


def make_groups(columns, dataset):
    names = [normalize_name(c) for c in columns]
    patterns = {
        "binary": {
            "Node": ["node_type"],
            "Energy": ["energy", "residual"],
            "Security": ["auth", "verification", "security"],
            "Network": ["transmission", "pdr", "ber", "throughput", "delay", "packet"],
            "Spatial": ["location", "node_degree", "nbr_", "neighbor", "graph"]
        },
        "wsnds": {
            "Node": ["isch", "rank"],
            "Communication": ["adv", "join", "sch"],
            "Packet": ["data", "sendcode"],
            "Energy": ["energy"],
            "Distance": ["dist", "graph"]
        }
    }[dataset]
    groups = {}
    used = set()
    for group, terms in patterns.items():
        ids = [i for i, name in enumerate(names) if any(term in name for term in terms)]
        if ids:
            groups[group] = ids
            used.update(ids)
    rest = [i for i in range(len(names)) if i not in used]
    if rest:
        groups["Other"] = rest
    if not groups:
        groups = {"All": list(range(len(columns)))}
    return groups


class HMAT(nn.Module):
    def __init__(self, input_dim, graph_dim, groups, classes, hidden=64, heads=4, dropout=0.2, hierarchical=True, multihead=True, spatial=True, residual=True, refinement=True):
        super().__init__()
        self.groups = groups
        self.group_names = list(groups)
        self.hierarchical = hierarchical
        self.multihead = multihead
        self.spatial = spatial
        self.residual = residual
        self.refinement_enabled = refinement
        self.projections = nn.ModuleList([
            nn.Sequential(nn.Linear(len(groups[name]), hidden), nn.GELU(), nn.LayerNorm(hidden))
            for name in self.group_names
        ])
        head_count = heads if hidden % heads == 0 else 1
        self.feature_attention = nn.MultiheadAttention(hidden, head_count, dropout=dropout, batch_first=True)
        self.hierarchical_attention = nn.MultiheadAttention(hidden, head_count, dropout=dropout, batch_first=True)
        self.graph_projection = nn.Sequential(nn.Linear(graph_dim, hidden), nn.GELU(), nn.LayerNorm(hidden))
        self.refinement = nn.Sequential(nn.Linear(hidden, hidden), nn.GELU(), nn.Dropout(dropout), nn.Linear(hidden, hidden))
        self.norm1 = nn.LayerNorm(hidden)
        self.norm2 = nn.LayerNorm(hidden)
        self.dropout = nn.Dropout(dropout)
        self.classifier = nn.Sequential(
            nn.Linear(hidden * (2 if spatial else 1), hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, classes)
        )

    def forward(self, x, graph):
        tokens = torch.stack([layer(x[:, self.groups[name]]) for layer, name in zip(self.projections, self.group_names)], dim=1)
        if self.multihead:
            attended, _ = self.feature_attention(tokens, tokens, tokens, need_weights=False)
        else:
            attended = tokens.mean(dim=1, keepdim=True).expand_as(tokens)
        tokens = self.norm1(tokens + self.dropout(attended)) if self.residual else self.norm1(self.dropout(attended))
        if self.hierarchical:
            context, _ = self.hierarchical_attention(tokens, tokens, tokens, need_weights=False)
            tokens = self.norm2(tokens + self.dropout(context))
        pooled = tokens.mean(dim=1)
        if self.refinement_enabled:
            refined = self.refinement(pooled)
            pooled = pooled + self.dropout(refined) if self.residual else refined
        if self.spatial:
            pooled = torch.cat([pooled, self.graph_projection(graph)], dim=1)
        return self.classifier(pooled)


def train_hmat(model, x_train, g_train, y_train, x_val, g_val, y_val, epochs, batch_size, lr, patience, seed):
    seed_everything(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    xt = torch.tensor(x_train, dtype=torch.float32)
    gt = torch.tensor(g_train, dtype=torch.float32)
    yt = torch.tensor(y_train, dtype=torch.long)
    xv = torch.tensor(x_val, dtype=torch.float32, device=device)
    gv = torch.tensor(g_val, dtype=torch.float32, device=device)
    yv = torch.tensor(y_val, dtype=torch.long, device=device)
    classes = np.unique(y_train)
    weights = compute_class_weight(class_weight="balanced", classes=classes, y=y_train)
    class_weights = torch.ones(len(classes), dtype=torch.float32)
    for label, weight in zip(classes, weights):
        class_weights[int(label)] = float(weight)
    criterion = nn.CrossEntropyLoss(weight=class_weights.to(device))
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    best_loss = float("inf")
    best_state = None
    best_epoch = 0
    wait = 0
    started = time.perf_counter()
    for epoch in range(epochs):
        model.train()
        order = torch.randperm(len(yt))
        for start in range(0, len(order), batch_size):
            ids = order[start:start + batch_size]
            optimizer.zero_grad()
            loss = criterion(model(xt[ids].to(device), gt[ids].to(device)), yt[ids].to(device))
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            optimizer.step()
        model.eval()
        with torch.no_grad():
            validation_loss = criterion(model(xv, gv), yv).item()
        if validation_loss < best_loss:
            best_loss = validation_loss
            best_state = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
            best_epoch = epoch + 1
            wait = 0
        else:
            wait += 1
            if wait >= patience:
                break
    if best_state is not None:
        model.load_state_dict(best_state)
    return model, device, best_epoch, time.perf_counter() - started


def predict_probabilities(model, device, x, graph):
    model.eval()
    outputs = []
    with torch.no_grad():
        for start in range(0, len(x), 2048):
            xb = torch.tensor(x[start:start + 2048], dtype=torch.float32, device=device)
            gb = torch.tensor(graph[start:start + 2048], dtype=torch.float32, device=device)
            outputs.append(torch.softmax(model(xb, gb), dim=1).cpu().numpy())
    return np.concatenate(outputs)


def evaluate(y_true, probabilities, class_names):
    predictions = probabilities.argmax(axis=1)
    average = "binary" if len(class_names) == 2 else "macro"
    precision, recall, f1, _ = precision_recall_fscore_support(y_true, predictions, average=average, zero_division=0)
    result = {
        "accuracy": float(accuracy_score(y_true, predictions)),
        "precision": float(precision),
        "recall": float(recall),
        "f1": float(f1),
        "confusion_matrix": confusion_matrix(y_true, predictions, labels=np.arange(len(class_names))).tolist(),
        "classification_report": classification_report(y_true, predictions, target_names=class_names, output_dict=True, zero_division=0)
    }
    if len(class_names) == 2:
        result["roc_auc"] = float(roc_auc_score(y_true, probabilities[:, 1]))
    else:
        result["roc_auc_ovr_macro"] = float(roc_auc_score(y_true, probabilities, multi_class="ovr", average="macro"))
    return result, predictions


def save_roc(y, probabilities, class_names, path):
    plt.figure(figsize=(7, 6))
    if len(class_names) == 2:
        fpr, tpr, _ = roc_curve(y, probabilities[:, 1])
        auc_value = roc_auc_score(y, probabilities[:, 1])
        plt.plot(fpr, tpr, label=f"HMAT AUC = {auc_value:.4f}")
    else:
        binary = label_binarize(y, classes=np.arange(len(class_names)))
        for index, name in enumerate(class_names):
            fpr, tpr, _ = roc_curve(binary[:, index], probabilities[:, index])
            plt.plot(fpr, tpr, label=f"{name} AUC = {roc_auc_score(binary[:, index], probabilities[:, index]):.4f}")
    plt.plot([0, 1], [0, 1], "--")
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title("Receiver Operating Characteristic")
    plt.legend(loc="lower right")
    plt.tight_layout()
    plt.savefig(path, dpi=600)
    plt.close()


def save_confusion(y, predictions, class_names, path):
    matrix = confusion_matrix(y, predictions, labels=np.arange(len(class_names)))
    fig, ax = plt.subplots(figsize=(7, 6))
    image = ax.imshow(matrix, interpolation="nearest")
    fig.colorbar(image, ax=ax)
    ax.set_xticks(np.arange(len(class_names)), labels=class_names, rotation=35, ha="right")
    ax.set_yticks(np.arange(len(class_names)), labels=class_names)
    ax.set_xlabel("Predicted class")
    ax.set_ylabel("Actual class")
    ax.set_title("Confusion Matrix")
    for row in range(matrix.shape[0]):
        for col in range(matrix.shape[1]):
            ax.text(col, row, str(matrix[row, col]), ha="center", va="center")
    fig.tight_layout()
    fig.savefig(path, dpi=600)
    plt.close(fig)


def save_distribution(y, class_names, path):
    counts = np.bincount(y, minlength=len(class_names))
    frame = pd.DataFrame({"Class": class_names, "Samples": counts})
    frame.to_csv(path.with_suffix(".csv"), index=False)
    plt.figure(figsize=(8, 5))
    plt.bar(frame["Class"], frame["Samples"])
    plt.xlabel("Class")
    plt.ylabel("Number of samples")
    plt.title("Class Distribution")
    plt.xticks(rotation=30, ha="right")
    plt.tight_layout()
    plt.savefig(path, dpi=600)
    plt.close()


def save_correlation(features, path):
    correlation = features.corr(numeric_only=True)
    correlation.to_csv(path.with_suffix(".csv"))
    size = max(8, min(24, len(correlation.columns) * 0.55))
    fig, ax = plt.subplots(figsize=(size, size))
    image = ax.imshow(correlation.values, vmin=-1, vmax=1, cmap="coolwarm", aspect="auto")
    fig.colorbar(image, ax=ax)
    ax.set_xticks(np.arange(len(correlation.columns)), labels=correlation.columns, rotation=90)
    ax.set_yticks(np.arange(len(correlation.columns)), labels=correlation.columns)
    ax.set_title("Pearson Correlation Heatmap")
    fig.tight_layout()
    fig.savefig(path, dpi=600)
    plt.close(fig)


def run_baselines(x_train, y_train, x_test, y_test, class_names, output_dir):
    models = {
        "RandomForest": RandomForestClassifier(n_estimators=300, class_weight="balanced", random_state=42, n_jobs=-1),
        "ExtraTrees": ExtraTreesClassifier(n_estimators=300, class_weight="balanced", random_state=42, n_jobs=-1),
        "GradientBoosting": GradientBoostingClassifier(random_state=42),
        "HistGradientBoosting": HistGradientBoostingClassifier(random_state=42)
    }
    rows = []
    for name, model in models.items():
        started = time.perf_counter()
        model.fit(x_train, y_train)
        training_time = time.perf_counter() - started
        started = time.perf_counter()
        probabilities = model.predict_proba(x_test)
        inference_time = (time.perf_counter() - started) / len(x_test) * 1000
        result, _ = evaluate(y_test, probabilities, class_names)
        rows.append({
            "Model": name,
            "Accuracy": result["accuracy"],
            "Precision": result["precision"],
            "Recall": result["recall"],
            "F1": result["f1"],
            "Training_seconds": training_time,
            "Inference_ms_per_sample": inference_time
        })
    pd.DataFrame(rows).to_csv(output_dir / "baseline_results.csv", index=False)


def run_dataset(csv_path, dataset, target_name, output_root, test_size, seed, epochs, batch_size, lr, k, patience):
    output_dir = Path(output_root) / dataset
    output_dir.mkdir(parents=True, exist_ok=True)
    frame = pd.read_csv(csv_path)
    candidates = [target_name] if target_name else (
        ["malicious_activity_flag", "target", "label", "class", "attack_type", "attack", "category"]
        if dataset == "binary" else ["class", "attack_type", "label", "category", "target"]
    )
    target_column = find_column(frame, candidates)
    if target_column is None:
        raise ValueError(f"Target column not found. Available columns: {list(frame.columns)}")
    y, encoder = encode_target(frame[target_column])
    class_names = [str(value) for value in encoder.classes_]
    if dataset == "binary" and len(class_names) != 2:
        raise ValueError(f"Binary dataset must contain exactly two classes. Found: {class_names}")
    excluded = [target_column]
    if dataset == "binary":
        excluded += [column for column in frame.columns if normalize_name(column) in {"node_id", "blockchain_tx_id", "ipfs_data_hash"}]
    features = numeric_feature_frame(frame, target_column, excluded)
    raw_x = features.to_numpy(dtype=float)
    indices = np.arange(len(y))
    train_idx, test_idx = train_test_split(indices, test_size=test_size, random_state=seed, stratify=y)
    imputer = SimpleImputer(strategy="median")
    scaler = StandardScaler()
    x_train = scaler.fit_transform(imputer.fit_transform(raw_x[train_idx])).astype(np.float32)
    x_test = scaler.transform(imputer.transform(raw_x[test_idx])).astype(np.float32)
    graph_train, graph_test = graph_features(x_train, x_test, k)
    groups = make_groups(features.columns, dataset)
    x_fit, x_val, g_fit, g_val, y_fit, y_val = train_test_split(
        x_train, graph_train, y[train_idx], test_size=0.15, random_state=seed, stratify=y[train_idx]
    )
    model = HMAT(x_train.shape[1], graph_train.shape[1], groups, len(class_names))
    model, device, best_epoch, training_time = train_hmat(
        model, x_fit, g_fit, y_fit, x_val, g_val, y_val, epochs, batch_size, lr, patience, seed
    )
    probabilities = predict_probabilities(model, device, x_test, graph_test)
    metrics, predictions = evaluate(y[test_idx], probabilities, class_names)
    metrics.update({
        "dataset": dataset,
        "target_column": target_column,
        "class_names": class_names,
        "n_train": int(len(train_idx)),
        "n_test": int(len(test_idx)),
        "best_epoch": int(best_epoch),
        "training_seconds": float(training_time),
        "device": str(device),
        "feature_columns": list(features.columns),
        "feature_groups": {name: [str(features.columns[i]) for i in ids] for name, ids in groups.items()}
    })
    with open(output_dir / "hmat_metrics.json", "w", encoding="utf-8") as file:
        json.dump(metrics, file, indent=2)
    pd.DataFrame({
        "actual": encoder.inverse_transform(y[test_idx]),
        "predicted": encoder.inverse_transform(predictions)
    }).to_csv(output_dir / "test_predictions.csv", index=False)
    probability_frame = pd.DataFrame(probabilities, columns=[f"probability_{name}" for name in class_names])
    probability_frame.insert(0, "actual", encoder.inverse_transform(y[test_idx]))
    probability_frame.to_csv(output_dir / "test_probabilities.csv", index=False)
    save_confusion(y[test_idx], predictions, class_names, output_dir / "confusion_matrix.png")
    save_roc(y[test_idx], probabilities, class_names, output_dir / "roc_curve.png")
    save_distribution(y, class_names, output_dir / "class_distribution.png")
    save_correlation(features, output_dir / "correlation_heatmap.png")
    run_baselines(x_train, y[train_idx], x_test, y[test_idx], class_names, output_dir)
    torch.save({
        "model_state_dict": model.state_dict(),
        "input_dim": x_train.shape[1],
        "graph_dim": graph_train.shape[1],
        "groups": groups,
        "class_names": class_names,
        "feature_columns": list(features.columns)
    }, output_dir / "hmat_model.pt")
    pd.DataFrame({"feature": features.columns}).to_csv(output_dir / "feature_list.csv", index=False)
    print(json.dumps(metrics, indent=2))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--binary_csv", required=True)
    parser.add_argument("--wsnds_csv", required=True)
    parser.add_argument("--binary_target", default="malicious_activity_flag")
    parser.add_argument("--wsnds_target", default=None)
    parser.add_argument("--output", default="hmat_outputs")
    parser.add_argument("--test_size", type=float, default=0.20)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--batch_size", type=int, default=128)
    parser.add_argument("--learning_rate", type=float, default=0.001)
    parser.add_argument("--neighbors", type=int, default=8)
    parser.add_argument("--patience", type=int, default=10)
    args = parser.parse_args()
    seed_everything(args.seed)
    run_dataset(args.binary_csv, "binary", args.binary_target, args.output, args.test_size, args.seed, args.epochs, args.batch_size, args.learning_rate, args.neighbors, args.patience)
    run_dataset(args.wsnds_csv, "wsnds", args.wsnds_target, args.output, args.test_size, args.seed, args.epochs, args.batch_size, args.learning_rate, args.neighbors, args.patience)


if __name__ == "__main__":
    main()
