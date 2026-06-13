import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt
import os
import joblib
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    classification_report, confusion_matrix, accuracy_score,
    roc_curve, auc, precision_recall_curve, average_precision_score,
    precision_score, recall_score, f1_score
)
from sklearn.calibration import calibration_curve


# KONFIGURACE

TRAIN_CSV_PATH = r"C:/Users/danie/Desktop/QUARK v1/QUARK v1/testv1.csv"
MODEL_SAVE_PATH = "higgs_model.joblib"
PREDICT_CSV_PATH = r"cesta k datasetu pro vyhodnocení" 
OUTPUT_EXCEL_PATH = "higgs_candidates.xlsx"

# COLUMN_MAP = {
#
#}
     
HIGGS_THRESHOLD = 0.65


# ČÁST 1: TRÉNOVÁNÍ A VYHODNOCENÍ

def train_and_evaluate():
    """
    Načte trénovací dataset, natrénuje Random Forest model, vyhodnotí jeho
    výkon na testovací sadě a uloží natrénovaný model na disk.
    """

    # 1. Načtení dat
    df = pd.read_csv(TRAIN_CSV_PATH, sep=",", low_memory=False)

    # 2. Předzpracování
    df.replace(-999, np.nan, inplace=True)
    thresh = int(df.shape[1] * 0.8)

    df = pd.concat([
        df.iloc[:1],
        df.iloc[1:].dropna(axis=0, thresh=thresh)
    ])

    # 3. Vstupní proměnné a cílová proměnná
    X = df.drop(["EventId", "Weight", "Label", "KaggleSet", "KaggleWeight"], axis=1)
    y = df["Label"].map({'s': 1, 'b': 0}) if df["Label"].dtype == object else df["Label"]

    # 4. Rozdělení na trénovací/testovací data
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    # 5. Model
    model = RandomForestClassifier(
        n_estimators=200,
        max_depth=20,
        min_samples_split=10,
        min_samples_leaf=1,
        max_features='sqrt',
        class_weight='balanced',
        bootstrap=False,
        random_state=42
    )
    model.fit(X_train, y_train)

    importances = model.feature_importances_
    feature_names = X_train.columns

    fi_df = pd.DataFrame({
        'Feature': feature_names,
        'Importance': importances
    }).sort_values('Importance', ascending=False)

    print("\nTop 15 nejdůležitějších příznaků:")
    print(fi_df.head(15).to_string(index=False))

    # Graf
    plt.figure(figsize=(10, 8))
    top20 = fi_df.head(20)
    plt.barh(top20['Feature'][::-1], top20['Importance'][::-1])
    plt.xlabel('Importance (Gini)')
    plt.title('Feature Importance – Top 20')
    plt.tight_layout()
    plt.savefig('reports/feature_importance.png', dpi=150)
    print("Graf uložen: reports/feature_importance.png")

    # 6. Predikce a vyhodnocení
    y_pred = model.predict(X_test)
    y_proba_test = model.predict_proba(X_test)[:, 1]

    print("Přesnost:", accuracy_score(y_test, y_pred))
    print("\nConfusion matrix:\n", confusion_matrix(y_test, y_pred))
    print("\nKlasifikační zpráva:\n", classification_report(y_test, y_pred))

    # --- ROZŠÍŘENÉ METRIKY ---

    os.makedirs('reports', exist_ok=True)

    macro_precision = precision_score(y_test, y_pred, average='macro')
    macro_recall = recall_score(y_test, y_pred, average='macro')
    macro_f1 = f1_score(y_test, y_pred, average='macro')

    weighted_precision = precision_score(y_test, y_pred, average='weighted')
    weighted_recall = recall_score(y_test, y_pred, average='weighted')
    weighted_f1 = f1_score(y_test, y_pred, average='weighted')

    print(f"\nMacro průměry:")
    print(f"  Precision: {macro_precision:.4f}")
    print(f"  Recall: {macro_recall:.4f}")
    print(f"  F1-Score: {macro_f1:.4f}")

    print(f"\nWeighted průměry:")
    print(f"  Precision: {weighted_precision:.4f}")
    print(f"  Recall: {weighted_recall:.4f}")
    print(f"  F1-Score: {weighted_f1:.4f}")

    # --- VIZUALIZACE ---
    fig = plt.figure(figsize=(20, 12))

    # Confusion Matrix (raw counts)
    plt.subplot(2, 4, 1)
    cm = confusion_matrix(y_test, y_pred)
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', cbar=True)
    plt.title('Confusion Matrix (Counts)', fontsize=14, fontweight='bold')
    plt.ylabel('Skutečná třída')
    plt.xlabel('Predikovaná třída')

    # Confusion Matrix (normalized)
    plt.subplot(2, 4, 2)
    cm_norm = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis]
    sns.heatmap(cm_norm, annot=True, fmt='.2%', cmap='RdYlGn', cbar=True, vmin=0, vmax=1)
    plt.title('Confusion Matrix (Normalized)', fontsize=14, fontweight='bold')
    plt.ylabel('Skutečná třída')
    plt.xlabel('Predikovaná třída')

    # Classification Report jako tabulka
    plt.subplot(2, 4, 3)
    report_dict = classification_report(y_test, y_pred, output_dict=True)
    accuracy_value = report_dict['accuracy']
    report_dict_clean = {k: v for k, v in report_dict.items() if k != 'accuracy'}
    report_df = pd.DataFrame(report_dict_clean).transpose()
    report_df = report_df.round(3)
    plt.axis('off')
    table = plt.table(
        cellText=report_df.values,
        rowLabels=report_df.index,
        colLabels=report_df.columns,
        cellLoc='center',
        loc='center',
        bbox=[0, 0.15, 1, 0.85]
    )
    table.auto_set_font_size(False)
    table.set_fontsize(9)
    table.scale(1, 2)
    plt.text(0.5, 0.05, f"Accuracy: {accuracy_value:.3f}", ha='center', va='center', fontsize=10)
    plt.title('Classification Report', fontsize=14, fontweight='bold', pad=20)

    # Probability scores
    try:
        y_proba = model.predict_proba(X_test)[:, 1]

        # ROC Curve
        plt.subplot(2, 4, 4)
        fpr, tpr, thresholds_roc = roc_curve(y_test, y_proba)
        roc_auc = auc(fpr, tpr)
        plt.plot(fpr, tpr, color='darkorange', lw=2, label=f'ROC curve (AUC = {roc_auc:.3f})')
        plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--', label='Random')
        plt.xlim([0.0, 1.0])
        plt.ylim([0.0, 1.05])
        plt.xlabel('False Positive Rate')
        plt.ylabel('True Positive Rate')
        plt.title('ROC Curve', fontsize=14, fontweight='bold')
        plt.legend(loc="lower right")
        plt.grid(True, alpha=0.3)

        # Precision-Recall Curve
        plt.subplot(2, 4, 5)
        precision_curve, recall_curve, thresholds_pr = precision_recall_curve(y_test, y_proba)
        avg_precision = average_precision_score(y_test, y_proba)
        plt.plot(recall_curve, precision_curve, color='green', lw=2,
                 label=f'PR curve (AP = {avg_precision:.3f})')
        plt.xlabel('Recall')
        plt.ylabel('Precision')
        plt.title('Precision-Recall Curve', fontsize=14, fontweight='bold')
        plt.legend(loc="lower left")
        plt.grid(True, alpha=0.3)
        plt.xlim([0.0, 1.0])
        plt.ylim([0.0, 1.05])

        # Threshold Sweep
        plt.subplot(2, 4, 6)
        thresholds = np.linspace(0, 1, 100)
        precisions = []
        recalls = []
        f1_scores = []

        for t in thresholds:
            y_pred_thresh = (y_proba >= t).astype(int)
            precisions.append(precision_score(y_test, y_pred_thresh, zero_division=0))
            recalls.append(recall_score(y_test, y_pred_thresh, zero_division=0))
            f1_scores.append(f1_score(y_test, y_pred_thresh, zero_division=0))

        plt.plot(thresholds, precisions, label='Precision', lw=2)
        plt.plot(thresholds, recalls, label='Recall', lw=2)
        plt.plot(thresholds, f1_scores, label='F1-Score', lw=2, color='red')

        best_f1_idx = np.argmax(f1_scores)
        best_threshold = thresholds[best_f1_idx]
        plt.axvline(best_threshold, color='red', linestyle='--', alpha=0.7,
                    label=f'Best threshold = {best_threshold:.3f}')
        plt.xlabel('Threshold')
        plt.ylabel('Score')
        plt.title('Threshold Sweep', fontsize=14, fontweight='bold')
        plt.legend(loc='best')
        plt.grid(True, alpha=0.3)
        plt.xlim([0, 1])
        plt.ylim([0, 1.05])

        print(f"\nDoporučený práh (max F1): {best_threshold:.3f}")
        print(f"   F1-Score při tomto prahu: {f1_scores[best_f1_idx]:.4f}")

        # Calibration Plot
        plt.subplot(2, 4, 7)
        prob_true, prob_pred = calibration_curve(y_test, y_proba, n_bins=10)
        plt.plot(prob_pred, prob_true, marker='o', lw=2, label='Model')
        plt.plot([0, 1], [0, 1], linestyle='--', color='gray', label='Perfectly calibrated')
        plt.xlabel('Mean predicted probability')
        plt.ylabel('Fraction of positives')
        plt.title('Calibration Curve', fontsize=14, fontweight='bold')
        plt.legend(loc='best')
        plt.grid(True, alpha=0.3)

        # Histogram pravděpodobností
        plt.subplot(2, 4, 8)
        plt.hist(y_proba[y_test == 0], bins=50, alpha=0.6, label='Class 0', color='blue')
        plt.hist(y_proba[y_test == 1], bins=50, alpha=0.6, label='Class 1', color='red')
        plt.xlabel('Predicted Probability')
        plt.ylabel('Frequency')
        plt.title('Probability Distribution', fontsize=14, fontweight='bold')
        plt.legend(loc='best')
        plt.grid(True, alpha=0.3)

    except Exception as e:
        print(f"Varování: Pravděpodobnosti nejsou k dispozici - {e}")
        print("ROC/PR/Calibration/Threshold grafy přeskočeny.")

    plt.tight_layout()
    plt.savefig('reports/evaluation_dashboard.png', dpi=150, bbox_inches='tight')
    print(f"\nDashboard uložen: reports/evaluation_dashboard.png")

    if plt.get_backend() != 'agg':
        plt.show()
    else:
        print("(Grafy nejsou zobrazeny - headless režim)")

    # Uložení modelu
    joblib.dump(model, MODEL_SAVE_PATH)
    print(f"Model uložen: {MODEL_SAVE_PATH}")


# ČÁST 2: PREDIKCE NA NOVÝCH DATECH

def predict_new_data():

    # Načtení modelu
    if not os.path.exists(MODEL_SAVE_PATH):
        raise FileNotFoundError(
            f"Model '{MODEL_SAVE_PATH}' nebyl nalezen. "
            f"Nejprve spusť train_and_evaluate() pro natrénování a uložení modelu."
        )
    model = joblib.load(MODEL_SAVE_PATH)
    print(f"Model načten: {MODEL_SAVE_PATH}")

    # Načtení neoznačených dat
    df_raw = pd.read_csv(PREDICT_CSV_PATH, sep=",", low_memory=False)
    print(f"Data načtena: {PREDICT_CSV_PATH} ({len(df_raw)} řádků)")

    # Předzpracování
    df = df_raw.copy()
    df.replace(-999, np.nan, inplace=True)
    thresh = int(df.shape[1] * 0.8)
    df = df.dropna(axis=0, thresh=thresh)

    # Výběr veličin
    feature_cols = model.feature_names_in_ 
    id_cols = [c for c in ["EventId"] if c in df.columns]

    X_new = df[feature_cols]

    # Predikce
    y_proba_new = model.predict_proba(X_new)[:, 1]
    y_pred_new = (y_proba_new >= HIGGS_THRESHOLD).astype(int)

    # Sestavení výsledné tabulky
    results = df[id_cols + list(feature_cols)].copy()
    results["Higgs_Probability"] = y_proba_new
    results["Higgs_Candidate"] = y_pred_new.astype(bool)

    candidates = results[results["Higgs_Candidate"]].copy()
    candidates = candidates.sort_values("Higgs_Probability", ascending=False)

    print(f"\nNalezeno Higgs kandidátů: {len(candidates)} / {len(results)} srážek "
          f"(práh: {HIGGS_THRESHOLD})")

    # Export do Excelu
    with pd.ExcelWriter(OUTPUT_EXCEL_PATH, engine="openpyxl") as writer:
        candidates.to_excel(writer, sheet_name="Higgs_Candidates", index=False)
        results.to_excel(writer, sheet_name="All_Events", index=False)

    print(f"Výsledky uloženy: {OUTPUT_EXCEL_PATH}")
    print(f"   List 'Higgs_Candidates': {len(candidates)} srážek")
    print(f"   List 'All_Events':       {len(results)} srážek")

    print("PREDIKCE DOKONČENA")


# SPUŠTĚNÍ

if __name__ == "__main__":
    MODE = "train"   # "train" nebo "predict"

    if MODE == "train":
        train_and_evaluate()
    elif MODE == "predict":
        predict_new_data()
    else:
        print(f"Neznámý mód: '{MODE}'. Použij 'train' nebo 'predict'.")