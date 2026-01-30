from sklearn.metrics import accuracy_score, f1_score

def compute_binary_metrics(y_true, y_pred):
    return {
        "accuracy": accuracy_score(y_true, y_pred),
        "f1": f1_score(y_true, y_pred, pos_label="yes"),
        "num_samples": len(y_true)
    }



from sklearn.metrics import accuracy_score, f1_score, confusion_matrix


def compute_multiclass_metrics(y_true, y_pred):
    return {
        "accuracy": accuracy_score(y_true, y_pred),
        "macro_f1": f1_score(y_true, y_pred, average="macro"),
        "confusion_matrix": confusion_matrix(
            y_true, y_pred,
            labels=["entailment", "contradiction", "neutral"]
        ).tolist()
    }
