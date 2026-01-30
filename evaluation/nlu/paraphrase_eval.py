from utils.normalization import normalize_paraphrase
from evaluation.nlu.metrics import compute_binary_metrics

def evaluate(dataset, model, prompt_template):
    y_true, y_pred = [], []

    for ex in dataset:
        prompt = prompt_template.format(
            s1=ex["sentence1"],
            s2=ex["sentence2"]
        )
        pred = model.generate(prompt)
        pred = normalize_paraphrase(pred)

        if pred != "invalid":
            y_true.append(ex["label"])
            y_pred.append(pred)

    return compute_binary_metrics(y_true, y_pred)
