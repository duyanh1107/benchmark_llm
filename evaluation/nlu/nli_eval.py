"""
NLI Evaluation Script
--------------------
Evaluate Natural Language Inference capability of an LLM.

Labels:
- entailment
- contradiction
- neutral
"""

from evaluation.nlu.metrics import compute_multiclass_metrics
from utils.normalization import normalize_nli


def evaluate(dataset, model, prompt_template):
    """
    Args:
        dataset (list[dict]):
            Each example must contain:
            {
              "premise": str,
              "hypothesis": str,
              "label": "entailment" | "contradiction" | "neutral"
            }

        model:
            Must implement model.generate(prompt, temperature, max_tokens)

        prompt_template (str):
            Prompt with placeholders {premise}, {hypothesis}

    Returns:
        dict: evaluation metrics
    """

    y_true = []
    y_pred = []
    invalid_count = 0

    for ex in dataset:
        prompt = prompt_template.format(
            premise=ex["premise"],
            hypothesis=ex["hypothesis"]
        )

        raw_output = model.generate(
            prompt,
            temperature=0.0,
            max_tokens=5
        )

        pred = normalize_nli(raw_output)

        if pred == "invalid":
            invalid_count += 1
            continue

        y_true.append(ex["label"])
        y_pred.append(pred)

    metrics = compute_multiclass_metrics(y_true, y_pred)

    metrics.update({
        "num_samples": len(y_true),
        "invalid_rate": invalid_count / max(1, len(dataset))
    })

    return metrics
