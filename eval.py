from evaluation.nlu.paraphrase_eval import evaluate as eval_para
from evaluation.nlu.nli_eval import evaluate as eval_nli
from utils.io import load_jsonl, load_prompt
from utils.reporting import save_json, append_leaderboard_row, now, write_summary_csv

from models.hf_model import HFModel

MODEL_NAME = "Qwen/Qwen2.5-1.5B-Instruct"
CSV_PATH = "reports/leaderboard.csv"


model = HFModel(
    model_name = MODEL_NAME
)


para_data = load_jsonl("data/nlu/paraphrase/test.jsonl")
para_prompt = load_prompt("prompts/nlu/paraphrase.txt")
para_result = eval_para(para_data, model, para_prompt)

nli_data = load_jsonl("data/nlu/nli/test.jsonl")
nli_prompt = load_prompt("prompts/nlu/nli.txt")
nli_result = eval_nli(nli_data, model, nli_prompt)

print("Paraphrase:", para_result)
print("NLI:", nli_result)


# sau khi có kết quả
save_json(
    para_result,
    "reports/nlu/paraphrase_results.json"
)

save_json(
    nli_result,
    "reports/nlu/nli_results.json"
)

summary = {
    "paraphrase": para_result,
    "nli": nli_result
}

save_json(summary, "reports/nlu/summary.json")

append_leaderboard_row(
    CSV_PATH,
    {
        "model": MODEL_NAME,
        "task": "paraphrase",
        "accuracy": para_result.get("accuracy"),
        "f1": para_result.get("f1"),
        "invalid_rate": para_result.get("invalid_rate"),
        "num_samples": para_result.get("num_samples"),
        "timestamp": now(),
    }
)

append_leaderboard_row(
    CSV_PATH,
    {
        "model": MODEL_NAME,
        "task": "nli",
        "accuracy": nli_result.get("accuracy"),
        "macro_f1": nli_result.get("macro_f1"),
        "invalid_rate": nli_result.get("invalid_rate"),
        "num_samples": nli_result.get("num_samples"),
        "timestamp": now(),
    }
)

summary_rows = [
    {
        "task": "paraphrase",
        "accuracy": para_result.get("accuracy"),
        "f1": para_result.get("f1"),
        "macro_f1": None,
        "invalid_rate": para_result.get("invalid_rate"),
        "num_samples": para_result.get("num_samples"),
    },
    {
        "task": "nli",
        "accuracy": nli_result.get("accuracy"),
        "f1": None,
        "macro_f1": nli_result.get("macro_f1"),
        "invalid_rate": nli_result.get("invalid_rate"),
        "num_samples": nli_result.get("num_samples"),
    },
]

write_summary_csv("reports/summary.csv", summary_rows)
