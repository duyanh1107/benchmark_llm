import json


def load_jsonl(path):
    """
    Load a JSONL file into a list of dicts.
    """
    data = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                data.append(json.loads(line))
    return data


def load_prompt(path):
    """
    Load prompt template from a text file.
    """
    with open(path, "r", encoding="utf-8") as f:
        return f.read().strip()
