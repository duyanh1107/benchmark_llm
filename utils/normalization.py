def normalize_paraphrase(text):
    text = text.upper()
    if "CÓ" in text:
        return "yes"
    if "KHÔNG" in text:
        return "no"
    return "invalid"


def normalize_nli(text):
    text = text.upper()
    if "ENTAIL" in text:
        return "entailment"
    if "CONTRADICTION" in text:
        return "contradiction"
    if "NEUTRAL" in text:
        return "neutral"
    return "invalid"

