class BaseModel:
    def generate(self, prompt, temperature=0.0, max_tokens=5):
        raise NotImplementedError
