import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
from models.base import BaseModel


class HFModel(BaseModel):
    def __init__(
        self,
        model_name: str,
        device: str = None,
        torch_dtype=torch.float16,
    ):
        """
        Args:
            model_name (str): HF model name or local path
            device (str): "cuda" | "cpu" | None (auto)
        """

        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")

        self.tokenizer = AutoTokenizer.from_pretrained(
            model_name,
            use_fast=True
        )

        self.model = AutoModelForCausalLM.from_pretrained(
            model_name,
            torch_dtype=torch_dtype if self.device == "cuda" else torch.float32,
            device_map="auto" if self.device == "cuda" else None
        )

        self.model.eval()

    @torch.no_grad()
    def generate(self, prompt, temperature=0.0, max_tokens=5):
        """
        Deterministic generation for benchmark
        """

        inputs = self.tokenizer(
            prompt,
            return_tensors="pt"
        ).to(self.device)

        outputs = self.model.generate(
            **inputs,
            do_sample=False,              # quan trọng: không sampling
            max_new_tokens=max_tokens,
            temperature=temperature,
            pad_token_id=self.tokenizer.eos_token_id
        )

        text = self.tokenizer.decode(
            outputs[0],
            skip_special_tokens=True
        )

        # chỉ lấy phần model sinh thêm (tránh lặp prompt)
        return text[len(prompt):].strip()
