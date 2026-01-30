from openai import OpenAI
from models.base import BaseModel

class OpenAIModel(BaseModel):
    def __init__(self, api_key, model_name="gpt-4o-mini"):
        self.client = OpenAI(api_key=api_key)
        self.model_name = model_name

    def generate(self, prompt, temperature=0.0, max_tokens=5):
        """
        Args:
            prompt (str): input prompt
            temperature (float): decoding temperature
            max_tokens (int): max tokens to generate

        Returns:
            str: raw text output from model
        """

        response = self.client.chat.completions.create(
            model=self.model_name,
            messages=[
                {"role": "user", "content": prompt}
            ],
            temperature=temperature,
            max_tokens=max_tokens
        )

        response_text = response.choices[0].message.content
        return response_text.strip()

