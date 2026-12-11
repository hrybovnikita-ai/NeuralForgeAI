import argparse
from ai_engine.openai_engine.client import NeuralForgeOpenAI


class OpenAIInference:

    def __init__(self, model):
        self.engine = NeuralForgeOpenAI()
        self.model = model

    def generate(self, prompt, max_tokens=4096):
        if not prompt.strip():
            raise ValueError("Prompt cannot be empty")

        response = self.engine.client.responses.create(
            model=self.model,
            instructions=(
                "You are NeuralForge AI, "
                "a helpful AI assistant powered by OpenAI."
            ),
            input=prompt,
            max_output_tokens=max_tokens,
            store=False
        )

        return {
            "model": response.model,
            "response": response.output_text,
            "status": response.status,
            "usage": (
                response.usage.model_dump()
                if response.usage else None
            )
        }


if __name__ == "__main__":

    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--prompt", required=True)
    parser.add_argument("--max-tokens", type=int, default=4096)
    args = parser.parse_args()
    engine = OpenAIInference(args.model)

    result = engine.generate(
        args.prompt,
        args.max_tokens
    )

    print("\n===== NeuralForge OpenAI =====")
    print("Model:", result["model"])
    print("Status:", result["status"])
    print("\nResponse:", result["response"])
    print("\nToken usage:", result["usage"])