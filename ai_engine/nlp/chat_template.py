class ChatTemplate:
    DEFAULT_SYSTEM = (
        "You are NeuralForge AI, a helpful AI assistant."
    )

    @classmethod
    def format_prompt(cls, user, system=None):
        system = system or cls.DEFAULT_SYSTEM

        return (
            f"System: {system}\n"
            f"User: {user}\n"
            "Assistant:"
        )

    @classmethod
    def format_training(cls, user, assistant, system=None):
        prompt = cls.format_prompt(user, system)

        return f"{prompt} {assistant}"


if __name__ == "__main__":
    result = ChatTemplate.format_training(
        user="What is Python?",
        assistant="Python is a programming language."
    )

    print(result)