from __future__ import annotations


class ChatTemplateV3:
    """Chat formatting using NeuralForge LLM v3 special tokens."""

    DEFAULT_SYSTEM = "You are NeuralForge AI, a helpful multilingual assistant."

    @classmethod
    def format_prompt(cls, user: str, system: str | None = None) -> str:
        system = system or cls.DEFAULT_SYSTEM
        return (
            f"<SYSTEM>{system}</SYSTEM>\n"
            f"<USER>{user}</USER>\n"
            f"<ASSISTANT>"
        )

    @classmethod
    def format_training(
        cls,
        user: str,
        assistant: str,
        system: str | None = None,
    ) -> str:
        return cls.format_prompt(user, system) + assistant + "</ASSISTANT>"

    @classmethod
    def format_messages(cls, messages: list[dict[str, str]]) -> str:
        system = cls.DEFAULT_SYSTEM
        user = None
        assistant = None
        for msg in messages:
            role = msg.get("role")
            content = msg.get("content", "")
            if role == "system":
                system = content
            elif role == "user":
                user = content
            elif role == "assistant":
                assistant = content
        if user is None:
            raise ValueError("messages require a user turn")
        if assistant is None:
            return cls.format_prompt(user, system)
        return cls.format_training(user, assistant, system)


if __name__ == "__main__":
    print(
        ChatTemplateV3.format_training(
            user="What is Python?",
            assistant="Python is a programming language.",
        )
    )
