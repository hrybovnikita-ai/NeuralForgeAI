import unittest

import torch

from ai_engine.nlp.chat_template import ChatTemplate
from ai_engine.nlp.instruction_dataset import (
    prepare_instruction_datasets,
    IGNORE_INDEX
)
from ai_engine.nlp.chat_evaluate import (
    exact_match,
    f1_score
)


class TestSFT(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cls.train, cls.val, cls.tokenizer = (
            prepare_instruction_datasets(128)
        )

    def test_chat_template(self):
        prompt = ChatTemplate.format_prompt("Hello")
        self.assertIn("System:", prompt)
        self.assertIn("User: Hello", prompt)
        self.assertTrue(prompt.endswith("Assistant:"))

    def test_dataset_not_empty(self):
        self.assertGreater(len(self.train), 0)
        self.assertGreater(len(self.val), 0)

    def test_tensor_shapes(self):
        sample = self.train[0]
        self.assertEqual(
            sample["input_ids"].shape, (128,)
        )

        self.assertEqual(
            sample["labels"].shape, (128,)
        )

    def test_response_only_loss(self):
        sample = self.train[0]
        labels = sample["labels"]
        self.assertTrue(
            torch.any(labels == IGNORE_INDEX).item()
        )

        self.assertTrue(
            torch.any(labels != IGNORE_INDEX).item()
        )

    def test_eos_token(self):
        for dataset in [self.train, self.val]:
            for sample in dataset:
                labels = sample["labels"]
                active = labels[
                    labels != IGNORE_INDEX
                ]
                self.assertEqual(
                    active[-1].item(),
                    self.tokenizer.eos_id
                )

    def test_padding_mask(self):
        sample = self.train[0]
        inputs = sample["input_ids"]
        labels = sample["labels"]

        padding = inputs == self.tokenizer.pad_id

        self.assertTrue(
            torch.all(
                labels[padding] == IGNORE_INDEX
            ).item()
        )

    def test_exact_match(self):
        self.assertEqual(
            exact_match("Hello!", "hello"), 1.0
        )

        self.assertEqual(
            exact_match("Python", "Java"), 0.0
        )

    def test_f1_score(self):
        self.assertEqual(
            f1_score("Hello world", "Hello world"),
            1.0
        )

        self.assertEqual(
            f1_score("Python", "Java"),
            0.0
        )

        self.assertAlmostEqual(
            f1_score("Python language", "Python"),
            2 / 3
        )


if __name__ == "__main__":
    unittest.main()