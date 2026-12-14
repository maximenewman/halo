"""The tool-format prompt: the system prompt drops the census's code-block instruction for the arm's tool note, and the
card carries the task and the census's Triton reference. That each note names exactly its arm's tools and budgets is
checked beside the environment, in test_kernel_environment."""

import unittest

from assay.kernel.prompting import CODE_BLOCK_SENTENCE, TOOL_NOTES, card, census_constants, system_prompt
from assay.kernel.seed_tasks import TASKS


class PromptTest(unittest.TestCase):
    def test_the_system_prompt_asks_for_tools_instead_of_a_code_block(self):
        self.assertIn(CODE_BLOCK_SENTENCE, census_constants()["SYSTEM"])
        for arm, note in TOOL_NOTES.items():
            text = system_prompt(arm)
            self.assertNotIn(CODE_BLOCK_SENTENCE, text, arm)
            self.assertTrue(text.endswith(note), arm)

    def test_the_card_carries_the_task_and_the_census_reference(self):
        task = TASKS[0]
        text = card(task)
        self.assertIn(task.reference_src.strip(), text)
        self.assertIn(f"`{task.entry}{task.signature}`", text)
        self.assertTrue(text.endswith(census_constants()["TRITON_REFERENCE"]))
        self.assertTrue(card(task, "REF").endswith("\n\nREF"))
