"""A word-level token counter for tests: each message renders as `<role> <words> <end>`, so counts are exact by
hand."""

from assay.corpus import content_of
from assay.tokens import Rendering


class WordCounter:
    name = "words"

    @staticmethod
    def _message(message: dict) -> int:
        return len(content_of(message).split()) + 2

    def render(self, messages: list[dict], row: dict | None = None) -> Rendering:
        position, label, final_start = 0, 0, None
        for message in messages:
            size = self._message(message)
            if message["role"] == "assistant":
                label += size
                final_start = position
            position += size
        return Rendering(position, label, final_start)


SPECIALS = ("<s>", "<|start|>", "<|message|>", "<|channel|>", "<|end|>", "<|return|>", "<|call|>")


class FakeHubTokenizer:
    """A whitespace tokenizer with a gpt-oss-like template written in Python: every turn is
    `<|start|> role <|message|> words <|end|>`, and only the last assistant turn keeps its `thinking` and closes with
    `<|return|>`. The template `custom` adds a system header, and declared tools add a line of their names."""

    chat_template = "hub"
    eos_token_id = None
    bos_token = None
    bos_token_id = None
    pad_token_id = None
    added_tokens_decoder: dict = {}

    def __init__(self):
        self.vocab: dict[str, int] = {}
        self.all_special_ids = [self.convert_tokens_to_ids(token) for token in SPECIALS]
        self.eos_token_id = self.convert_tokens_to_ids("<|return|>")

    @classmethod
    def from_pretrained(cls, name):
        return cls()

    def convert_tokens_to_ids(self, token: str) -> int:
        return self.vocab.setdefault(token, len(self.vocab))

    def __call__(self, text: str, add_special_tokens: bool = False) -> dict:
        return {"input_ids": [self.convert_tokens_to_ids(word) for word in text.split()]}

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        return self(text)["input_ids"]

    def decode(self, ids: list[int]) -> str:
        words = {i: w for w, i in self.vocab.items()}
        return " ".join(words[i] for i in ids)

    def apply_chat_template(self, conversation, tokenize=False, add_generation_prompt=False, tools=None, **_):
        out = ["<s>"]
        if self.chat_template == "custom":
            out += ["<|start|>", "system", "<|message|>", "custom", "rules", "<|end|>"]
        if tools:
            out += ["<|start|>", "system", "<|message|>", *(t["function"]["name"] for t in tools), "<|end|>"]
        last = max((i for i, m in enumerate(conversation) if m["role"] == "assistant"), default=-1)
        for i, message in enumerate(conversation):
            out += ["<|start|>", message["role"], "<|message|>"]
            if i == last and message.get("thinking"):
                out += [*message["thinking"].split(), "<|channel|>"]
            out += (message.get("content") or "").split()
            out.append("<|return|>" if i == last else "<|end|>")
        if add_generation_prompt:
            out += ["<|start|>", "assistant"]
        return " ".join(out)


class FakeModelConfig:
    eos_token_id = None

    @classmethod
    def from_pretrained(cls, name):
        return cls()


class FakeGenerationConfig:
    eos_token_id = None

    @classmethod
    def from_pretrained(cls, name):
        raise OSError("no generation_config.json")
