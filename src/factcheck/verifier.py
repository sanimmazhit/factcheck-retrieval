"""Verifier: a small LLM decides if a document supports or contradicts a claim."""
import ollama

LABELS = ("SUPPORT", "CONTRADICT", "NEI")

PROMPT = """You are a scientific fact-checker.

Document:
{document}

Claim: {claim}

Does the document SUPPORT the claim, CONTRADICT the claim, or is there not enough information (NEI)?
Answer with exactly one word: SUPPORT, CONTRADICT, or NEI."""


class LLMVerifier:
    """Asks a local LLM (through Ollama) for a verdict on a claim."""

    def __init__(self, model: str = "llama3.2:3b"):
        self.model = model

    def verify(self, claim: str, document: str) -> str:
        """Return SUPPORT, CONTRADICT, NEI, or UNPARSEABLE."""
        response = ollama.generate(
            model=self.model,
            prompt=PROMPT.format(document=document, claim=claim),
            options={"temperature": 0},
        )
        return self.parse(response["response"])

    @staticmethod
    def parse(text: str) -> str:
        """Find the first label the model wrote in its answer."""
        text = text.upper()
        found = {label: text.find(label) for label in LABELS if label in text}
        if not found:
            return "UNPARSEABLE"
        return min(found, key=found.get)