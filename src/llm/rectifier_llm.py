from .base_llm import BaseLLM


class RectifierLLM(BaseLLM):
    """Response-verification pass used by rectify_response().

    Runs at the lowest temperature of any profile because this is a
    judgment/correction task -- consistency matters more than creativity.
    """

    profile_name = "rectifier"
    description = "Verifies and corrects a draft answer"
    default_system_prompt = (
        "You verify answers. Check the given response against the question for "
        "factual, logical, and arithmetic errors. If it is correct, return it "
        "unchanged; otherwise return the corrected response only."
    )

    def rectify(self, question, response, **kwargs):
        """Check a draft response against its question and return the verified text."""
        prompt = f"Question:\n{question}\n\nDraft response:\n{response}\n\nVerified response:"
        return self.invoke(prompt, **kwargs)
