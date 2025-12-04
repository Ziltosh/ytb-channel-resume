"""Provider Claude (Anthropic)."""

from typing import Iterator

from anthropic import Anthropic

from .base import AIProvider, AIResponse, Citation, format_timestamp, format_timestamp_url


class ClaudeProvider(AIProvider):
    """Provider utilisant l'API Claude d'Anthropic."""

    def __init__(
        self,
        api_key: str,
        model: str = "claude-sonnet-4-20250514"
    ):
        self.client = Anthropic(api_key=api_key)
        self.model = model

    def query(self, question: str, context: list[dict]) -> AIResponse:
        """Génère une réponse avec contexte RAG."""
        response = self.client.messages.create(
            model=self.model,
            max_tokens=4096,
            system=self._build_system_prompt(),
            messages=[
                {"role": "user", "content": self._build_user_message(question, context)}
            ]
        )

        answer = response.content[0].text if response.content else ""
        citations = self._extract_citations(answer, context)

        return AIResponse(
            answer=answer,
            citations=citations,
            model=self.model,
            tokens_used=response.usage.input_tokens + response.usage.output_tokens
        )

    def stream_query(self, question: str, context: list[dict]) -> Iterator[str]:
        """Streaming de la réponse."""
        with self.client.messages.stream(
            model=self.model,
            max_tokens=4096,
            system=self._build_system_prompt(),
            messages=[
                {"role": "user", "content": self._build_user_message(question, context)}
            ]
        ) as stream:
            for text in stream.text_stream:
                yield text

    def _extract_citations(self, answer: str, context: list[dict]) -> list[Citation]:
        """Extrait les citations de la réponse."""
        citations = []
        seen = set()

        import re
        # Chercher les références [Source N] dans la réponse
        refs = re.findall(r'\[Source\s*(\d+)\]', answer)

        for ref in refs:
            idx = int(ref) - 1
            if idx < 0 or idx >= len(context) or idx in seen:
                continue

            seen.add(idx)
            chunk = context[idx]
            meta = chunk.get("metadata", {})

            start_time = meta.get("start_time", 0)
            video_url = meta.get("video_url", "")

            citations.append(Citation(
                video_title=meta.get("video_title", "Inconnu"),
                video_url=video_url,
                timestamp=format_timestamp(start_time),
                timestamp_url=format_timestamp_url(video_url, start_time),
                excerpt=chunk.get("text", "")[:200] + "..."
            ))

        return citations
