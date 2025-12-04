"""Provider Gemini (Google)."""

from typing import Iterator

from google import genai
from google.genai import types

from .base import AIProvider, AIResponse, Citation, format_timestamp, format_timestamp_url


class GeminiProvider(AIProvider):
    """Provider utilisant l'API Gemini de Google."""

    def __init__(
        self,
        api_key: str,
        model: str = "gemini-2.0-flash-exp"
    ):
        self.client = genai.Client(api_key=api_key)
        self.model = model

    def query(self, question: str, context: list[dict]) -> AIResponse:
        """Génère une réponse avec contexte RAG."""
        prompt = f"{self._build_system_prompt()}\n\n{self._build_user_message(question, context)}"

        response = self.client.models.generate_content(
            model=self.model,
            contents=prompt,
            config=types.GenerateContentConfig(
                max_output_tokens=4096,
                temperature=0.7,
            )
        )

        answer = response.text if response.text else ""
        citations = self._extract_citations(answer, context)

        return AIResponse(
            answer=answer,
            citations=citations,
            model=self.model,
            tokens_used=0  # Gemini ne retourne pas toujours le count
        )

    def stream_query(self, question: str, context: list[dict]) -> Iterator[str]:
        """Streaming de la réponse."""
        prompt = f"{self._build_system_prompt()}\n\n{self._build_user_message(question, context)}"

        response = self.client.models.generate_content_stream(
            model=self.model,
            contents=prompt,
            config=types.GenerateContentConfig(
                max_output_tokens=4096,
                temperature=0.7,
            )
        )

        for chunk in response:
            if chunk.text:
                yield chunk.text

    def _extract_citations(self, answer: str, context: list[dict]) -> list[Citation]:
        """Extrait les citations de la réponse."""
        citations = []
        seen = set()

        import re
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
