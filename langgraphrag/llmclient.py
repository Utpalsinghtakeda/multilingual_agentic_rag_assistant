import os
import time
from typing import Any, Dict, List, Optional

from databricks.sdk import WorkspaceClient


class DbxModelClient:
    """Thin wrapper around Databricks Model Serving (OpenAI-compatible).

    Uses:
      - chat.completions.create for translation + answering
      - embeddings.create for vectors
      - vision model for multimodal analysis (images, charts, diagrams)

    This wrapper is intentionally minimal so it works in Databricks Apps with an app service principal.
    """

    def __init__(self, chatmodel: str, embedmodel: str, visionmodel: Optional[str] = None):
        self.chatmodel = chatmodel
        self.embedmodel = embedmodel
        self.visionmodel = visionmodel or chatmodel  # Use chat model as fallback

        w = WorkspaceClient()
        # OpenAI-compatible client that targets /serving-endpoints
        self.oai = w.serving_endpoints.get_open_ai_client()

    def chat(self, messages: List[Dict[str, str]], max_tokens: int = 800, temperature: float = 0.2) -> str:
        resp = self.oai.chat.completions.create(
            model=self.chatmodel,
            messages=messages,
            max_tokens=max_tokens,
            temperature=temperature,
        )
        return resp.choices[0].message.content

    def embed(self, texts: List[str], batchsize: int = 64) -> List[List[float]]:
        """Returns list of vectors. Batches to reduce payload size."""
        vectors: List[List[float]] = []
        for i in range(0, len(texts), batchsize):
            batch = texts[i : i + batchsize]
            resp = self.oai.embeddings.create(
                model=self.embedmodel,
                input=batch,
            )
            # OpenAI embedding response: data[i].embedding
            for row in resp.data:
                vectors.append(row.embedding)
        return vectors

    def vision_chat(self, prompt: str, image_base64: str, max_tokens: int = 1000, temperature: float = 0.2) -> str:
        """Analyze images using multimodal vision model.
        
        Args:
            prompt: Text prompt/question about the image
            image_base64: Base64 encoded image data (with or without data URI prefix)
            max_tokens: Maximum tokens in response
            temperature: Sampling temperature
            
        Returns:
            Model's analysis of the image
        """
        # Ensure proper data URI format
        if not image_base64.startswith("data:"):
            image_base64 = f"data:image/png;base64,{image_base64}"
        
        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": prompt},
                    {"type": "image_url", "image_url": {"url": image_base64}}
                ]
            }
        ]
        
        resp = self.oai.chat.completions.create(
            model=self.visionmodel,
            messages=messages,
            max_tokens=max_tokens,
            temperature=temperature,
        )
        return resp.choices[0].message.content
