import numpy as np
import torch    
from transformers import CLIPModel, CLIPProcessor
from config import MODEL_NAME, DEVICE, BATCH_SIZE

class CLIPWrapper:
    def __init__(self, model_name=MODEL_NAME, device=DEVICE, batch_size=BATCH_SIZE):
        self.device = device
        self.batch_size = batch_size
        self.model = CLIPModel.from_pretrained(model_name).to(device)
        self.processor = CLIPProcessor.from_pretrained(model_name, use_fast=False)
        self.model.eval()

        if device == "cuda":
            self.model = self.model.half()

        # Cache for text embeddings — same class-list is reused across severities/templates
        self._text_emb_cache: dict = {}

    def batch_image_embeddings(self, images):
        if not isinstance(images, list):
            images = [images]

        embeddings = []
        for i in range(0, len(images), self.batch_size):
            batch_images = images[i:i + self.batch_size]
            inputs = self.processor(images=batch_images, return_tensors="pt",
                                    padding=True).to(self.device)
            if self.device == "cuda":
                inputs = {k: v.half() if v.dtype == torch.float32 else v
                          for k, v in inputs.items()}
            with torch.no_grad():
                emb = self.model.get_image_features(**inputs)
                emb = emb / emb.norm(p=2, dim=-1, keepdim=True)
                emb_np = emb.cpu().float().numpy()
            # inputs goes out of scope here → tensors freed immediately
            del inputs, emb
            embeddings.append(emb_np)

        return np.vstack(embeddings)

    def batch_text_embeddings(self, texts):
        """
        Return cached embedding if the same text list was seen before,
        otherwise compute, cache and return.
        Caching eliminates redundant GPU work across severity levels.
        """
        cache_key = tuple(texts)
        if cache_key in self._text_emb_cache:
            return self._text_emb_cache[cache_key]

        embeddings = []
        for i in range(0, len(texts), self.batch_size):
            batch_texts = texts[i:i + self.batch_size]
            inputs = self.processor(text=batch_texts, return_tensors="pt",
                                    padding=True, truncation=True).to(self.device)
            if self.device == "cuda":
                inputs = {k: v.half() if v.dtype == torch.float32 else v
                          for k, v in inputs.items()}
            with torch.no_grad():
                emb = self.model.get_text_features(**inputs)
                emb = emb / emb.norm(p=2, dim=-1, keepdim=True)
                emb_np = emb.cpu().float().numpy()
            del inputs, emb
            embeddings.append(emb_np)

        result = np.vstack(embeddings)
        self._text_emb_cache[cache_key] = result
        return result

    def clear_text_cache(self):
        """Call between unrelated evaluation phases to free cache memory."""
        self._text_emb_cache.clear()