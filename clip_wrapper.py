import numpy as np
import torch
from concurrent.futures import ThreadPoolExecutor
from transformers import CLIPModel, CLIPProcessor
from config import MODEL_NAME, DEVICE, BATCH_SIZE, PREPROCESS_THREADS

class CLIPWrapper:
    def __init__(self, model_name=MODEL_NAME, device=DEVICE, batch_size=BATCH_SIZE,
                 preprocess_threads=PREPROCESS_THREADS):
        self.model_name = model_name
        self.device = device
        self.batch_size = batch_size
        self.model = CLIPModel.from_pretrained(model_name).to(device)
        self.processor = CLIPProcessor.from_pretrained(model_name, use_fast=False)
        self.model.eval()

        if device == "cuda":
            self.model = self.model.half()

        # Thread pool for image preprocessing (resize + normalise). Each image is
        # processed independently, so splitting a batch across threads gives
        # exactly the same tensors as processing it in one call.
        self._threads = max(1, int(preprocess_threads))
        self._pool = ThreadPoolExecutor(max_workers=self._threads) if self._threads > 1 else None

        # Cache for text embeddings — same class-list is reused across severities/templates
        self._text_emb_cache: dict = {}

    def _pixel_values(self, images):
        """Preprocess a list of PIL images into a [N, 3, H, W] float tensor."""
        def run(chunk):
            return self.processor(images=chunk, return_tensors="pt")["pixel_values"]

        if self._pool is None or len(images) < 2 * self._threads:
            return run(images)
        size = -(-len(images) // self._threads)          # ceil division
        chunks = [images[i:i + size] for i in range(0, len(images), size)]
        return torch.cat(list(self._pool.map(run, chunks)), dim=0)   # order preserved

    def batch_image_embeddings(self, images):
        if not isinstance(images, list):
            images = [images]

        embeddings = []
        for i in range(0, len(images), self.batch_size):
            batch_images = images[i:i + self.batch_size]
            pixel_values = self._pixel_values(batch_images).to(self.device)
            if self.device == "cuda":
                pixel_values = pixel_values.half()
            with torch.no_grad():
                emb = self.model.get_image_features(pixel_values=pixel_values)
                emb = emb / emb.norm(p=2, dim=-1, keepdim=True)
                emb_np = emb.cpu().float().numpy()
            del pixel_values, emb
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

    def close(self):
        """Release the model and the preprocessing threads (call between models)."""
        if self._pool is not None:
            self._pool.shutdown(wait=True)
            self._pool = None
        self.clear_text_cache()
        self.model = None
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
