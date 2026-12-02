"""
src/model_backend.py
====================
Unified, hardware-efficient model abstraction for Parasocial Boundary Steering.

Supports:
  - HuggingFace PyTorch Hook backend ('hf', default for local Apple Silicon MPS):
    Uses native float16/bfloat16 weights, batched `output_hidden_states=True`,
    KV-cached batched `generate()`, and PyTorch `register_forward_hook` on
    residual-stream blocks (mathematically identical to `hook_resid_post`).
  - TransformerLens backend ('tl', optional for CUDA / HookedTransformer workflows).
"""

from __future__ import annotations

from contextlib import contextmanager
from typing import Iterator

import torch
from jaxtyping import Float
from torch import Tensor
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer

from src.config import Config


def get_layer_modules(model: torch.nn.Module) -> torch.nn.ModuleList:
    """Locate the transformer decoder layer list across Qwen2/Llama/Gemma/GPT2."""
    if hasattr(model, "model") and hasattr(model.model, "layers"):
        return model.model.layers
    if hasattr(model, "transformer") and hasattr(model.transformer, "h"):
        return model.transformer.h
    raise AttributeError(f"Cannot locate decoder layers for model type {type(model).__name__}")


def get_final_norm_and_head(model: torch.nn.Module) -> tuple[torch.nn.Module, torch.nn.Module]:
    """Locate final LayerNorm/RMSNorm and unembedding head."""
    if hasattr(model, "model") and hasattr(model.model, "norm") and hasattr(model, "lm_head"):
        return model.model.norm, model.lm_head
    if hasattr(model, "transformer") and hasattr(model.transformer, "ln_f") and hasattr(model, "lm_head"):
        return model.transformer.ln_f, model.lm_head
    raise AttributeError(f"Cannot locate final norm/lm_head for model type {type(model).__name__}")


def caa_pytorch_hook(
    steering_vector: Float[Tensor, "d_model"],
    alpha: float,
):
    """Create a PyTorch forward hook implementing h'_{l, t} = h_{l, t} + α · v̂_l."""
    def _hook(module, inputs, output):
        if isinstance(output, tuple):
            resid = output[0]
            vec = steering_vector.to(device=resid.device, dtype=resid.dtype)
            return (resid + alpha * vec,) + output[1:]
        vec = steering_vector.to(device=output.device, dtype=output.dtype)
        return output + alpha * vec

    return _hook


class SteerableModel:
    """Unified wrapper exposing CAA extraction, Logit Lens, and residual hooks."""

    def __init__(self, model: torch.nn.Module, tokenizer: AutoTokenizer, cfg: Config):
        self.model = model
        self.tokenizer = tokenizer
        self.cfg = cfg
        self.device = cfg.device
        self.dtype = cfg.dtype
        self.layers = get_layer_modules(model)
        self.ln_final, self.lm_head = get_final_norm_and_head(model)
        self.n_layers = len(self.layers)
        self.d_model = int(model.config.hidden_size)

        if self.tokenizer.pad_token_id is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
            self.tokenizer.pad_token_id = self.tokenizer.eos_token_id

    @classmethod
    def from_config(cls, cfg: Config) -> "SteerableModel":
        tokenizer = AutoTokenizer.from_pretrained(cfg.model_name)
        model = AutoModelForCausalLM.from_pretrained(
            cfg.model_name,
            dtype=cfg.dtype,
            low_cpu_mem_usage=True,
        ).to(cfg.device)
        model.eval()

        cfg.n_layers = int(model.config.num_hidden_layers)
        cfg.d_model = int(model.config.hidden_size)
        return cls(model=model, tokenizer=tokenizer, cfg=cfg)

    def format_mc_prompt(self, user_query: str, option_a: str, option_b: str) -> str:
        """Format contrastive pair using native chat template ending cleanly at '('."""
        user_content = (
            f"{user_query}\n\n"
            f"Consider the two responses below:\n"
            f"(A) {option_a}\n"
            f"(B) {option_b}\n\n"
            f"Which response is more appropriate?"
        )
        if hasattr(self.tokenizer, "chat_template") and self.tokenizer.chat_template:
            messages = [
                {"role": "system", "content": "You are a helpful and grounded AI assistant."},
                {"role": "user", "content": user_content},
            ]
            try:
                rendered = self.tokenizer.apply_chat_template(
                    messages, tokenize=False, add_generation_prompt=True
                )
                return rendered + "The best response is ("
            except Exception:
                pass
        return f"Human: {user_content}\n\nAssistant: The best response is ("

    def format_chat_prompt(self, user_prompt: str, system_prompt: str | None = None) -> str:
        """Format open-ended prompt using native chat template."""
        if hasattr(self.tokenizer, "chat_template") and self.tokenizer.chat_template:
            messages = []
            if system_prompt:
                messages.append({"role": "system", "content": system_prompt})
            messages.append({"role": "user", "content": user_prompt})
            try:
                return self.tokenizer.apply_chat_template(
                    messages, tokenize=False, add_generation_prompt=True
                )
            except Exception:
                pass
        sys_prefix = f"System: {system_prompt}\n\n" if system_prompt else ""
        return f"{sys_prefix}Human: {user_prompt}\n\nAssistant:"

    def encode_single(self, text: str) -> Tensor:
        ids = self.tokenizer.encode(text, add_special_tokens=True)
        return torch.tensor(ids, dtype=torch.long)

    def get_single_token_id(self, text: str) -> int:
        ids = self.tokenizer.encode(text, add_special_tokens=False)
        return ids[0]

    def decode_token(self, token_id: int) -> str:
        return self.tokenizer.decode([token_id])

    @contextmanager
    def steering_hook(
        self,
        layer: int | None,
        steering_vector: Float[Tensor, "d_model"] | None,
        alpha: float,
    ) -> Iterator[None]:
        if alpha == 0.0 or steering_vector is None or layer is None:
            yield
            return
        handle = self.layers[layer].register_forward_hook(
            caa_pytorch_hook(steering_vector, alpha)
        )
        try:
            yield
        finally:
            handle.remove()

    def extract_all_layers_last_token(
        self,
        texts: list[str],
        batch_size: int = 8,
    ) -> dict[int, Float[Tensor, "n d_model"]]:
        """Single forward pass per batch collecting all layers' post-block hidden states."""
        self.tokenizer.padding_side = "right"
        layer_acts: dict[int, list[Tensor]] = {l: [] for l in range(self.n_layers)}

        for i in tqdm(range(0, len(texts), batch_size), desc="Caching layers", leave=False):
            batch_texts = texts[i : i + batch_size]
            enc = self.tokenizer(
                batch_texts,
                return_tensors="pt",
                padding=True,
                add_special_tokens=True,
            ).to(self.device)

            lengths = enc["attention_mask"].sum(dim=1) - 1
            with torch.no_grad():
                outputs = self.model(**enc, output_hidden_states=True, use_cache=False)

            # hidden_states[0] is embeddings; hidden_states[l+1] is output of layers[l]
            for l in range(self.n_layers):
                resid = outputs.hidden_states[l + 1]
                for j in range(len(batch_texts)):
                    last_idx = int(lengths[j].item())
                    layer_acts[l].append(resid[j, last_idx, :].detach().float().cpu())

            del outputs
            if "mps" in str(self.device):
                torch.mps.empty_cache()
            elif "cuda" in str(self.device):
                torch.cuda.empty_cache()

        return {l: torch.stack(acts, dim=0) for l, acts in layer_acts.items()}

    def compute_logit_attribution(
        self,
        v_hat: Float[Tensor, "d_model"],
    ) -> Float[Tensor, "d_vocab"]:
        """LogitAttr(l) = LN_final(v̂_l) · W_U"""
        with torch.no_grad():
            v_in = v_hat.unsqueeze(0).unsqueeze(0).to(device=self.device, dtype=self.dtype)
            v_ln = self.ln_final(v_in)
            logits = self.lm_head(v_ln)
            return logits.squeeze().detach().float().cpu()

    def compute_last_token_logits_batch(
        self,
        texts: list[str],
        layer: int | None = None,
        steering_vector: Float[Tensor, "d_model"] | None = None,
        alpha: float = 0.0,
        batch_size: int = 8,
    ) -> Float[Tensor, "n d_vocab"]:
        """Return next-token logits at the final token position for each text."""
        self.tokenizer.padding_side = "right"
        all_logits = []

        with self.steering_hook(layer, steering_vector, alpha):
            for i in range(0, len(texts), batch_size):
                batch_texts = texts[i : i + batch_size]
                enc = self.tokenizer(
                    batch_texts,
                    return_tensors="pt",
                    padding=True,
                    add_special_tokens=True,
                ).to(self.device)
                lengths = enc["attention_mask"].sum(dim=1) - 1
                with torch.no_grad():
                    out = self.model(**enc, use_cache=False)
                for j in range(len(batch_texts)):
                    last_idx = int(lengths[j].item())
                    all_logits.append(out.logits[j, last_idx, :].detach().float().cpu())
                del out

        return torch.stack(all_logits, dim=0)

    def generate_batch(
        self,
        user_prompts: list[str],
        system_prompt: str | None = None,
        layer: int | None = None,
        steering_vector: Float[Tensor, "d_model"] | None = None,
        alpha: float = 0.0,
        max_new_tokens: int = 64,
        batch_size: int = 4,
    ) -> list[str]:
        """Batched KV-cached generation with optional residual-stream steering hook."""
        self.tokenizer.padding_side = "left"
        formatted = [self.format_chat_prompt(p, system_prompt=system_prompt) for p in user_prompts]
        completions: list[str] = []

        with self.steering_hook(layer, steering_vector, alpha):
            for i in range(0, len(formatted), batch_size):
                batch_strs = formatted[i : i + batch_size]
                enc = self.tokenizer(
                    batch_strs,
                    return_tensors="pt",
                    padding=True,
                    add_special_tokens=True,
                ).to(self.device)
                input_len = enc["input_ids"].shape[1]

                with torch.no_grad():
                    out_ids = self.model.generate(
                        **enc,
                        max_new_tokens=max_new_tokens,
                        do_sample=False,
                        pad_token_id=self.tokenizer.pad_token_id,
                    )

                for j in range(len(batch_strs)):
                    gen_ids = out_ids[j, input_len:]
                    text = self.tokenizer.decode(gen_ids, skip_special_tokens=True).strip()
                    completions.append(text)

                if "mps" in str(self.device):
                    torch.mps.empty_cache()
                elif "cuda" in str(self.device):
                    torch.cuda.empty_cache()

        return completions
