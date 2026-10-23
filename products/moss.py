"""MOSS-Image (comfy CLIPLoader type "moss_image"): Qwen3.5-9B, last layer AFTER the final RMSNorm.

comfy's MOSSImageTEModel wraps Qwen35ClipModel(layer="last"): the output of the final norm, the same thing the official
diffusers pipeline takes as last_hidden_state. llama.cpp's embedding output with final_norm=True is exactly that, so
this is the Boogu recipe on a Qwen3.5 GGUF. The tokenizer (comfy's MOSSImageTokenizer) wraps the prompt in the chat
template with an open think block, as the official pipeline does (enable_thinking=True).
The rewrite runs with thinking off (chatml_qwen3), as a prompt enhancer does.
"""
from comfy.text_encoders import moss_image, qwen35

from . import Product, chatml_qwen3, register
from .qwen3_4b import make_clip, te_class
from .qwen3vl_8b import DHQwen3VLClip

PAD = 248044   # Qwen3.5's pad (comfy Qwen35ClipModel special_tokens)


class DHMossClip(DHQwen3VLClip, qwen35.Qwen35ClipModel):
    """comfy's Qwen35ClipModel attributes, the dual-head engine instead of the 9B torch transformer."""
    FINAL_NORM = True

    def __init__(self, device="cpu", dtype=None, attention_mask=True, model_options={}, **kwargs):
        super().__init__(device=device, dtype=dtype, attention_mask=attention_mask, model_options=model_options)
        self.special_tokens = {"pad": PAD}
        self.num_layers = 32


DHMossTE = te_class(moss_image.MOSSImageTEModel, DHMossClip, name="qwen35_9b")

register(Product("moss_image", "MOSS-Image", arch="qwen35", n_embd=4096, taps=False,
                 make_clip=lambda backend: make_clip(moss_image.MOSSImageTokenizer, DHMossTE, backend),
                 chat=chatml_qwen3))
