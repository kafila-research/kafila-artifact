"""The prompt as the model's own chat template renders it, for a runner that takes text.

    chat_prompt.py REPO PROMPT > prompt.txt

exo's ChatGPT API and the Petals client both put a prompt through the model's
chat template (Hugging Face's apply_chat_template, with the generation prompt)
before tokenizing it. Kafila's /v1/completions takes text and tokenizes it as
given, so it is sent the same rendering, and all three prefill the same tokens:
the comparison is then of the systems, not of the prompts. The template's own
beginning-of-text token is kept, since a runner that adds none (Kafila's
tokenizer for Llama 3 adds none) would otherwise lose it; Kafila counted 51
prompt tokens on Llama-3.2-1B for this, as Petals did.
"""
import sys

from huggingface_hub import snapshot_download
from transformers import AutoTokenizer

repo, prompt = sys.argv[1], sys.argv[2]
src = snapshot_download(repo, allow_patterns=["tokenizer*", "special_tokens_map.json", "chat_template*"])
tok = AutoTokenizer.from_pretrained(src)
sys.stdout.write(tok.apply_chat_template([{"role": "user", "content": prompt}], tokenize=False, add_generation_prompt=True))
