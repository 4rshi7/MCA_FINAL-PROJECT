# Install transformers from `main` or from this stable branch:
# !pip install git+https://github.com/huggingface/transformers@v4.49.0-SmolVLM-2

from transformers import AutoProcessor, AutoModelForImageTextToText
import torch

model_path = "HuggingFaceTB/SmolVLM2-500M-Video-Instruct"
processor = AutoProcessor.from_pretrained(model_path)
model = AutoModelForImageTextToText.from_pretrained(
    model_path,
    torch_dtype=torch.bfloat16,
    _attn_implementation="eager",
).to("cuda")

messages = [
  
    {
        "role": "user",
        "content": [
            {"type": "video", "path": "Assault018_x264.mp4"},
            {"type": "text", "text": " Describe this video in 200 tokens ."}
        ]
    },
]

inputs = processor.apply_chat_template(
    messages,
    add_generation_prompt=True,
    tokenize=True,
    return_dict=True,
    return_tensors="pt",
).to(model.device, dtype=torch.bfloat16)

print(inputs)

generated_ids = model.generate(**inputs, do_sample=False , max_new_tokens=200)
generated_texts = processor.batch_decode(
    generated_ids,
    skip_special_tokens=True,
)

print(generated_texts[0])
