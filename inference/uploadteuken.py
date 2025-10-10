import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model_name = "openGPT-X/Teuken-7B-instruct-research-v0.4"
model_name_local = "teuken-fact20"
model = AutoModelForCausalLM.from_pretrained(
    model_name_local,
    trust_remote_code=True,
    torch_dtype=torch.bfloat16
)
model.push_to_hub("andy300/teuken-fact20", safe_serialization=True, max_shard_size="2GB")

