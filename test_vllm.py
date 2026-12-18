from openai import OpenAI

client = OpenAI(api_key="EMPTY", base_url="http://192.168.141.73:8002/v1", timeout=3600)

resp = client.chat.completions.create(
    model="nanbeige4.3-33b",
    messages=[{"role": "user", "content": "你是谁，你是谁训练的"}],
    temperature=0, top_p=0.95, stream=True,
    extra_body={"chat_template_kwargs": {"enable_thinking": False}},
)
for chunk in resp:
    if chunk.choices and chunk.choices[0].delta.content:
        print(chunk.choices[0].delta.content, end="", flush=True)



# CUDA_VISIBLE_DEVICES=2 \
# VLLM_USE_FLASHINFER_SAMPLER=0 \
# vllm serve /mnt/sdc/llm_weights/Qwen3.8-27B-FP8/ \
#     --served-model-name qwen3.8-27b \
#     --tensor-parallel-size 1 \
#     --max-model-len 262144 \
#     --kv-cache-dtype fp8 \
#     --reasoning-parser qwen3 \
#     --enable-auto-tool-choice \
#     --tool-call-parser qwen3_coder \
#     --attention-backend TRITON_ATTN \
#     --port 8003

# CUDA_VISIBLE_DEVICES=1,2 \
# VLLM_USE_FLASHINFER_SAMPLER=0 \
# vllm serve /mnt/sdc/llm_weights/Nanbeige4.3-33B-FP8/ \
#     --served-model-name nanbeige4.3-33b \
#     --tensor-parallel-size 2 \
#     --max-model-len 262144 \
#     --kv-cache-dtype fp8 \
#     --reasoning-parser qwen3 \
#     --enable-auto-tool-choice \
#     --tool-call-parser qwen3_coder \
#     --attention-backend TRITON_ATTN \
#     --port 8002