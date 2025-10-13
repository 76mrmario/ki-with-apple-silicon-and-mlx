from mlx_lm import load, generate
from mlx_lm.models.cache import make_prompt_cache
from mlx_lm import stream_generate

#Inspired form
# https://medium.com/@lukekerbs/goodbye-api-keys-hello-local-llms-how-i-cut-costs-by-running-llm-models-on-my-m3-macbook-a3074e24fee5
# Models
# https://pypi.org/project/mlx-lm/#:~:text=Supported,-Models
# mehr zu Fine Tuning und Training
# https://medium.com/@dummahajan/train-your-own-llm-on-macbook-a-15-minute-guide-with-mlx-6c6ed9ad036a

# Load the model (I'm using a 3-bit Llama 3 here - even smaller!) it needs Authentication
# model, tokenizer = load("mlx-community/Llama-3.1-8B-Instruct-3bit")

# Load the model (Mistral 7B Instruct 4bit - open access)
model, tokenizer = load( "mlx-community/Mistral-7B-Instruct-v0.3-4bit",
    tokenizer_config={"trust_remote_code": True}
)
# Generate simple text from a prompt
# prompt = "Write a haiku about coding on a rainy day."
# response = generate(
#     model,
#     tokenizer,
#     prompt,
#     max_tokens=256,
#     verbose=True  # Shows generation stats like speed
# )
# print(response)

# Create a cache for efficient multi-turn conversations
prompt_cache = make_prompt_cache(model,
                                 max_kv_size=4096  # Limit cache size to prevent memory bloat - delete if not needed
                                 )
# Set up our chat history
messages = []
def chat_turn(user_input):
    # Add user message to history
    messages.append({"role": "user", "content": user_input})

    # Format the conversation using the model's chat template
    prompt = tokenizer.apply_chat_template(messages, add_generation_prompt=True)

    # Generate response using cached key-value pairs for efficiency
    response = generate(
        model,
        tokenizer,
        prompt,
        max_tokens=512,
        # temp=0.7, # errors with this
        prompt_cache=prompt_cache
    )

    # Add assistant response to history
    messages.append({"role": "assistant", "content": response})

    return response

def chat_turn_streamly(user_input):
    # Add user message to history
    messages.append({"role": "user", "content": user_input})

    # Format the conversation using the model's chat template
    prompt = tokenizer.apply_chat_template(messages, add_generation_prompt=True)

    # Generate response using cached key-value pairs for efficiency
    for response in stream_generate(
        model,
        tokenizer,
        prompt,
        max_tokens=512,
        prompt_cache=prompt_cache,
        kv_bits=4,             # Quantize cache to 4 bits for Mem-efficiency can be deleted if not needed
        kv_group_size=64       # Quantization group size for Mem-efficiency can be deleted if not needed
        ):
            print(response.text, end="", flush=True)

        # Optional: Display generation speed (I like seeing the stats)
        # if response.generation_tokens % 20 == 0:  # Every 20 tokens
        #     print(f"\n[Speed: {response.generation_tps:.1f} tokens/sec]", end="", flush=True)

    # Add assistant response to history
    messages.append({"role": "assistant", "content": response})
    return

# Example conversation
while True:
    user_input = input("You: ")
    if user_input.lower() in ["exit", "quit"]:
        break
    response = chat_turn(user_input)
    print(f"Assistant: {response}")

