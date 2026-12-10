"""Basic local Ollama chat helper."""
import ollama

def ask_llama(prompt, model="llama3.2"):
    response=ollama.chat(model=model,messages=[{"role":"user","content":prompt}])
    return response["message"]["content"]
