import requests
import json

response = requests.post(
  url="https://openrouter.ai/api/v1/embeddings",
  headers={
    "Authorization": "Bearer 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",
    "Content-Type": "application/json",
  },
  data=json.dumps({
    "model": "qwen/qwen3-embedding-4b",
    "input": "Your text string goes here",
    # "input": ["text1", "text2", "text3"], # batch embeddings also supported!
    "encoding_format": "float"
  })
)
print(response.json())