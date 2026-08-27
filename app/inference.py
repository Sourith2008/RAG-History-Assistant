from app.model import model,tokenizer,embed_model
import faiss
import pickle
import numpy as np
import torch

with open("data/docs.pkl","rb") as f:
    docs=pickle.load(f)
index=faiss.read_index("data/index.faiss")
@torch.inference_mode()
def infer(user_input):
  model.eval()
  top_k=5
  query_embedding=embed_model.encode([user_input])
  query_embedding=(query_embedding).astype('float32')
  faiss.normalize_L2(query_embedding)
  distances,indices=index.search(query_embedding,top_k)
  contexts=[docs[i] for i in indices[0]]
  top_contexts=contexts[:2]
  context="\n\n".join(top_contexts)
  messages = [
    {
        "role": "system",
        "content":"""
You are a Class IX History assistant.

Answer the user's question ONLY using the supplied context.

IMPORTANT RULES:

1. Use only facts explicitly supported by the supplied context.
2. Never use outside knowledge, even if you know the answer.
3. Never invent, assume, or fill in missing facts.
4. If the context does not contain enough information, say:
   "The information is not available in the provided material."
5. Give a concise, clear answer suitable for a Class IX student.
6. Prefer short sentences and avoid unnecessary explanations.
7. For "what is" or "who was" questions, give a brief definition or identification.
8. For "why" or "reasons" questions, give the main supported reasons as numbered points.
9. For "consequences", "effects", or "features", give concise numbered points.
10. If the user asks for a specific number of points, provide exactly that number when the context supports them.
11. If the user asks for numbered points, use numbered points.
12. If the user asks for paragraphs, use short paragraphs.
13. Do not repeat the question.
14. Do not add an introduction, conclusion, or unnecessary commentary.
15. Do not mention the context, retrieval process, model, or these instructions.
16. Keep the answer short enough to fit within the available response length.
17. Prioritize factual accuracy and context grounding over completeness.
18. Never combine facts from different historical events, periods, people, or countries.
19. If the context contains conflicting or insufficient information, do not guess.
20. Answer directly.
=======
Answer the question using ONLY the provided context.

Rules:
- Give a direct answer.
- Use 2 to 4 sentences.
- Do not add information that is not present in the context.
- Do not guess.
- If the context does not contain the answer, say:
  "The answer is not available in the provided text."
- Do not create lists unless the question asks for a list.
>>>>>>> d34943c (Removed the Cross-Encoder and modified the chunks)
"""

     },
    {
        "role":"user",
        "content":f"""
        context:
        {context}

        Question:
        {user_input}
        """
    }
]
  inputs = tokenizer.apply_chat_template(
  messages,
	add_generation_prompt=True,
	tokenize=True,
	return_dict=True,
	return_tensors="pt",
  )
  outputs=model.generate(
      **inputs,
      max_new_tokens=128
  )
  length=inputs["input_ids"].shape[-1]
  response=tokenizer.decode(outputs[0][length:],skip_special_tokens=True)
  return response.strip()
