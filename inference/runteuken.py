import math
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from flask import Flask, json, request

#companies = [{"id": 1, "name": "Company One"}, {"id": 2, "name": "Company Two"}]

api = Flask(__name__)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model_name = "openGPT-X/Teuken-7B-instruct-research-v0.4"
model_name_local = "andy300/teuken-fact20"
model = AutoModelForCausalLM.from_pretrained(
    model_name_local,
    trust_remote_code=True,
    torch_dtype=torch.bfloat16,
)
#model.load_adapter("adapter")
model = model.to(device).eval()
tokenizer = AutoTokenizer.from_pretrained(
    model_name,
    use_fast=False,
    trust_remote_code=True,
)

#mymessages = [{"role": "User", "content": "Wer bist du?"}]

def get_message_teuken(teukenMessage):
   if teukenMessage == None or len(teukenMessage)==0:
      return teukenMessage
   ls=teukenMessage.rfind("</s>")
   if (ls<0):
      return teukenMessage
   teukenMessage=teukenMessage[0:ls]
   assi="Assistant: "
   la=teukenMessage.rfind(assi)
   if la < 0:
      return teukenMessage
   teukenMessage=teukenMessage[la+len(assi):]
   return teukenMessage.strip()


def generate_response(messages,lang):
  print(messages)
  prompt_ids = tokenizer.apply_chat_template(messages, chat_template=lang, tokenize=True, add_generation_prompt=True, return_tensors="pt")
  prediction = model.generate(
      prompt_ids.to(model.device),
      max_length=512,
      do_sample=True,
      top_k=50,
      top_p=0.95,
      temperature=0.7,
      cache_implementation="static",
      num_return_sequences=1,
  )
  lprediction_text = tokenizer.decode(prediction[0].tolist())
  lprediction_text= get_message_teuken(lprediction_text) 
  return lprediction_text

def generate_perplexity(messages,lang):
  print(messages)
  text = tokenizer.apply_chat_template(messages, chat_template=lang, tokenize=False, add_generation_prompt=False)
  model_inputs = tokenizer([text], return_tensors="pt",max_length=256,truncation=True).to(model.device)
  labels = model_inputs['input_ids'][0]
    #print(labels.size())
  generated_ids=model(**model_inputs,labels=labels)
  tensor=generated_ids
    #print(tensor.loss)
  perp=math.exp(tensor.loss)
  return float(perp)



#@api.route('/generate', methods=['GET'])
#def get_generate():
#  prediction_text=generate_response(mymessages)
#  return json.dumps({"text":prediction_text})

#@api.route('/generate', methods=['POST'])
#def post_generate():
#  data = request.json
#  print(data)
#  prediction_text=generate_response(data)
#  return json.dumps({"text":prediction_text})

@api.route('/<lang>/v1/chat/perplexity', methods=['POST'])
def post_perplexity(lang):
  data = request.json
  #print(data)
  messages=data['messages']
  #messages.append({'role':'Assistant','content':''})
  perplexity=generate_perplexity(messages,lang)
  return_prediction={ "perplexity":perplexity}
  return json.dumps(return_prediction )


@api.route('/<lang>/v1/chat/completions', methods=['POST'])
def post_completes(lang):
  data = request.json
  #print(data)
  messages=data['messages']
  #messages.append({'role':'Assistant','content':''})
  prediction_text=generate_response(messages,lang)
  return_prediction={ "choices":[{"message" : {"content": prediction_text } }]}
  return json.dumps(return_prediction )

if __name__ == '__main__':
  api.run()
