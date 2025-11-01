import torch
import json
from transformers import BertTokenizer, BertForSequenceClassification


tokenizer = BertTokenizer.from_pretrained("bert-base-uncased")


model_phase1 = BertForSequenceClassification.from_pretrained("saved_model_phase1")
with open("label_mapping_phase1.json") as f:
    label_mapping_phase1 = json.load(f)


model_phase2 = BertForSequenceClassification.from_pretrained("saved_model_phase2")
with open("subreddit_mapping_phase2.json") as f:
    subreddit_mapping_phase2 = json.load(f)


model_phase1.eval()
model_phase2.eval()


device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model_phase1.to(device)
model_phase2.to(device)


def predict_mental_health(text: str):
    inputs = tokenizer(text, return_tensors="pt", truncation=True, padding=True, max_length=512)
    inputs = {k: v.to(device) for k, v in inputs.items()}

    with torch.no_grad():
        outputs1 = model_phase1(**inputs)
        outputs2 = model_phase2(**inputs)

    pred_label_1 = torch.argmax(outputs1.logits, dim=1).item()
    pred_label_2 = torch.argmax(outputs2.logits, dim=1).item()


    cause = label_mapping_phase1[str(pred_label_1)]
    subreddit = subreddit_mapping_phase2[str(pred_label_2)]

    return {
        "Cause Prediction (Phase 1)": cause,
        "Subreddit Type (Phase 2)": subreddit
    }


if __name__ == "__main__":
    text_input = "I feel like everything is falling apart and I can't talk to anyone."
    result = predict_mental_health(text_input)
    print(result)
