from datasets import Dataset
from transformers import (
    AutoTokenizer, AutoModelForSequenceClassification,
    DataCollatorWithPadding, TrainingArguments, Trainer
)
from sklearn.model_selection import train_test_split
import pandas as pd
from databse import database

database.rename(columns={"category_encoded": "labels"}, inplace=True)
database = database.drop(columns=["flags", "intent", "response"])
train_df, test_df = train_test_split(database, test_size=0.2, random_state=42)
model_name = "distilbert-base-uncased"
tokenizer = AutoTokenizer.from_pretrained(model_name)
train_dataset = Dataset.from_pandas(train_df)
test_dataset = Dataset.from_pandas(test_df)
def preprocess_function(examples):
    return tokenizer(examples["instruction"], truncation=True)
train_dataset = train_dataset.map(preprocess_function, batched=True)
test_dataset = test_dataset.map(preprocess_function, batched=True)

data_collator = DataCollatorWithPadding(tokenizer=tokenizer)

id2label = {
    "0": "ACCOUNT",
    "1": "CANCEL",
    "2": "CONTACT",
    "3": "DELIVERY",
    "4": "FEEDBACK",
    "5": "INVOICE",
    "6": "ORDER",
    "7": "PAYMENT",
    "8": "REFUND",
    "9": "SHIPPING",
    "10": "SUBSCRIPTION"
  }
label2id = {
    "ACCOUNT": 0,
    "CANCEL": 1,
    "CONTACT": 2,
    "DELIVERY": 3,
    "FEEDBACK": 4,
    "INVOICE": 5,
    "ORDER": 6,
    "PAYMENT": 7,
    "REFUND": 8,
    "SHIPPING": 9,
    "SUBSCRIPTION": 10
  }
num_labels = len(id2label)

model = AutoModelForSequenceClassification.from_pretrained(
    model_name,
    num_labels=num_labels,
    id2label=id2label,
    label2id=label2id
)

training_args = TrainingArguments(
    output_dir="my_awesome_model",
    learning_rate=2e-5,
    per_device_train_batch_size=16,
    per_device_eval_batch_size=16,
    num_train_epochs=2,
    weight_decay=0.01,
    eval_strategy="epoch",
    save_strategy="epoch",
    load_best_model_at_end=True,
)

trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=train_dataset,
    eval_dataset=test_dataset,
    tokenizer=tokenizer,
    data_collator=data_collator,
)

trainer.train()
trainer.save_model("Customer_Service_Classifier_FT")
tokenizer.save_pretrained("Customer_Service_Classifier_FT")
