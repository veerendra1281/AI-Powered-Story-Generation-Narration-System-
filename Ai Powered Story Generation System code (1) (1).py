#####-  AI POWERED STORY GENERATION AND NARRATION SYSTEM  -##############

# step 1:- Data Preparation And Data Cleaning

import pandas as pd # Importing pandas library for data manipulation

# Loading The Data Into python
data = pd.read_csv(r"D:/Ai Powered-Story-generating-System-Project-details/Data Collection/Human_Stories.csv")

# Data Structure
print(data.columns)
pd.set_option("display.max_columns", None) # show full columns
print(data.head())

# Data Shape
print(data.shape)

# Selecting only required columns
df_data = data[[
    "title",
    "story",
    "age_group",
    "safety_violations.present",
    "stereotypes_biases.present"
    ]]

df_data.isnull().max()

# Missing Values
df_data = df_data.dropna(subset = ["title", "story"])

# Removing white spaces
df_data["title"] = df_data["title"].astype(str).str.strip()
df_data["story"] = df_data["story"].astype(str).str.strip()

# Adding Genre Label
def detect_genre(text):
    text = text.lower()
    if "space" in text or "robot" in text:
        return "sci_fi"
    elif "lion" in text or "rabbit" in text:
        return "animal"
    elif "magic" in text or "king" in text:
        return "fantasy"
    elif "lession" in text or "moral" in text:
        return "moral"
    else:
        return "adventure"
    
df_data["genre"] = df_data["story"].apply(detect_genre)

# Model Building
from transformers import GPT2Tokenizer

tokenizer = GPT2Tokenizer.from_pretrained("gpt2")
tokenizer.pad_token = tokenizer.eos_token

# Encoding the title and story together (For fine-tuning GPT-2)
def encode_sample(title, story):
    prompt = f"Title: {title}\nstory:"
    full_input = prompt + " " + story
    return tokenizer(full_input, truncation = True, padding = "max_length", max_length = 512)

# Apply to the DataFrame
encoded_data = df_data.apply(lambda row: encode_sample(row["title"], row["story"]), axis = 1)

from datasets import Dataset
# Creating Hugging face dataset
hf_dataset = Dataset.from_pandas(df_data[["title", "story"]])

#  TTS Narration (Text-to-Speech)
import pyttsx3

engine = pyttsx3.init()     
engine.setProperty("rate", 150) # Speed

# Read The first story
engine.say(df_data.iloc[0]["story"])
engine.runAndWait()

# Copying Data for fine tuning gpt2 model for story generation
final_df = df_data.copy()

# combining title and story into one string for model training
final_df["input_text"] = "Title: " + final_df["title"] + "\nStory: " + final_df["story"] 

# hugging face dataset conversion
from datasets import Dataset
Hf_dataset = Dataset.from_pandas(final_df[["input_text"]])

# Step 3:- Reduce size for faster testing(first 300 samples)
hf_dataset_small = Hf_dataset.select(range(min(300, len(Hf_dataset)))) # avoid  out-of-range error


# Load GPT-2 Tokenizer and Model
# This initializes the pre-trained GPT-2 model and tokenizer for downstream fine-tuning.
from transformers import GPT2Tokenizer, GPT2LMHeadModel

tokenizer = GPT2Tokenizer.from_pretrained("gpt2")
tokenizer.pad_token = tokenizer.eos_token # Necessary due to GPT-2's lack of a default pad token

import torch
model = GPT2LMHeadModel.from_pretrained("gpt2")
model.resize_token_embeddings(len(tokenizer)) # Extend embedding for pad token

# Tokenizing the dataset
def tokenize_function(examples):
    encoding = tokenizer(
        examples["input_text"],
        padding = "max_length",
        truncation = True,
        max_length = 128
    )
    encoding["labels"] = encoding["input_ids"].copy()  # <-- must be INSIDE
    return encoding

tokenized_data = hf_dataset_small.map(tokenize_function, batched = True)

# Set Up Training Arguments
from transformers import TrainingArguments

training_args = TrainingArguments(
    output_dir = "./story_model",
    per_device_train_batch_size = 2,
    num_train_epochs = 1,
    logging_dir = "./logs",
    save_steps = 500,
    logging_steps = 100,
    save_total_limit = 2
)

import transformers
print(transformers.__version__)

# Create Trainer and Train
from transformers import Trainer

trainer = Trainer(
    model = model,
    args = training_args,
    train_dataset = tokenized_data,
    tokenizer = tokenizer
    
)

trainer.train()


# Generating a story from fine-tuning model
prompt = "Title: The Curios Elephant\nStory:"
input_ids = tokenizer.encode(prompt, return_tensors = "pt")

output = model.generate(
    input_ids,
    max_length = 150,
    num_return_sequences = 1,
    do_sample = True,
    top_k = 50,
    top_p = 0.95,
    temperature = 0.9
    
    )
generated_text = tokenizer.decode(output[0], skip_special_tokens = True)
print("📖 Generated Story:\n")
print(generated_text)

# Narrate the Story (Text-to-Speech)
import pyttsx3
engine = pyttsx3.init()
engine.setProperty("rate", 150)
engine.say(generated_text)
engine.runAndWait()

model.save_pretrained("./story_model")
tokenizer.save_pretrained("./story_model")

for name, param in model.named_parameters():
    if param.is_meta:
        print(f"⚠️ {name} is still a meta tensor! Model is broken.")


import os
print(os.listdir("./story_model"))
