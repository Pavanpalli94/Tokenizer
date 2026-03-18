import os
# from dotenv import load_dotenv, find_dotenv # type: ignore

# Warning control
import warnings
warnings.filterwarnings('ignore')

from transformers import AutoTokenizer

# define the sentence to tokenize
sentence = "This is Tokenizer test to find total tokens in this prompt!"

def load_env():_ = load_dotenv(find_dotenv())

def get_openai_api_key():load_env()
openai_api_key = os.getenv("OPENAI_API_KEY")

# load the pretrained tokenizer
tokenizer = AutoTokenizer.from_pretrained("bert-base-cased")

# apply the tokenizer to the sentence and extract the token ids
token_ids = tokenizer(sentence).input_ids
print(token_ids)

for id in token_ids:
    print(tokenizer.decode(id))




