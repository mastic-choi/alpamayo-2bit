"""Design 11: the tokenizer built without weights equals model.tokenizer. Usage: check_tokenizer.py MODEL_DIR"""
import sys

from a2b.data import get_processor, load_model

model_dir = sys.argv[1]
model = load_model(model_dir)
tok = get_processor(model_dir).tokenizer
same = tok.get_vocab() == model.tokenizer.get_vocab() and tok.traj_token_ids == model.tokenizer.traj_token_ids
print("TOKENIZER_EQUAL", same, len(tok), len(model.tokenizer))
