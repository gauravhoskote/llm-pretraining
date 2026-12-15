from tokenizers import Tokenizer as HFTokenizer
from tokenizers import decoders, models, pre_tokenizers, trainers


class Tokenizer():
    """Default character-level tokenizer: every distinct character is one token.

    Subclasses swap in other algorithms by overriding `train`, `encode`,
    `decode` and `vocab_size`.
    """

    def __init__(self, filename=None):
        print(f'{type(self).__name__} initiated')
        self.stoi = {}
        self.itos = {}
        self.content = ""

        if filename is not None:
            with open(filename, 'r', encoding='utf-8') as file:
                self.content = file.read()
            self.train(filename)

    def train(self, filename):
        i = 0
        for c in self.content:
            if c not in self.stoi:
                self.stoi[c] = i
                self.itos[i] = c
                i += 1

    def encode(self, text):
        encoding = []
        for t in text:
            encoding.append(self.stoi[t])
        return encoding

    def decode(self, tokens):
        text = ""
        for t in tokens:
            text += self.itos[t]
        return text

    def get_all_tokens(self):
        return self.encode(self.content)

    def encode_batch(self, texts):
        return [self.encode(t) for t in texts]

    @property
    def eos_id(self):
        """Id of the token that separates documents, or None if the vocabulary has none."""
        return None

    @property
    def vocab_size(self):
        return len(self.itos)


class HuggingFaceTokenizer(Tokenizer):
    """Shared base for tokenizers backed by the Hugging Face `tokenizers` library.

    Subclasses implement `build()`, returning `(hf_tokenizer, trainer)`.
    """

    def __init__(self, filename=None, vocab_size=5000, special_tokens=("[UNK]",)):
        self.target_vocab_size = vocab_size
        self.special_tokens = list(special_tokens)
        self.hf_tokenizer = None
        super().__init__(filename)

    def build(self):
        raise NotImplementedError

    def train(self, filename):
        self.hf_tokenizer, trainer = self.build()
        self.hf_tokenizer.train([filename], trainer)
        self.stoi = self.hf_tokenizer.get_vocab()
        self.itos = {i: s for s, i in self.stoi.items()}

    def encode(self, text):
        return self.hf_tokenizer.encode(text).ids

    def decode(self, tokens):
        return self.hf_tokenizer.decode(list(tokens))

    def encode_batch(self, texts):
        # Encodes many texts in parallel (Rust threads) -- much faster than one at a time.
        return [e.ids for e in self.hf_tokenizer.encode_batch(texts)]

    @property
    def eos_id(self):
        for token in ("<|endoftext|>", "</s>", "[SEP]"):
            token_id = self.hf_tokenizer.token_to_id(token)
            if token_id is not None:
                return token_id
        return None

    @property
    def vocab_size(self):
        return self.hf_tokenizer.get_vocab_size()

    def save(self, path):
        self.hf_tokenizer.save(path)


class PretrainedTokenizer(HuggingFaceTokenizer):
    """Loads an already-trained tokenizer from the Hugging Face Hub (no training).

    `name` is any Hub model id that ships a tokenizer.json, e.g. "gpt2",
    "bert-base-uncased", "EleutherAI/gpt-neox-20b".
    """

    def __init__(self, filename=None, name="gpt2"):
        self.name = name
        super().__init__(filename)
        if self.hf_tokenizer is None:  # no file given, so train() wasn't called
            self.train(None)

    def train(self, filename):
        self.hf_tokenizer = HFTokenizer.from_pretrained(self.name)
        self.stoi = self.hf_tokenizer.get_vocab()
        self.itos = {i: s for s, i in self.stoi.items()}


class BPETokenizer(HuggingFaceTokenizer):
    """Byte-level BPE (GPT-2 style): lossless and never needs an unknown token."""

    def build(self):
        tokenizer = HFTokenizer(models.BPE(unk_token="[UNK]"))
        tokenizer.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
        tokenizer.decoder = decoders.ByteLevel()
        trainer = trainers.BpeTrainer(
            vocab_size=self.target_vocab_size,
            special_tokens=self.special_tokens,
            initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
        )
        return tokenizer, trainer


class WordPieceTokenizer(HuggingFaceTokenizer):
    """WordPiece (BERT style). Splits on whitespace, so decoding normalises spacing."""

    def build(self):
        tokenizer = HFTokenizer(models.WordPiece(unk_token="[UNK]"))
        tokenizer.pre_tokenizer = pre_tokenizers.Whitespace()
        tokenizer.decoder = decoders.WordPiece()
        trainer = trainers.WordPieceTrainer(
            vocab_size=self.target_vocab_size,
            special_tokens=self.special_tokens,
        )
        return tokenizer, trainer


class UnigramTokenizer(HuggingFaceTokenizer):
    """Unigram language model (SentencePiece style), with spaces kept as '▁'."""

    def build(self):
        tokenizer = HFTokenizer(models.Unigram())
        tokenizer.pre_tokenizer = pre_tokenizers.Metaspace()
        tokenizer.decoder = decoders.Metaspace()
        trainer = trainers.UnigramTrainer(
            vocab_size=self.target_vocab_size,
            special_tokens=self.special_tokens,
            unk_token="[UNK]",
        )
        return tokenizer, trainer
