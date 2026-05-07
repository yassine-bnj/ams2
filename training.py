"""
Password Generation with LSTM and GRU
Inspired by nameGeneration.py — adapted for password corpora
Usage:
    # Train LSTM
    python password_generation.py --model_type lstm --trainEval train --trainingData train.txt --evalData eval.txt --model models/lstm.pt

    # Train GRU
    python password_generation.py --model_type gru  --trainEval train --trainingData train.txt --evalData eval.txt --model models/gru.pt

    # Generate passwords (10k / 100k / 1M)
    python password_generation.py --model_type lstm --trainEval generate --model models/lstm.pt --n 10000   --output 10k.txt
    python password_generation.py --model_type lstm --trainEval generate --model models/lstm.pt --n 100000  --output 100k.txt
    python password_generation.py --model_type lstm --trainEval generate --model models/lstm.pt --n 1000000 --output 1M.txt

    # Interactive eval
    python password_generation.py --model_type lstm --trainEval eval --model models/lstm.pt

    # Test coverage against eval set
    python password_generation.py --model_type lstm --trainEval test --model models/lstm.pt --evalData eval.txt --n 10000
"""

from __future__ import unicode_literals, print_function, division

import os, sys, time, math, random, string
import argparse

import torch
import torch.nn as nn

# ─────────────────────────────────────────────
#  CHARACTER VOCABULARY
#  Covers all printable ASCII chars found in the corpora
# ─────────────────────────────────────────────
ALL_CHARS = (
    string.ascii_letters       # a-zA-Z
    + string.digits            # 0-9
    + string.punctuation       # !"#$%&'()*+,-./:;<=>?@[\]^_`{|}~
    + " "                      # space
)
# Remove duplicates while preserving order
_seen = set()
ALL_CHARS = "".join(c for c in ALL_CHARS if not (c in _seen or _seen.add(c)))
EOS_TOKEN = len(ALL_CHARS)          # index for End-Of-Sequence
VOCAB_SIZE = len(ALL_CHARS) + 1     # +1 for EOS


def char2idx(c):
    try:
        return ALL_CHARS.index(c)
    except ValueError:
        return -1  # unknown char


def is_valid_password(pw):
    """Keep only passwords whose every character is in our vocabulary."""
    return len(pw) > 0 and all(char2idx(c) >= 0 for c in pw)


# ─────────────────────────────────────────────
#  DATA LOADING
# ─────────────────────────────────────────────
def load_passwords(filepath):
    passwords = []
    with open(filepath, encoding="utf-8", errors="ignore") as f:
        for line in f:
            pw = line.rstrip("\n")
            if is_valid_password(pw):
                passwords.append(pw)
    print(f"  Loaded {len(passwords):,} valid passwords from {filepath}")
    return passwords


# ─────────────────────────────────────────────
#  TENSOR HELPERS  (same pattern as original)
# ─────────────────────────────────────────────
def input_tensor(password):
    """One-hot tensor  [len, 1, VOCAB_SIZE]"""
    t = torch.zeros(len(password), 1, VOCAB_SIZE)
    for i, c in enumerate(password):
        t[i][0][char2idx(c)] = 1
    return t


def target_tensor(password):
    """LongTensor of next-char indices, ending with EOS"""
    idxs = [char2idx(password[i]) for i in range(1, len(password))]
    idxs.append(EOS_TOKEN)
    return torch.LongTensor(idxs)


def random_training_example(passwords):
    pw = random.choice(passwords)
    return input_tensor(pw), target_tensor(pw)


# ─────────────────────────────────────────────
#  MODELS
# ─────────────────────────────────────────────
class LSTMGenerator(nn.Module):
    """
    Character-level LSTM password generator.

    Architecture:
        Embedding (one-hot bypassed — raw one-hot fed directly)
        → LSTM (num_layers, hidden_size, optional dropout between layers)
        → Linear → LogSoftmax

    Why LSTM for passwords?
      + Captures long-range dependencies (e.g. suffix mirrors prefix)
      + Cell state separates "what to remember" from "what to output"
      - Slower to train than GRU (more parameters)
      - Can overfit on small corpora
    """
    def __init__(self, input_size, hidden_size, output_size, num_layers=2, dropout=0.3):
        super().__init__()
        self.hidden_size = hidden_size
        self.num_layers  = num_layers

        self.lstm = nn.LSTM(
            input_size  = input_size,
            hidden_size = hidden_size,
            num_layers  = num_layers,
            dropout     = dropout if num_layers > 1 else 0.0,
            batch_first = True,
        )
        self.dropout = nn.Dropout(dropout)
        self.fc      = nn.Linear(hidden_size, output_size)
        self.softmax = nn.LogSoftmax(dim=1)

    def forward(self, x, hidden):
        # x: [1, VOCAB_SIZE]  → unsqueeze → [1, 1, VOCAB_SIZE]
        out, hidden = self.lstm(x.unsqueeze(0), hidden)
        # out: [1, 1, hidden_size]
        out = self.dropout(out.squeeze(0))     # [1, hidden_size]
        out = self.softmax(self.fc(out))       # [1, output_size]
        return out, hidden

    def init_hidden(self, device):
        h = torch.zeros(self.num_layers, 1, self.hidden_size).to(device)
        c = torch.zeros(self.num_layers, 1, self.hidden_size).to(device)
        return (h, c)

    def init_hidden_random(self, device):
        h = torch.randn(self.num_layers, 1, self.hidden_size).to(device) * 0.1
        c = torch.randn(self.num_layers, 1, self.hidden_size).to(device) * 0.1
        return (h, c)


class GRUGenerator(nn.Module):
    """
    Character-level GRU password generator.

    Architecture:
        → GRU (num_layers, hidden_size, optional dropout between layers)
        → Linear → LogSoftmax

    Why GRU for passwords?
      + Fewer parameters than LSTM → faster training, less overfitting on small data
      + Update/reset gates still capture medium-range patterns
      + Empirically competitive with LSTM on short sequences (passwords ≤ 20 chars)
      - No explicit cell state → slightly weaker long-range memory
    """
    def __init__(self, input_size, hidden_size, output_size, num_layers=2, dropout=0.3):
        super().__init__()
        self.hidden_size = hidden_size
        self.num_layers  = num_layers

        self.gru = nn.GRU(
            input_size  = input_size,
            hidden_size = hidden_size,
            num_layers  = num_layers,
            dropout     = dropout if num_layers > 1 else 0.0,
            batch_first = True,
        )
        self.dropout = nn.Dropout(dropout)
        self.fc      = nn.Linear(hidden_size, output_size)
        self.softmax = nn.LogSoftmax(dim=1)

    def forward(self, x, hidden):
        # x: [1, VOCAB_SIZE]  → unsqueeze → [1, 1, VOCAB_SIZE]
        out, hidden = self.gru(x.unsqueeze(0), hidden)
        out = self.dropout(out.squeeze(0))     # [1, hidden_size]
        out = self.softmax(self.fc(out))       # [1, output_size]
        return out, hidden

    def init_hidden(self, device):
        return torch.zeros(self.num_layers, 1, self.hidden_size).to(device)

    def init_hidden_random(self, device):
        return torch.randn(self.num_layers, 1, self.hidden_size).to(device) * 0.1


def build_model(model_type, hidden_size, num_layers, dropout, device):
    cls = LSTMGenerator if model_type == "lstm" else GRUGenerator
    return cls(VOCAB_SIZE, hidden_size, VOCAB_SIZE, num_layers, dropout).to(device)


# ─────────────────────────────────────────────
#  TEMPERATURE SAMPLING
# ─────────────────────────────────────────────
def sample_with_temperature(log_probs, temperature=1.0):
    """
    Sample next character index using temperature.
    temperature < 1 → more deterministic (sharper distribution)
    temperature > 1 → more random / diverse
    temperature = 1 → standard softmax sampling
    """
    probs = torch.exp(log_probs / temperature)
    probs = probs / probs.sum()
    return torch.multinomial(probs, 1).item()


# ─────────────────────────────────────────────
#  GENERATION
# ─────────────────────────────────────────────
def generate_password(model, start_str, max_length, device, temperature=1.0):
    """
    Generate a single password given optional start characters.
    Mirrors the sample() function from the original code.
    """
    model.eval()
    with torch.no_grad():
        hidden = model.init_hidden_random(device)

        # Warm up hidden state on the start string
        if len(start_str) > 1:
            for c in start_str[:-1]:
                x = input_tensor(c).squeeze(0).to(device)
                _, hidden = model(x, hidden)

        # Feed last char of start_str as first real input
        inp_char = start_str[-1] if start_str else random.choice(ALL_CHARS)
        x = input_tensor(inp_char).squeeze(0).to(device)
        output_str = start_str

        for _ in range(max_length - len(start_str)):
            out, hidden = model(x, hidden)
            out_flat = out.squeeze(0)   # [VOCAB_SIZE]
            idx = sample_with_temperature(out_flat, temperature)
            if idx == EOS_TOKEN:
                break
            c = ALL_CHARS[idx]
            output_str += c
            x = input_tensor(c).squeeze(0).to(device)

    return output_str


# ─────────────────────────────────────────────
#  SINGLE TRAINING STEP  (mirrors original train())
# ─────────────────────────────────────────────
def train_step(model, optimizer, criterion, inp_tensor, tgt_tensor, device):
    inp_tensor = inp_tensor.to(device)
    tgt_tensor = tgt_tensor.unsqueeze(-1).to(device)

    hidden = model.init_hidden(device)
    model.zero_grad()
    loss = 0

    for i in range(inp_tensor.size(0)):
        out, hidden = model(inp_tensor[i].to(device), hidden)
        # Detach hidden for LSTM (tuple)
        if isinstance(hidden, tuple):
            hidden = (hidden[0].detach(), hidden[1].detach())
        else:
            hidden = hidden.detach()
        loss += criterion(out, tgt_tensor[i])

    loss.backward()
    # Gradient clipping — important for RNNs
    nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
    optimizer.step()

    return loss.item() / inp_tensor.size(0)


# ─────────────────────────────────────────────
#  ACCURACY ON EVAL SET  (coverage metric)
# ─────────────────────────────────────────────
def eval_coverage(model, eval_passwords, n_samples, max_length, device,
                  temperature=1.0):
    """
    Generate n_samples passwords and measure how many appear in eval_passwords.
    Returns coverage % = hits / len(eval_passwords).
    """
    eval_set = set(eval_passwords)
    hits = 0
    generated = set()

    for _ in range(n_samples):
        start = random.choice(string.ascii_lowercase + string.digits)
        pw = generate_password(model, start, max_length, device, temperature)
        if pw not in generated:
            generated.add(pw)
            if pw in eval_set:
                hits += 1

    coverage = 100.0 * hits / len(eval_set) if eval_set else 0.0
    return coverage, hits, len(generated)


# ─────────────────────────────────────────────
#  TRAINING LOOP
# ─────────────────────────────────────────────
def time_since(start):
    s = time.time() - start
    m = math.floor(s / 60)
    s -= m * 60
    return f"{m}m {s:.0f}s"


def training_loop(model, optimizer, criterion, train_passwords, eval_passwords,
                  n_epochs, print_every, eval_every, max_length, device,
                  temperature, model_path, model_type):
    print()
    print(f"  Model     : {model_type.upper()}")
    print(f"  Vocab size: {VOCAB_SIZE}")
    print(f"  Params    : {sum(p.numel() for p in model.parameters()):,}")
    print(f"  Train size: {len(train_passwords):,} passwords")
    print(f"  Eval size : {len(eval_passwords):,} passwords")
    print(f"  Epochs    : {n_epochs:,}")
    print(f"  Device    : {device}")
    print()
    print(f"{'Epoch':>8} {'%':>5} {'Time':>8} {'Avg Loss':>10} {'Inst Loss':>10} {'Eval Coverage':>14}")
    print("-" * 65)

    start       = time.time()
    total_loss  = 0.0
    best_loss   = float("inf")
    all_losses  = []
    best_coverage = 0.0

    model.train()

    for epoch in range(1, n_epochs + 1):
        inp, tgt = random_training_example(train_passwords)
        loss = train_step(model, optimizer, criterion, inp, tgt, device)
        total_loss += loss

        if epoch % print_every == 0:
            avg_loss = total_loss / epoch
            all_losses.append(avg_loss)
            pct = 100.0 * epoch / n_epochs

            # Light eval coverage every eval_every steps
            coverage_str = ""
            if epoch % eval_every == 0 and len(eval_passwords) > 0:
                model.eval()
                cov, hits, uniq = eval_coverage(
                    model, eval_passwords, n_samples=500,
                    max_length=max_length, device=device, temperature=temperature
                )
                model.train()
                coverage_str = f"{cov:>12.2f}%  (hits={hits}, uniq={uniq})"
                if cov > best_coverage:
                    best_coverage = cov
                    torch.save(model, model_path)
                    print(f"  ✔ New best coverage {best_coverage:.2f}% — model saved → {model_path}")
            elif epoch % eval_every == 0:
                torch.save(model, model_path)

            print(f"{epoch:>8,} {pct:>4.1f}% {time_since(start):>8} {avg_loss:>10.4f} {loss:>10.4f}  {coverage_str}")

            # Save best loss model as well
            if avg_loss < best_loss:
                best_loss = avg_loss

    # Final save
    torch.save(model, model_path)
    print()
    print(f"  Training complete.")
    print(f"  Best avg loss   : {best_loss:.4f}")
    print(f"  Best coverage   : {best_coverage:.2f}%")
    print(f"  Total time      : {time_since(start)}")
    print(f"  Model saved     : {model_path}")


# ─────────────────────────────────────────────
#  BULK GENERATION  (produces 10k / 100k / 1M files)
# ─────────────────────────────────────────────
def bulk_generate(model, n, max_length, device, output_path,
                  temperature=1.0, deduplicate=True):
    print(f"\n  Generating {n:,} passwords → {output_path}")
    print(f"  Temperature: {temperature}  |  Dedup: {deduplicate}")

    model.eval()
    generated = set() if deduplicate else None
    passwords = []
    start = time.time()
    attempts = 0

    start_chars = list(string.ascii_lowercase + string.digits + string.ascii_uppercase)

    while len(passwords) < n:
        start_c = random.choice(start_chars)
        pw = generate_password(model, start_c, max_length, device, temperature)
        attempts += 1

        if deduplicate:
            if pw not in generated:
                generated.add(pw)
                passwords.append(pw)
        else:
            passwords.append(pw)

        # Progress every 1% or every 1000 passwords
        if len(passwords) % max(1, n // 100) == 0 or len(passwords) == n:
            elapsed = time.time() - start
            rate = len(passwords) / elapsed if elapsed > 0 else 0
            sys.stdout.write(
                f"\r  [{len(passwords):>{len(str(n))},} / {n:,}]  "
                f"attempts={attempts:,}  rate={rate:.0f} pw/s  "
                f"elapsed={elapsed:.1f}s"
            )
            sys.stdout.flush()

    print()
    os.makedirs(os.path.dirname(output_path) if os.path.dirname(output_path) else ".", exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        f.write("\n".join(passwords) + "\n")

    elapsed = time.time() - start
    print(f"  Done. {len(passwords):,} passwords written in {elapsed:.1f}s ({len(passwords)/elapsed:.0f} pw/s)")
    if deduplicate:
        dedup_rate = 100.0 * len(passwords) / attempts
        print(f"  Uniqueness rate: {dedup_rate:.1f}%  ({attempts:,} attempts for {len(passwords):,} unique)")


# ─────────────────────────────────────────────
#  INTERACTIVE EVAL  (mirrors evaluating())
# ─────────────────────────────────────────────
def interactive_eval(model, max_length, device, temperature):
    print("\n" + "─" * 50)
    print("  Interactive generation  (Ctrl-C to quit)")
    print("  Enter starting characters to seed the generator")
    print("─" * 50)
    try:
        while True:
            start_str = input("\n  Start chars > ").strip()
            if not start_str:
                start_str = random.choice(string.ascii_lowercase)
                print(f"  (using random start: '{start_str}')")
            if not is_valid_password(start_str):
                print("  ⚠ Contains unsupported characters, try again.")
                continue
            pw = generate_password(model, start_str, max_length, device, temperature)
            print(f"  Generated : {pw}")
    except KeyboardInterrupt:
        print("\n  Exiting interactive eval.")


# ─────────────────────────────────────────────
#  TEST / COVERAGE
# ─────────────────────────────────────────────
def test_coverage(model, eval_passwords, n_samples, max_length, device, temperature):
    print(f"\n  Testing coverage on {len(eval_passwords):,} eval passwords")
    print(f"  Generating {n_samples:,} samples ...")
    start = time.time()

    cov, hits, uniq = eval_coverage(
        model, eval_passwords, n_samples, max_length, device, temperature
    )

    elapsed = time.time() - start
    print(f"\n  Results:")
    print(f"    Eval set size     : {len(eval_passwords):,}")
    print(f"    Samples generated : {n_samples:,}")
    print(f"    Unique generated  : {uniq:,}  ({100*uniq/n_samples:.1f}%)")
    print(f"    Hits              : {hits}")
    print(f"    Coverage          : {cov:.4f}%")
    print(f"    Time              : {elapsed:.1f}s")


# ─────────────────────────────────────────────
#  MAIN
# ─────────────────────────────────────────────
def main():
    parser = argparse.ArgumentParser(description="Password generator — LSTM / GRU")

    parser.add_argument("--model_type",    default="lstm",          choices=["lstm", "gru"])
    parser.add_argument("--trainEval",     default="train",         choices=["train", "eval", "test", "generate"])
    parser.add_argument("--trainingData",  default="train.txt",     type=str)
    parser.add_argument("--evalData",      default="eval.txt",      type=str)
    parser.add_argument("--model",         default="models/model.pt", type=str)
    parser.add_argument("--output",        default="generated.txt", type=str, help="Output file for generate mode")

    parser.add_argument("--hidden_size",   default=256,  type=int)
    parser.add_argument("--num_layers",    default=2,    type=int)
    parser.add_argument("--dropout",       default=0.3,  type=float)
    parser.add_argument("--lr",            default=0.001, type=float)
    parser.add_argument("--max_epochs",    default=100000, type=int)
    parser.add_argument("--max_length",    default=20,   type=int,   help="Max password length to generate")
    parser.add_argument("--print_every",   default=1000, type=int)
    parser.add_argument("--eval_every",    default=5000, type=int,   help="Eval coverage every N epochs")
    parser.add_argument("--temperature",   default=1.0,  type=float, help="Sampling temperature (0.5–1.5)")
    parser.add_argument("--n",             default=10000, type=int,  help="Number of passwords to generate/test")
    parser.add_argument("--no_dedup",      action="store_true",      help="Allow duplicate passwords in bulk generation")

    args = parser.parse_args()

    # ── Device ──────────────────────────────
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"\n  Device: {device}")
    if torch.cuda.is_available():
        print(f"  GPU   : {torch.cuda.get_device_name(0)}")

    # ── Paths ────────────────────────────────
    model_dir = os.path.dirname(args.model)
    if model_dir:
        os.makedirs(model_dir, exist_ok=True)

    # ── TRAIN ────────────────────────────────
    if args.trainEval == "train":
        train_passwords = load_passwords(args.trainingData)
        eval_passwords  = load_passwords(args.evalData) if os.path.exists(args.evalData) else []

        if args.max_length < 0:
            args.max_length = int(sum(len(p) for p in train_passwords) / len(train_passwords))
            print(f"  Auto max_length = {args.max_length}")

        model     = build_model(args.model_type, args.hidden_size, args.num_layers, args.dropout, device)
        optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
        criterion = nn.CrossEntropyLoss()

        print("\n" + "═" * 65)
        print(f"  TRAINING — {args.model_type.upper()}")
        print("═" * 65)

        training_loop(
            model         = model,
            optimizer     = optimizer,
            criterion     = criterion,
            train_passwords = train_passwords,
            eval_passwords  = eval_passwords,
            n_epochs      = args.max_epochs,
            print_every   = args.print_every,
            eval_every    = args.eval_every,
            max_length    = args.max_length,
            device        = device,
            temperature   = args.temperature,
            model_path    = args.model,
            model_type    = args.model_type,
        )

    # ── EVAL (interactive) ───────────────────
    elif args.trainEval == "eval":
        model = torch.load(args.model, map_location=device)
        model.eval().to(device)
        interactive_eval(model, args.max_length, device, args.temperature)

    # ── TEST (coverage) ──────────────────────
    elif args.trainEval == "test":
        eval_passwords = load_passwords(args.evalData)
        model = torch.load(args.model, map_location=device)
        model.eval().to(device)
        test_coverage(model, eval_passwords, args.n, args.max_length, device, args.temperature)

    # ── GENERATE (bulk file output) ──────────
    elif args.trainEval == "generate":
        model = torch.load(args.model, map_location=device)
        model.eval().to(device)
        bulk_generate(
            model       = model,
            n           = args.n,
            max_length  = args.max_length,
            device      = device,
            output_path = args.output,
            temperature = args.temperature,
            deduplicate = not args.no_dedup,
        )


if __name__ == "__main__":
    main()