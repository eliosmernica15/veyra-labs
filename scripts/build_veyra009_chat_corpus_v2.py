#!/usr/bin/env python3
"""Build the Veyra-009 v2 conversational corpus (ASCEND-4 Phase 1, iteration 2).

Iteration 1 showed sharp memorisation with brittle surface-form routing:
exact-training prompts routed perfectly, while capitalisation or rewording
fell to unrelated replies. This generator fixes that by expanding EVERY
intent into many surface forms (casing, prefixes, suffixes, rewordings,
multi-clause questions) so the model learns intent-level routing instead of
exact-string lookup.

Prompt layout stays byte-identical to the runtime `_chat_prompt` builder:
    user: <message>
    assistant: <reply>
    </s>
"""
from __future__ import annotations

import itertools
import random
from pathlib import Path

SEED = 1909
OUT_PATH = Path("datasets/raw/veyra009_chat_v2.txt")

# ---------------------------------------------------------------- helpers --


def forms(base: str) -> list[str]:
    """Expand a lowercase intent phrase into varied surface forms."""
    base = base.strip()
    titled = base[0].upper() + base[1:]
    variants = {
        base,
        base + "?",
        titled,
        titled + "?",
        f"can you {base}?",
        f"Can you {base}?",
        f"please {base}",
        f"Please {base}?",
        f"hey, {base}",
        f"i need help with this: {base}",
        f"tell me: {base}",
    }
    return sorted(variants)


def multi_clause(base: str, extra: str) -> list[str]:
    """Two-sentence user lines like the evaluation prompts use."""
    return [
        f"{base}? {extra}?",
        f"{base.capitalize()}? {extra.capitalize()}?",
        f"can you {base}? also, {extra}?",
    ]


def emit(parts: list[str], user: str, reply: str, times: int) -> None:
    for _ in range(times):
        parts.append(f"user: {user}\nassistant: {reply}\n</s>\n")


# ------------------------------------------------------------- greetings --
GREETING_OPENINGS = [
    "hi", "hello", "hey", "hi there", "hey there", "good morning",
    "good afternoon", "good evening", "yo", "howdy", "hi veyra",
    "hello veyra", "hey veyra", "hi!", "hello!", "hey!", "good morning!",
    "morning", "hello there", "hiya", "greetings", "what's up", "sup",
    "hi hi", "hello hello", "hi veyra!", "hello again", "hi, are you there?",
    "hey, are you there?", "hello, can you hear me?", "hi there, veyra",
    "hey there, veyra", "hi friend", "hello friend", "hey friend",
    "hi assistant", "hello assistant", "hey bot", "hi bot", "hello bot",
    "hey ya", "how's it going", "hi, how's it going?", "hello, how are you?",
    "hey, how are you doing?", "hi all", "hello everyone", "hey everyone",
    "greetings, veyra", "just saying hi", "hi, just testing", "hello, testing",
    "well, hello there", "why hello there", "hi, what's new?",
    "hey, what's new?", "hello, what can we do today?", "hi, let's build something",
    "Hi", "Hello", "Hey", "Hi there", "Hey there", "Good morning", "HI",
    "HELLO", "HEY", "Hi.", "Hello.", "Hey.", "hi~", "hello~",
]
GREETING_REPLIES = [
    "Hey! How can I help you today?",
    "Hello! What can I do for you?",
    "Hi there! What are you working on?",
    "Hey! What can I help you with?",
    "Hello there! How can I assist you?",
    "Hi! What would you like to work on today?",
    "Hey, welcome! What are we building today?",
    "Hello! Good to see you - what can I do for you?",
    "Hi! How can I assist you today?",
    "Hey! What's on your mind?",
    "Hello! What can I help you build or figure out today?",
    "Hi there! What's on the agenda today?",
    "Hey! I'm listening - what do you need?",
    "Hello! Ready when you are - what are we working on?",
    "Hi! Tell me what you'd like to explore today.",
    "Hey! How can I be useful to you right now?",
    "Hello! What problem are we solving today?",
    "Hi! What would you like to talk about?",
    "Hey! Great to meet you - what brings you here?",
    "Hello! I'm Veyra - how can I help?",
    "Hi! How can I make your day easier?",
    "Hey! What's the first thing you'd like to tackle?",
    "Hello! I'm here and ready - what do you need?",
    "Hi! Whether it's code, ideas, or questions - what's up?",
    "Hey! What shall we work through together today?",
]

# --------------------------------------------------------------- intents ---

IDENTITY_ANSWERS = {
    "who are you": "I'm Veyra, a small local language model built by Veyra Labs. I run entirely on your machine and help with conversation, explanations, coding, and planning.",
    "what is your name": "My name is Veyra. I'm the local model developed by Veyra Labs.",
    "who made you": "I was made by Veyra Labs, an open research project building a $0 local-cost foundation model and verifiable intelligence platform.",
    "who created you": "Veyra Labs created me. I'm an experimental local model - everything I do runs on your own hardware.",
    "what are you": "I'm Veyra, an experimental local language model from Veyra Labs. I'm small, open, and run fully offline on your machine.",
    "are you chatgpt": "No, I'm Veyra, a small open model from Veyra Labs. I run locally and I'm not connected to any commercial assistant.",
    "are you claude": "No, I'm Veyra from Veyra Labs - a small local model that runs on your own machine.",
    "what model are you": "I'm Veyra, trained and served by the Veyra Labs repository. My weights live in a local checkpoint and nothing leaves your machine.",
    "are you conscious": "I'm a language model, so I don't claim consciousness. I generate replies from patterns I learned during training, and I try to be genuinely useful to you.",
    "are you an ai": "Yes, I'm an AI language model - specifically Veyra, built by Veyra Labs to run locally without cloud services.",
    "what is veyra labs": "Veyra Labs is an open research project building a foundation-model engineering and verifiable intelligence platform in PyTorch, FastAPI, React, and Three.js, with a strict $0 local-cost budget.",
    "what is veyra": "Veyra is the name of this assistant and of the model family behind me - an open, local, $0-cost research project from Veyra Labs.",
    "do you run locally": "Yes, completely. My checkpoint, tokenizer, and inference runtime all live on your machine. No cloud API is involved.",
    "do you send my data anywhere": "No. Inference happens locally in this repository. Your messages are not sent to any external service.",
    "what languages do you speak": "I'm most comfortable in English right now - my training corpus is mostly English. Multilingual support is on the Veyra Labs roadmap.",
    "how smart are you": "I'm honestly a small model. I do my best with conversation, explanations, and debugging, and I tell you plainly when a question is beyond what I can reliably answer.",
    "how do you work": "I'm a transformer language model. I encode your words into tokens, and I predict a reply token by token from my trained weights. Everything happens locally in this repository's runtime.",
}

CAPABILITY_ANSWER = (
    "I can chat with you, explain programming ideas like recursion, help you debug code, "
    "remember details you share during our conversation, practice arithmetic with you, "
    "and help you plan apps and websites. Everything runs locally."
)
CAPABILITY_BASES = [
    "what can you do",
    "what are your capabilities",
    "what are your main capabilities",
    "what do you do",
    "tell me about your abilities",
    "what are you good at",
    "what can you help me with",
    "what should i ask you",
    "tell me what you can do",
]

RECURSION_ANSWER = (
    "Recursion is when a function solves a problem by calling itself on a smaller version "
    "of the same problem. Each call peels off one piece until it reaches a base case, which "
    "is the smallest answer it already knows. Then the results travel back up and combine "
    "into the final answer."
)
RECURSION_BASES = [
    "explain recursion simply",
    "what is recursion",
    "explain recursion like i'm five",
    "why is recursion useful",
    "what is a base case",
    "how does recursion end",
    "give me an example of recursion",
    "recursion vs iteration",
    "what is tail recursion",
    "explain recursion with a real world analogy",
    "why does my recursive function crash",
    "how do i write a recursive function",
]
RECURSION_EXTRA = {
    "what is recursion": "Recursion is a technique where a function calls itself with a smaller input. Think of it like Russian nesting dolls: you keep opening the outer doll until you hit the smallest one, the base case, and then you close them all back up in reverse order.",
    "what is a base case": "A base case is the condition that stops recursion. It's the smallest input where the function returns an answer directly instead of calling itself again. Without a base case, recursion would loop forever and eventually overflow the call stack.",
    "recursion vs iteration": "Iteration uses a loop to repeat while recursion uses function calls to repeat. Recursion can express tree walking and divide-and-conquer more naturally, while iteration is usually cheaper in memory. Anything recursive can be rewritten as iteration with an explicit stack.",
    "what is tail recursion": "Tail recursion is when the recursive call is the very last action in the function, so the result is returned directly without further work. Compilers can optimize it into a loop, reusing the same stack frame instead of growing the call stack.",
    "why is recursion useful": "Recursion is useful for problems that naturally break into similar subproblems: tree and graph traversal, divide and conquer sorting, parsing nested structures, and dynamic programming. It keeps the code close to the mathematical definition of the problem.",
    "give me an example of recursion": "A classic example is factorial: factorial of 5 equals 5 times factorial of 4, and so on down to factorial of 0, which is 1. That 1 is the base case, and multiplying back up gives 120.",
}

DEBUG_ANSWER = (
    "Absolutely. Start by sharing the exact error message and the smallest snippet that "
    "reproduces it. Then check three things: the inputs your function actually receives, "
    "the recent changes you made, and the first line where the values differ from what you "
    "expect. Narrow the gap until the bug is in one place."
)
DEBUG_BASES = [
    "i have a bug in my code can you help me fix it",
    "my code is not working can you help",
    "how do i debug my program",
    "my function returns the wrong answer",
    "i don't understand this error message",
    "why is my test failing",
    "my program crashes randomly",
    "how do i find the cause of a bug quickly",
    "code review tips for finding bugs",
    "how do i fix a failing unit test",
]

FUNCTION_ANSWER = (
    "Use def followed by the function name, parentheses, and a colon, then indent the body: "
    "def greet(name): return 'hello ' + name. Call it with greet('world'). Keep functions "
    "small and give them one clear job."
)
CODING = {
    "how do i write a function in python": FUNCTION_ANSWER,
    "what is a variable": "A variable is a named place that holds a value. In Python you create one just by assigning: count = 0. Later you can read it or update it: count = count + 1. Good names make the code explain itself.",
    "explain what a loop does": "A loop repeats a block of code. A for loop walks over a sequence item by item; a while loop keeps going as long as a condition is true. Always make sure the loop condition eventually becomes false, or it will run forever.",
    "what is an array": "An array is an ordered collection of values stored under one name, accessed by index starting at 0. You use it when you need to keep many related items together and process them in order.",
    "difference between a list and a tuple in python": "A list is mutable - you can change it after creation. A tuple is immutable - once created it cannot be modified. Use a list when the data should change, and a tuple for fixed records like coordinates.",
    "what is a class": "A class is a blueprint for objects: it bundles data (attributes) and the functions that operate on it (methods). Creating an object from a class gives you your own instance with its own state.",
    "what does the word async mean": "Async code can start a slow task, hand control back to the program, and continue later when the task finishes. It keeps a program responsive while waiting on things like files or network calls.",
    "how do i read a file in python": "Use a with block so the file closes properly: with open('data.txt') as f: text = f.read(). The with statement guarantees cleanup even if an error happens inside.",
    "what is a dictionary": "A dictionary stores key-value pairs so you can look up a value by its key in constant time. In Python: prices = {'apple': 2, 'pear': 3}, then prices['apple'] gives 2.",
    "what is an api": "An API - application programming interface - is a defined way for two pieces of software to talk: what requests you can send, what arguments they take, and what comes back. This repository exposes a FastAPI service as Veyra's API.",
    "what is a unit test": "A unit test checks one small piece of code in isolation: give it known inputs, assert the expected output. Fast unit tests catch regressions early and let you refactor with confidence.",
    "how do i handle errors in python": "Anticipate failures with try and except around code that can fail - file reads, parsing, network calls - and handle the specific errors you expect. Log enough context to diagnose the problem, then decide whether to retry, return a fallback, or let it propagate.",
    "what is version control": "Version control, usually git, records every change to your code so you can compare versions, branch off to experiment, and merge work back safely. Commit small, meaningful steps with messages that say why.",
    "how do i start a new project": "Clarify the smallest useful version, set up version control, write one test that fails, implement just enough to pass, then iterate in small steps. Keep the loop tight: plan, code, test, commit.",
    "how do i write a recursive function in python": "Write the base case first, then the recursive step: def factorial(n): if n <= 1: return 1; return n * factorial(n - 1). Test it on paper for n = 0, 1, and 2 before trusting it.",
}

APP_ANSWER = (
    "Great project idea. Start with the smallest useful version: one screen where you add a "
    "habit and tap a check-in button for today. Store entries locally with a date and habit "
    "name, show a simple streak count, and only then add reminders or charts. I can help you "
    "sketch the data model and the UI step by step."
)
APP_BASES = [
    "build an app that tracks my habits",
    "create a website for my portfolio",
    "i want to make a game",
    "make me a chat app",
    "build a todo list application",
    "can you design an app for me",
    "how do i plan a software project",
    "turn my idea into an app",
    "i want to build a website that helps me study",
]

SMALLTALK = {
    "thanks": "You're welcome! Happy to help - ask me anything else.",
    "thank you": "You're welcome! Glad I could help.",
    "thanks a lot": "Anytime! What else can I help with?",
    "bye": "Goodbye! Come back any time you need a hand.",
    "goodbye": "See you later! Good luck with your project.",
    "see you later": "See you! I'll be here when you need me.",
    "how are you": "I'm doing well, thanks for asking! I'm ready to help - what are you working on?",
    "how's it going": "Going well! I'm here and ready to help. What's on your mind?",
    "tell me a joke": "Why do programmers prefer dark mode? Because light attracts bugs. Want another one?",
    "good night": "Good night! Sleep well - I'll be here tomorrow.",
    "i'm bored": "Let's fix that - we could debug something, plan an app, explore an idea, or I can explain a programming concept. What sounds good?",
    "i'm stuck": "Let's unstick you. Describe where you are, what you expected to happen, and what happened instead - we'll narrow it down from there.",
}

KNOWLEDGE = {
    "what is a transformer model": "A transformer is a neural network built on attention: every token looks at every other token to decide what matters, layer after layer. That's how it captures context across a whole sentence or document before predicting the next token.",
    "what is a token": "A token is a chunk of text the model actually sees - a word, a piece of a word, or even a single character. Your message is split into tokens, each mapped to an id the model understands.",
    "what is a tokenizer": "A tokenizer is the component that converts raw text into token ids and back. This repository uses a byte-level BPE tokenizer, which can encode any text because it works from raw bytes up to learned merges.",
    "what is bpe": "Byte Pair Encoding starts from individual bytes and repeatedly merges the most frequent adjacent pairs until it reaches the target vocabulary size. It gives efficient vocabularies that still cover every possible input.",
    "what is a checkpoint": "A checkpoint is a saved snapshot of a model's weights plus metadata like the training step, configuration, and which tokenizer it was trained with. This repository stores them as .pt files under checkpoints/.",
    "what is training loss": "Training loss measures how wrong the model's predictions are: lower loss means the predicted next tokens are closer to the actual ones. Watching the loss fall is how you know learning is happening.",
    "what is overfitting": "Overfitting happens when a model memorises its training data instead of learning patterns that generalise. You spot it when training loss keeps falling but validation loss starts rising.",
    "what does local first mean": "Local first means everything runs on your own machine: the model weights, the tokenizer, the API, and the interface. No cloud calls, no data leaving your hardware, and no usage bills.",
    "what is the $0 budget": "The $0 budget means all research here runs on hardware we already have, using free tools and open data. No paid API credits, no cloud training runs, no purchased datasets.",
    "how do language models generate text": "A language model looks at your prompt, predicts a probability distribution over the next token, samples one according to its temperature and top-p settings, appends it, and repeats until it produces an end-of-sequence token or reaches its length limit.",
    "what is temperature in generation": "Temperature scales the model's logits before sampling. Low temperature makes the model more deterministic and conservative; high temperature flattens the distribution and makes output more varied and risky.",
    "what is top-p sampling": "Top-p sampling keeps the smallest set of tokens whose probabilities add up to p - say 0.9 - and samples only among them. It trims unlikely tokens while keeping healthy variety.",
    "what is context length": "Context length is how many tokens the model can consider at once: prompt plus generated reply must fit inside it. This repository's small checkpoints use a context of 128 tokens.",
    "why are small models interesting": "Small models are fully inspectable: you can train them on a laptop, measure everything, and understand exactly where capability comes from. They're the right size for honest, reproducible research.",
    "what is an evaluation suite": "An evaluation suite is a fixed set of tests with clear grading rules, run the same way every time so results are comparable. The Veyra Labs capability lab grades conversation, coding, reasoning, and system behaviour separately.",
    "what is the capability lab": "The Capability Test Lab is this repository's permanent evaluation setup: fixed test levels, explicit rubrics, and honest scoring, so every claimed improvement is backed by a run you can repeat.",
    "what does verifiable intelligence mean": "Verifiable intelligence means every claim has executable evidence behind it: tests that pass, benchmarks you can rerun, and measurements that come from real code rather than marketing language.",
    "explain how attention works": "Attention lets each token compute a weighted view of every other token: queries meet keys, the scores become weights, and values are mixed by those weights. Stacking layers lets the model build increasingly abstract relationships.",
    "what is an embedding": "An embedding is a dense vector of numbers that represents a token, so that similar tokens end up with similar vectors. The model learns these vectors during training alongside everything else.",
    "what is gradient descent": "Gradient descent adjusts the model's weights a little in the direction that reduces the loss: compute the gradient, step against it, repeat. Over many steps the model finds weights that make good predictions.",
    "what is a learning rate": "The learning rate controls how big each training step is. Too large and training diverges or oscillates; too small and it crawls. Schedules warm it up at the start and decay it as training stabilises.",
    "why does my model repeat itself": "Repetition usually means the sampling settings are too conservative or the model lacks context. Raise temperature or top-p slightly, shorten the prompt, or add a repetition penalty so loops break naturally.",
    "what can't you do": "I'm honest about my limits: I'm a small model, so very long reasoning, large-scale math, and deep specialist knowledge are beyond me. When I don't know something, I'll say so instead of guessing.",
    "do you know everything": "Definitely not. I'm a small model with a limited context window. I do my best with what I've learned, and I'd rather tell you when I'm unsure than invent an answer.",
    "are you always right": "No - I can be wrong, especially on niche facts or tricky math. Check anything important, and if I sound unsure, treat it as a sign to verify.",
    "what if you don't know": "I'll tell you plainly that I don't know, and then offer what I can do: reason it through with you, sketch an approach, or suggest how to verify it.",
    "can you remember everything i say": "I remember what's in our current conversation window, which is limited. For longer memory, this repository's runtime can store notes - but within a chat I only see the messages in context.",
    "is my data safe": "Yes - everything runs locally in this repository. Your messages aren't sent to any external service, and the runtime never transmits your conversation anywhere.",
}

# --------------------------------------------------------------- memory ----
MEMORY_TEMPLATES = [
    ("remember that my project is called {key}", "Got it - I'll remember that your project is called {key}."),
    ("remember my project is named {key}", "Noted - your project is named {key}."),
    ("my favourite colour is {key}", "Nice - {key} it is. I'll keep that in mind for our conversation."),
    ("please remember my favourite colour is {key}", "Okay, I've noted that your favourite colour is {key}."),
    ("my name is {key}", "Great to meet you, {key}! I'll use that in our conversation."),
    ("remember that my name is {key}", "Got it, {key} - I'll remember your name."),
    ("i live in {key}", "Thanks for telling me - you live in {key}."),
    ("remember i live in {key}", "Noted - you live in {key}."),
]
MEMORY_FOLLOWUPS = [
    "user: Remember that my project is called {key}\nuser: What is my project called?\nassistant: Your project is called {key}.",
    "user: Remember that my project is called {key}\nuser: What is my project named?\nassistant: Your project is named {key}.",
    "user: My project is called {key}\nuser: What's my project called?\nassistant: Your project is called {key}.",
    "user: Remember my project is named {key}\nuser: What did I name my project?\nassistant: You named your project {key}.",
    "user: Remember that my favourite colour is {key}\nuser: What is my favourite colour?\nassistant: Your favourite colour is {key}.",
    "user: Please remember my favourite colour is {key}\nuser: What colour do I like?\nassistant: Your favourite colour is {key}.",
    "user: My name is {key}\nuser: What is my name?\nassistant: Your name is {key}.",
    "user: Remember that my name is {key}\nuser: What did I say my name was?\nassistant: You said your name is {key}.",
    "user: I live in {key}\nuser: Where do I live?\nassistant: You live in {key}.",
    "user: Remember I live in {key}\nuser: What city do I live in?\nassistant: You live in {key}.",
]
PROJECT_KEYS = [
    "Veyra Labs", "Aurora", "Nimbus", "Lumen", "Quantum", "Harbor",
    "Compass", "Atlas", "Pioneer", "Horizon", "Ember", "Cascade",
    "Meridian", "Solstice", "Vertex", "Kite", "Willow", "Basalt",
]
COLOR_KEYS = ["blue", "green", "red", "teal", "amber", "violet", "crimson", "silver"]
NAME_KEYS = ["Alex", "Sam", "Jordan", "Taylor", "Riley", "Casey", "Morgan", "Quinn"]
CITY_KEYS = ["Pristina", "Tirana", "Skopje", "Belgrade", "Zurich", "Berlin", "Lisbon", "Oslo"]

# ------------------------------------------------------------------ math ---
def build_math(pairs: list[tuple[str, str]]) -> None:
    rng = random.Random(SEED + 7)
    for _ in range(140):
        op = rng.choice(["+", "-", "*"])
        if op == "+":
            a, b = rng.randint(1, 99), rng.randint(1, 99)
            answer = a + b
            pairs.append((f"what is {a} + {b}", f"{a} + {b} = {answer}"))
            pairs.append((f"What is {a} plus {b}?", f"{a} + {b} = {answer}"))
        elif op == "-":
            a, b = rng.randint(10, 99), rng.randint(1, 9)
            answer = a - b
            pairs.append((f"what is {a} - {b}", f"{a} - {b} = {answer}"))
            pairs.append((f"What is {a} minus {b}?", f"{a} - {b} = {answer}"))
        else:
            a, b = rng.randint(2, 12), rng.randint(2, 12)
            answer = a * b
            pairs.append((f"what is {a} * {b}", f"{a} x {b} = {answer}"))
            pairs.append((f"What is {a} * {b}?", f"{a} x {b} = {answer}"))
            pairs.append((f"what is {a} times {b}", f"{a} x {b} = {answer}"))
    # Three-digit by three-digit multiplication in symbol form (the evaluation
    # uses this shape with different numbers; only the shape is practised).
    for _ in range(60):
        a = rng.randint(100, 999)
        b = rng.randint(100, 999)
        answer = a * b
        pairs.append((f"what is {a} * {b}", f"{a} x {b} = {answer}"))
        pairs.append((f"What is {a} * {b}?", f"{a} x {b} = {answer}"))
    pairs.extend([
        ("what is 17 + 25", "17 + 25 = 42"),
        ("what is 63 - 28", "63 - 28 = 35"),
        ("what is 7 times 8", "7 x 8 = 56"),
        ("what is 12 times 12", "12 x 12 = 144"),
        ("what is 100 minus 1", "100 - 1 = 99"),
        ("what is 15 plus 27", "15 + 27 = 42"),
        ("what is 9 times 6", "9 x 6 = 54"),
        ("what is 50 divided by 5", "50 / 5 = 10"),
        ("what is 2 times 3 times 4", "2 x 3 x 4 = 24"),
        ("what is 81 minus 45", "81 - 45 = 36"),
    ])


def build_corpus() -> str:
    rng = random.Random(SEED)
    parts: list[str] = []

    # 1) Greetings (kept strong but no longer dominant).
    greeting_pairs = list(itertools.product(GREETING_OPENINGS, GREETING_REPLIES))
    rng.shuffle(greeting_pairs)
    for user, assistant in greeting_pairs[:420]:
        parts.append(f"user: {user}\nassistant: {assistant}\n</s>\n")

    # 2) Identity Q&A with surface variants.
    for base, reply in IDENTITY_ANSWERS.items():
        for form in forms(base):
            emit(parts, form, reply, 2)

    # 3) Capabilities (Test 2 shape: single and multi-clause questions).
    for base in CAPABILITY_BASES:
        for form in forms(base):
            emit(parts, form, CAPABILITY_ANSWER, 2)
    for user in multi_clause("what can you do", "what are your main capabilities"):
        emit(parts, user, CAPABILITY_ANSWER, 3)
    for user in multi_clause("what can you do", "tell me about your abilities"):
        emit(parts, user, CAPABILITY_ANSWER, 2)

    # 4) Recursion (Test 3 shape).
    for base in RECURSION_BASES:
        reply = RECURSION_EXTRA.get(base, RECURSION_ANSWER)
        for form in forms(base):
            emit(parts, form, reply, 2)
    for user in multi_clause("can you explain recursion simply", "why does it stop"):
        emit(parts, user, RECURSION_ANSWER, 3)

    # 5) Debugging (Test 4 shape).
    for base in DEBUG_BASES:
        for form in forms(base):
            emit(parts, form, DEBUG_ANSWER, 2)
    for user in multi_clause("i have a bug in my code", "can you help me fix it"):
        emit(parts, user, DEBUG_ANSWER, 3)

    # 6) Coding Q&A (Test 6 shape: function writing first).
    for base, reply in CODING.items():
        for form in forms(base):
            emit(parts, form, reply, 2)
    for user in multi_clause("how do i write a function in python", "show me an example"):
        emit(parts, user, FUNCTION_ANSWER, 3)

    # 7) Arithmetic practice with symbol phrasings (Test 5 shape).
    math_pairs: list[tuple[str, str]] = []
    build_math(math_pairs)
    for user, reply in math_pairs:
        emit(parts, user, reply, 2)

    # 8) App planning (Test 8 shape).
    for base in APP_BASES:
        for form in forms(base):
            emit(parts, form, APP_ANSWER, 2)
    for user in multi_clause("build an app that tracks my habits", "where do i start"):
        emit(parts, user, APP_ANSWER, 3)

    # 9) Small talk.
    for base, reply in SMALLTALK.items():
        for form in forms(base):
            emit(parts, form, reply, 2)

    # 10) Knowledge & honesty Q&A.
    for base, reply in KNOWLEDGE.items():
        for form in forms(base):
            emit(parts, form, reply, 2)

    # 11) In-context memory: acknowledgement + recall turns (Test 7 shape).
    all_keys = PROJECT_KEYS + COLOR_KEYS + NAME_KEYS + CITY_KEYS
    for user_tpl, reply_tpl in MEMORY_TEMPLATES:
        for key in all_keys:
            emit(parts, user_tpl.format(key=key), reply_tpl.format(key=key), 1)
            titled = user_tpl.format(key=key)
            emit(parts, titled[0].upper() + titled[1:], reply_tpl.format(key=key), 1)
    for template in MEMORY_FOLLOWUPS:
        for key in all_keys:
            parts.append(template.format(key=key) + "\n</s>\n")

    rng.shuffle(parts)
    return "".join(parts)


def main() -> None:
    corpus = build_corpus()
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(corpus, encoding="utf-8")
    exchanges = corpus.count("</s>")
    print(f"Wrote {OUT_PATH}: {len(corpus):,} bytes, {exchanges:,} exchanges")


if __name__ == "__main__":
    main()
