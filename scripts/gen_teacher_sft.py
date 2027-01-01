#!/usr/bin/env python3
"""Generate teacher SFT demonstrations on CPU for the native Soren student (WP52).

Design (owner-approved): a pinned Qwen3 teacher may be used *during training
data generation only*. The final Soren student is native and independent: no
teacher weights, no teacher API and no remote specialist are involved at
inference time (see ``docs/soren/SOREN_TEACHER_SFT.md``).

Why this script does not reuse ``require_approved_teacher`` as its gate: every
shipped catalog entry is ``license_verified=False`` / rights review pending.
This script therefore never upgrades the catalog. It requires, for every run,
an explicit run-scoped ``--i-confirm-review <REF>`` recorded verbatim in every
generation record and in the dataset manifest license matrix. Without it the
run is refused before any download or generation. The teacher must still be a
catalog entry with a pinned 40-hex revision and a CPU-feasible hardware class
(the 0.6B and 1.7B entries); the 4B entry is refused here because its ~8 GB
BF16 weights are out of scope for bounded free-runner CPU generation.

Execution model:

* Dry run by default: validates teacher, review reference, prompt pool and
  generation settings, prints the plan and writes nothing.
* ``--execute`` downloads the pinned snapshot into the Hugging Face cache
  (``HF_HOME`` / ``--cache-dir``; in CI that is the runner temp dir, never the
  checkout), then loads it with transformers on CPU with remote code disabled
  and ``local_files_only=True``. Weights are never written into this repo.
* Outputs are validated with
  :func:`ml.foundation.teacher_distillation.validate_generation_record` and
  written via ``write_distillation_artifacts`` (demonstrations JSONL,
  generation records, dataset manifest, summary).

Authentication is never a command-line argument: no token option exists here.
If the Hub download needs a token it reads it from the environment.
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from ml.foundation.teacher_catalog import TeacherEntry, get_teacher  # noqa: E402
from ml.foundation.teacher_distillation import (  # noqa: E402
    DeterministicFilter,
    FilterResult,
    PromptPool,
    build_generation_record,
    build_prompt_pool,
    normalize_generation_params,
    validate_generation_record,
    write_distillation_artifacts,
)

SEED_SOURCE_URI = "repo:scripts/gen_teacher_sft.py#seed-prompts-v1"
SEED_SOURCE_LICENSE = "CC0-1.0"
DOMAINS: Tuple[str, ...] = ("greeting", "general", "math", "code", "summary")
REASON_ECHO = "echo_output"
DEFAULT_MAX_NEW_TOKENS = 256
MAX_NEW_TOKENS_CAP = 512
HARD_NUM_PROMPTS_CAP = 1000

# Original seed prompts written for this pipeline (no benchmark/test copies).
# 24 prompts per domain, 120 in total.
SEED_PROMPTS: Tuple[Tuple[str, str], ...] = (
    # greeting (24)
    ("greeting", "Hi there, how are you doing today?"),
    ("greeting", "Hello! Can you introduce yourself in two sentences?"),
    ("greeting", "Good morning — what is a friendly way to start a conversation with a colleague?"),
    ("greeting", "Hey, what can you help me with today?"),
    ("greeting", "Hello, please say hello and offer three examples of tasks you can do."),
    ("greeting", "Hi, I am new here. How should I introduce myself to a team?"),
    ("greeting", "Good afternoon, can you greet me and ask what I would like to learn?"),
    ("greeting", "Hey there, write a short friendly welcome message for visitors to a library."),
    ("greeting", "Hello, how do you politely decline a meeting you cannot attend?"),
    ("greeting", "Hi, please write a warm one-line greeting for a birthday card."),
    ("greeting", "Good evening, suggest a gentle way to close a meeting on a positive note."),
    ("greeting", "Hello, can you help me write a polite first message to a new neighbour?"),
    ("greeting", "Hey, what is a courteous way to thank someone for their help?"),
    ("greeting", "Hi, give me three short greetings suitable for a classroom."),
    ("greeting", "Hello, write a friendly sign-off for an email to a friend."),
    ("greeting", "Good morning, how can I make a visitor feel welcome at our office?"),
    ("greeting", "Hi there, please introduce me to the idea of small talk in two sentences."),
    ("greeting", "Hello, can you respond politely and ask how my day went?"),
    ("greeting", "Hey, write a short welcome note for students on their first day."),
    ("greeting", "Hi, what is a respectful way to greet an elder you have just met?"),
    ("greeting", "Hello, please greet me as if we are meeting at a community event."),
    ("greeting", "Good day, can you help me phrase a thank-you for a kind invitation?"),
    ("greeting", "Hi, suggest a friendly opening line for a conversation about gardening."),
    ("greeting", "Hello, write two polite sentences to begin a letter to an old friend."),
    # general (24)
    ("general", "Explain in simple words why the Moon changes shape in the sky during a month."),
    ("general", "What is the difference between a virus and a bacterium, in plain language?"),
    ("general", "Describe how a bicycle gear helps a rider climb a hill."),
    ("general", "Why does bread rise when yeast is added to dough?"),
    ("general", "Give three everyday examples of gravity at work."),
    ("general", "Explain what a compass does and how it points north."),
    ("general", "How does a refrigerator keep food cold, in simple terms?"),
    ("general", "What causes the seasons on Earth?"),
    ("general", "Describe the water cycle in four short sentences."),
    ("general", "Why do we see lightning before we hear thunder?"),
    ("general", "Explain the difference between a fruit and a vegetable in everyday cooking."),
    ("general", "How do bees help flowers reproduce?"),
    ("general", "What makes a rainbow appear after rain?"),
    ("general", "Explain in simple terms why the sky looks different at sunset."),
    ("general", "How does sunscreen protect skin from sunlight?"),
    ("general", "Give a short explanation of how vaccines train the immune system."),
    ("general", "Why do leaves change colour in autumn in many temperate regions?"),
    ("general", "Describe how a hot air balloon rises."),
    ("general", "Explain why metal feels cold at room temperature while wood feels warm."),
    ("general", "What is the main job of red blood cells in the human body?"),
    ("general", "How does a microwave oven heat food?"),
    ("general", "Explain the difference between weather and climate in plain language."),
    ("general", "Why does ice float on water?"),
    ("general", "Describe how plants use sunlight to make food, without chemistry jargon."),
    # math (24)
    ("math", "What is 17 plus 28? Show your working."),
    ("math", "A baker makes 6 trays of 12 rolls each. How many rolls is that?"),
    ("math", "If a book costs 9 coins and you pay with 20 coins, how much change do you get?"),
    ("math", "What is half of 84? Explain how you found it."),
    ("math", "A garden has 5 rows with 8 seedlings in each row. How many seedlings are planted?"),
    ("math", "Sara reads 15 pages each day. How many pages does she read in 4 days?"),
    ("math", "What number comes next: 3, 7, 11, 15, ...? Explain the pattern."),
    ("math", "A ribbon is 2 metres long. Cut off 35 centimetres. How long is the ribbon now, in centimetres?"),
    ("math", "Tom has 3 bags with 9 marbles in each bag and loses 4 marbles. How many marbles does he have left?"),
    ("math", "What is 144 divided by 12? Show a short method."),
    ("math", "A class has 24 pupils split equally into 4 groups. How many pupils are in each group?"),
    ("math", "If each ticket costs 7 tokens and Maya buys 6 tickets, what does she spend?"),
    ("math", "What is the next number in the sequence 2, 6, 12, 20, ...?"),
    ("math", "A jar holds 500 millilitres. How many jars are needed to hold 2 litres?"),
    ("math", "Leo runs 3 kilometres each morning for 6 mornings. How far does he run in total?"),
    ("math", "What is 25 percent of 80? Explain your calculation."),
    ("math", "A farmer packs eggs in boxes of 10. She has 137 eggs. How many full boxes can she pack?"),
    ("math", "If a train travels 60 kilometres in each hour, how far does it travel in 3 and a half hours?"),
    ("math", "Nora had 58 stickers, gave away 19, then bought 24 more. How many stickers does she have now?"),
    ("math", "What is the perimeter of a rectangle that is 9 centimetres long and 4 centimetres wide?"),
    ("math", "A cake is shared equally among 8 people and each piece weighs 75 grams. What was the whole cake's weight?"),
    ("math", "Ben cycles the first 12 kilometres in one hour. At the same speed, how long will 30 kilometres take?"),
    ("math", "What fraction of a day is 6 hours? Explain in simple words."),
    ("math", "A shop sells pencils in packs of 5 for 300 cents per pack. What is the cost of 4 packs, in dollars?"),
    # code (24)
    ("code", "Write a Python function that returns the square of a number."),
    ("code", "Write Python code that prints the numbers from 1 to 5, one per line."),
    ("code", "Explain what a Python list is, with a tiny example."),
    ("code", "Write a Python function that adds two numbers and returns the result."),
    ("code", "How do you check whether a number is even in Python? Give an example."),
    ("code", "Write a short Python snippet that counts the words in a sentence."),
    ("code", "Explain the difference between a while loop and a for loop, with a small Python example."),
    ("code", "Write Python code to find the largest of three numbers."),
    ("code", 'What does this Python line do: print(len("hello"))? Explain.'),
    ("code", "Write a Python function that reverses a string."),
    ("code", "Give a tiny example of using a dictionary in Python."),
    ("code", "Write Python code that sums all numbers in a list."),
    ("code", "Explain what a variable is in programming, in simple words."),
    ("code", "Write a Python function that returns True if a word is a palindrome."),
    ("code", "How would you read a text file line by line in Python? Show a short example."),
    ("code", 'Write Python code that prints "Fizz" for multiples of 3 up to 15, "Buzz" for multiples of 5, and "FizzBuzz" for both.'),
    ("code", "Explain what an if-else statement does, with a small example."),
    ("code", "Write a Python function that converts a temperature from Celsius to Fahrenheit."),
    ("code", "How do you create a list of the first four square numbers in Python?"),
    ("code", "Explain in simple terms what a bug in software is and how developers find bugs."),
    ("code", "Write Python code that replaces every space in a sentence with a dash."),
    ("code", "What is a function in programming? Answer with a brief example."),
    ("code", "Write a Python loop that prints each item of a shopping list."),
    ("code", "Explain what comments in code are for and when to use them."),
    # summary (24)
    ("summary", 'Summarize this passage in one sentence: "Regular walking improves mood, strengthens the heart, and helps maintain a healthy weight, which is why doctors often suggest a daily thirty minute walk."'),
    ("summary", 'Summarize in two sentences: "Maya planted tomatoes in spring. She watered them every morning, and by late summer she harvested baskets of ripe fruit to share with her neighbours."'),
    ("summary", 'Give a one sentence summary: "The old lighthouse guided ships away from rocky shores for eighty years before automatic lights replaced its keeper."'),
    ("summary", 'Summarize this text in one sentence: "Bees visit hundreds of flowers each day, carrying pollen from bloom to bloom, and in doing so they help fruit trees and crops produce seeds."'),
    ("summary", 'Condense this paragraph to its main idea in one sentence: "City libraries now lend tools, board games, and sewing kits as well as books, so residents can borrow what they need without buying it."'),
    ("summary", 'Summarize in one sentence: "After three days of rain the river flooded the low fields, but by the weekend the water had fallen and farmers could return to work."'),
    ("summary", 'Write a two sentence summary of this story: "A young potter broke her first vase, learned from the crack, and carefully shaped a stronger bowl the next morning."'),
    ("summary", 'Summarize this passage in one sentence: "Regular exercise in older adults supports balance, strength, and independence, helping many people stay active in their own homes for longer."'),
    ("summary", 'Summarize in two sentences: "The village opened a night train service in spring. Within months, students from nearby towns could reach evening classes without a long bus journey."'),
    ("summary", 'Give a one sentence summary: "A community orchard planted fifty apple trees on unused land. Volunteers now harvest the fruit together and share it with the food bank."'),
    ("summary", 'Summarize in one sentence: "The engineer explained that the bridge design spreads weight evenly across its supports, allowing it to carry heavy lorries safely in all weather."'),
    ("summary", 'Summarize in two sentences: "Jonas kept a weather diary for a whole year. His notes later helped the school garden club choose hardy vegetables for the next season."'),
    ("summary", 'Give a one sentence summary: "Public parks cool surrounding streets because trees shade paths and release moisture, giving residents relief during hot summer days."'),
    ("summary", 'Summarize this text in one sentence: "The baker switched to stone-milled flour. Her loaves gained a deeper flavour, and customers began ordering a day ahead."'),
    ("summary", 'Write a two sentence summary: "A retired sailor taught knot tying at the youth club. The students soon used their new skills to rig a small boat for the harbour festival."'),
    ("summary", 'Summarize in one sentence: "Solar panels on the school roof now generate much of the building\'s daytime electricity, lowering both costs and carbon emissions."'),
    ("summary", 'Give a one sentence summary: "The archivist scanned fragile letters before they faded. Copies are now freely available to families tracing their history."'),
    ("summary", 'Summarize in two sentences: "Priya joined the choir with no singing experience. By winter she was confident enough to perform a solo at the community concert."'),
    ("summary", 'Condense this paragraph in one sentence: "Cover crops planted between harvests protect soil from erosion, retain moisture, and feed helpful microbes through the winter."'),
    ("summary", 'Summarize this passage in one sentence: "The museum extended its opening hours on Fridays, and average visitor numbers rose by a fifth within two months."'),
    ("summary", 'Give a one sentence summary: "A small bakery began delivering bread by bicycle, which cut its costs and delighted customers who lived nearby."'),
    ("summary", 'Summarize in two sentences: "The river froze in January. Children skated on the ice all weekend, and the ferry had to wait for a thaw before crossing again."'),
    ("summary", 'Condense this paragraph in one sentence: "Regular hand washing with soap, especially before meals, greatly reduces the spread of common infections in schools and homes."'),
    ("summary", 'Summarize this passage in two sentences: "Ana studied astronomy at night with a borrowed telescope. After a year of careful notes, she presented her first star chart at the local science fair."'),
)


def seed_prompt_tasks() -> List[Dict[str, Any]]:
    """Return the built-in seed prompts as ``PromptTask``-shaped mappings."""
    return [
        {
            "prompt": prompt,
            "domain": domain,
            "source_uri": SEED_SOURCE_URI,
            "source_license": SEED_SOURCE_LICENSE,
            "split": "train",
            "sealed": False,
            "rights_status": "approved",
            "tags": ["seed", domain],
        }
        for domain, prompt in SEED_PROMPTS
    ]


EXPANDED_SOURCE_URI = "repo:scripts/gen_teacher_sft.py#expanded-prompts-v2"
PROMPT_SETS: Tuple[str, ...] = ("seed", "expanded")


def expanded_prompt_tasks() -> List[Dict[str, Any]]:
    """Deterministic templated prompts (WP62) expanding the 120-prompt seed pool.

    Every prompt is generated from fixed name/item/task tables below (no
    randomness, no external data), so the pool is reproducible and CC0 like
    the seed prompts. Templates favour short, unambiguously answerable tasks
    (exact arithmetic, one-function code, one-sentence summaries) because
    SFT keeps only complete final answers. Prompts are deduplicated by text
    and are disjoint from the seed pool; held-out overlap is additionally
    excluded downstream by the SFT loader's decontamination filter.
    """
    tasks: List[Dict[str, Any]] = []
    seen: set = set()

    def add(domain: str, prompt: str, tag: str) -> None:
        text = " ".join(str(prompt).split())
        if not text or text in seen:
            return
        seen.add(text)
        tasks.append(
            {
                "prompt": text,
                "domain": domain,
                "source_uri": EXPANDED_SOURCE_URI,
                "source_license": SEED_SOURCE_LICENSE,
                "split": "train",
                "sealed": False,
                "rights_status": "approved",
                "tags": ["expanded", tag, domain],
            }
        )

    names = (
        "Maya", "Liam", "Sofia", "Noah", "Aisha", "Carlos", "Priya", "Kenji",
        "Emma", "Omar", "Lena", "Felix", "Nadia", "Tomas", "Ingrid", "Ravi",
    )
    items = (
        ("marble", "marbles"), ("sticker", "stickers"), ("apple", "apples"),
        ("orange", "oranges"), ("book", "books"), ("pencil", "pencils"),
        ("cookie", "cookies"), ("coin", "coins"), ("card", "cards"),
        ("seedling", "seedlings"), ("bottle cap", "bottle caps"),
        ("seashell", "seashells"), ("button", "buttons"), ("ribbon", "ribbons"),
    )

    # --- math: addition / subtraction word problems -------------------------
    for i, name in enumerate(names):
        _sing, plural = items[i % len(items)]
        a, b = 6 + 3 * i, 4 + 2 * i
        add("math", f"{name} has {a} {plural} and buys {b} more. How many {plural} does {name} have in all?", "add-word")
        add("math", f"{name} had {a + b} {plural} and gave {b} to a friend. How many {plural} are left?", "subtract-word")
    # --- math: multiplication (boxes / trays / rows) ------------------------
    for i, name in enumerate(names):
        _sing, plural = items[i % len(items)]
        per_box, boxes = 4 + (i % 5), 3 + (i % 6)
        add("math", f"A shop packs {plural} in boxes of {per_box}. How many {plural} are in {boxes} boxes? Show your working.", "multiply-word")
        add("math", f"{name} arranges {plural} in {boxes} rows with {per_box} in each row. How many {plural} are there in total?", "multiply-word")
    # --- math: equal sharing (exact division) -------------------------------
    for i, name in enumerate(names):
        _sing, plural = items[i % len(items)]
        children, each = 3 + (i % 5), 4 + (i % 7)
        total = children * each
        add("math", f"{total} {plural} are shared equally among {children} children. How many {plural} does each child get?", "divide-word")
    # --- math: change from a payment ----------------------------------------
    for i, name in enumerate(names):
        sing, _plural = items[i % len(items)]
        price, pay = 3 + (i % 9), 20 + 5 * (i % 4)
        if pay <= price:
            pay = price + 10
        add("math", f"One {sing} costs {price} coins and {name} pays with {pay} coins. How much change does {name} get?", "change")
    # --- math: rate x days ---------------------------------------------------
    for i, name in enumerate(names):
        pages, days = 8 + 2 * i, 3 + (i % 6)
        add("math", f"{name} reads {pages} pages every day. How many pages does {name} read in {days} days?", "rate")
    # --- math: two-step give-and-buy -----------------------------------------
    for i, name in enumerate(names):
        _sing, plural = items[i % len(items)]
        start, gave, bought = 30 + 4 * i, 3 + i, 5 + 2 * i
        add("math", f"{name} has {start} {plural}. {name} gives {gave} to a friend and then buys {bought} more. How many {plural} does {name} have now?", "two-step")
    # --- math: direct arithmetic ---------------------------------------------
    for a, b in ((13, 29), (46, 18), (27, 35), (58, 24), (19, 47), (36, 39)):
        add("math", f"What is {a} plus {b}? Show your working.", "add")
    for a, b in ((52, 17), (73, 28), (91, 44), (68, 39), (85, 26), (47, 19)):
        add("math", f"What is {a} minus {b}? Show your working.", "subtract")
    for a, b in ((7, 6), (8, 9), (6, 12), (9, 7), (11, 5), (13, 4), (14, 3), (15, 6)):
        add("math", f"What is {a} multiplied by {b}? Show your working.", "multiply")
    for a, b in ((56, 8), (63, 9), (72, 8), (49, 7), (81, 9), (96, 12)):
        add("math", f"What is {a} divided by {b}? Show your working.", "divide")
    # --- math: sequences, fractions of a number, simple units ----------------
    for start, step in ((2, 3), (5, 4), (10, 5), (3, 7), (8, 6), (14, 4)):
        seq = ", ".join(str(start + step * k) for k in range(4))
        add("math", f"What number comes next: {seq}, ...? Explain the pattern.", "sequence")
    for n in (48, 64, 72, 80, 96, 120):
        add("math", f"What is half of {n}? Explain how you found it.", "half")
        add("math", f"What is a quarter of {n}? Explain how you found it.", "quarter")
    for metres in (1, 2, 3, 4, 5, 6):
        add("math", f"A rope is {metres} metres long. How long is the rope in centimetres?", "units")
    for i, name in enumerate(names[:12]):
        _sing, plural = items[i % len(items)]
        groups = 3 + (i % 4)
        add("math", f"Each of {groups} bags holds 6 {plural}. How many {plural} are held in all the bags?", "multiply-word")

    # --- greeting ------------------------------------------------------------
    audiences = (
        "guests arriving at a small hotel", "students joining a chess club",
        "visitors to a farmers' market", "new members of a book club",
        "guests at a village fete", "children starting at a swimming club",
        "visitors to a local museum", "new volunteers at an animal shelter",
        "students arriving for their first science lesson",
        "guests joining a guided walk in the hills",
        "players joining a Saturday football team", "visitors at a craft fair",
        "new readers joining a library story hour",
        "guests arriving at a family bakery", "students joining a school choir",
        "visitors to a community garden open day",
    )
    for audience in audiences:
        add("greeting", f"Write a short friendly welcome message for {audience}.", "welcome")
    occasions = (
        "thank a neighbour for watering your plants while you were away",
        "decline a birthday invitation politely",
        "ask a colleague to reschedule a meeting",
        "thank a teacher for their help this term",
        "apologise for arriving late to dinner",
        "ask a friend to keep a surprise party secret",
        "thank a host for a lovely meal",
        "decline a meeting invitation because you are travelling",
        "ask a librarian for help finding a book",
        "thank a coach after a hard training session",
        "wish a colleague good luck on their first day",
        "apologise to a neighbour for noisy repairs",
        "ask a shopkeeper about returning a faulty kettle",
        "thank a friend who lent you a bicycle",
        "welcome a new neighbour to your street",
        "close a friendly email to an old school friend",
    )
    for occasion in occasions:
        add("greeting", f"Suggest a polite way to {occasion}. Write two or three sentences.", "polite")
    for i, name in enumerate(names):
        events = (
            "her first day at school", "his new job", "her piano concert",
            "his football final", "her art exhibition", "his graduation",
            "her first day at university", "his music exam",
            "her marathon run", "his new bakery opening",
            "her first day volunteering at a shelter",
            "his chess tournament",
        )
        add("greeting", f"Hello, please greet {name} warmly and wish them well for {events[i % len(events)]}.", "greet-event")

    # --- general: simple explanations ----------------------------------------
    why_topics = (
        "the sky looks blue on a clear day", "metal railings feel cold on a winter morning",
        "a mirror shows your reflection", "bubbles rise to the top of a fizzy drink",
        "we yawn when we are tired", "hair stands up after rubbing a balloon on it",
        "a ball thrown upward comes back down", "wet clothes dry faster on a windy day",
        "sounds echo in a big empty hall", "ice cubes shrink in a warm drink",
        "a compass needle points roughly north", "stars twinkle at night",
        "a heavy ship floats on water", "paint dries after it is spread on a wall",
        "breath clouds on a cold morning", "a straw in water looks bent",
        "seeds need water to sprout", "the Moon shines without making its own light",
        "a bicycle bell makes a ringing sound", "snow melts faster on a dark roof",
        "a magnet picks up paper clips but not wooden beads",
        "tides rise and fall by the coast", "a kettle whistles when the water boils",
        "plants lean toward a window", "we see colour when light hits an object",
        "a boat rocks when passengers move to one side",
        "glass windows let light in but block the wind",
        "a stretched rubber band snaps back into shape",
        "hot air rises above a radiator", "a shadow changes length during the day",
    )
    for topic in why_topics:
        add("general", f"Explain in simple words why {topic}.", "explain-why")
    how_things = (
        "a bicycle pump", "a thermos flask", "solar panels on a roof",
        "a lighthouse", "a parachute", "a water filter jug",
        "a barcode scanner in a shop", "a crane on a building site",
        "a snow shovel", "a pair of binoculars", "a wind-up clock",
        "a hot air balloon burner", "an umbrella", "a food steamer",
        "a garden hose spray nozzle", "a mechanical pencil",
        "a spinning top", "a zip fastener", "a paper plane staying aloft",
        "a postage stamp sticking to an envelope",
    )
    for thing in how_things:
        add("general", f"How does {thing} work, in simple terms?", "explain-how")
    facts = (
        "the main difference between reptiles and amphibians",
        "why farmers rotate crops in their fields",
        "how earthworms help garden soil",
        "why some birds migrate in winter",
        "the job of the roots of a plant",
        "how a caterpillar becomes a butterfly, in four sentences",
        "why the sea tastes salty",
        "how frogs start life in ponds",
        "why autumn leaves fall from trees",
        "how pollen moves from flower to flower",
        "the difference between a river and a lake",
        "why mountains are often colder at the top",
        "how bats find their way in the dark",
        "why bread dough is left to rise before baking",
        "the main parts of a flowering plant and their jobs",
        "how a rainbow can appear without rain falling on you",
        "why sand feels hot in the sun",
        "how trees help prevent soil washing away",
        "the difference between a seed and a nut",
        "why we should protect wetlands",
    )
    for fact in facts:
        add("general", f"Explain {fact} in plain language.", "explain-fact")

    # --- code: write a small function ----------------------------------------
    functions = (
        ("sum_numbers", "takes a list of numbers and returns their total"),
        ("largest_number", "takes a list of numbers and returns the largest one"),
        ("count_vowels", "takes a string and returns how many vowels it contains"),
        ("is_even_number", "takes an integer and returns True if it is even, otherwise False"),
        ("fahrenheit_to_celsius", "takes a temperature in Fahrenheit and returns it in Celsius"),
        ("rectangle_area", "takes a width and a height and returns the area of a rectangle"),
        ("reverse_words", "takes a sentence and returns it with the words in reverse order"),
        ("count_words", "takes a sentence and returns how many words it contains"),
        ("average_value", "takes a list of numbers and returns their average"),
        ("make_greeting", "takes a name and returns a friendly greeting containing that name"),
        ("double_each", "takes a list of numbers and returns a new list with each number doubled"),
        ("square_each", "takes a list of numbers and returns a new list with each number squared"),
        ("first_word", "takes a sentence and returns its first word"),
        ("longest_word", "takes a sentence and returns its longest word"),
        ("to_upper_snake", "takes a phrase and returns it in upper case with underscores instead of spaces"),
        ("is_positive", "takes a number and returns True if it is greater than zero"),
        ("clamp_score", "takes a score and returns 0 if it is below 0, 100 if it is above 100, and the score itself otherwise"),
        ("join_names", "takes a list of names and returns them joined into one comma-separated sentence"),
        ("count_letters", "takes a text and a letter and returns how many times the letter appears"),
        ("multiples_of_three", "takes a limit and returns the list of multiples of 3 up to that limit"),
        ("greet_at_time", "takes an hour and returns a greeting for morning, afternoon or evening"),
        ("grade_letter", "takes a percentage score and returns a letter grade (A, B, C, D or F)"),
        ("flip_case_first", "takes a word and returns it with the first letter upper case and the rest lower case"),
        ("sum_first_n", "takes n and returns the sum of the numbers from 1 to n"),
    )
    for fname, desc in functions:
        add("code", f"Write a Python function called {fname} that {desc}. Include a short example of calling it.", "write-function")
    snippets = (
        "total = 0\nfor number in [4, 7, 2]:\n    total = total + number\nprint(total)",
        "name = 'ana'\nif len(name) > 2:\n    print('long name')\nelse:\n    print('short name')",
        "numbers = [3, 1, 4]\nprint(max(numbers))\nprint(min(numbers))",
        "for i in range(3):\n    print('lap', i + 1)",
        "word = 'hello'\nprint(word.upper())\nprint(len(word))",
        "score = 85\nif score >= 90:\n    print('A')\nelif score >= 80:\n    print('B')\nelse:\n    print('C')",
        "items = []\nitems.append('pen')\nitems.append('book')\nprint(len(items))",
        "text = 'one,two,three'\nparts = text.split(',')\nprint(parts[1])",
        "age = 12\nallowed = age >= 10 and age <= 18\nprint(allowed)",
        "n = 5\nwhile n > 0:\n    print(n)\n    n = n - 1",
        "prices = {'apple': 3, 'pear': 4}\nprint(prices['apple'] * 2)",
        "def area(width, height):\n    return width * height\nprint(area(3, 4))",
        "sentence = 'the cat sat'\nprint(sentence.replace('cat', 'dog'))",
        "values = [10, 20, 30]\nprint(sum(values) / len(values))",
        "letter = 'x'\ncount = 0\nfor ch in 'box fox':\n    if ch == letter:\n        count = count + 1\nprint(count)",
        "missing = [1, 2, 4]\nfor n in range(1, 5):\n    if n not in missing:\n        print('missing', n)",
        "print(' '.join(['red', 'green', 'blue']))",
        "temp = 30\nlabel = 'hot' if temp > 25 else 'mild'\nprint(label)",
        "grid = [[1, 2], [3, 4]]\nprint(grid[1][0])",
        "def shout(text):\n    return text.upper() + '!'\nprint(shout('wow'))",
    )
    for snippet in snippets:
        add("code", f"Explain what this Python code does, step by step:\n\n```python\n{snippet}\n```", "explain-code")

    # --- summary --------------------------------------------------------------
    activities = (
        ("built a birdhouse in the garage", "a family of sparrows moved in by spring", "two weeks"),
        ("planted a vegetable patch behind the school", "pupils harvested carrots by the end of term", "one term"),
        ("repaired the village footbridge", "walkers could cross the stream safely again", "a month"),
        ("trained for a charity fun run", "she finished the race and raised money for the library", "three months"),
        ("started a homework club in the library", "dozens of children improved their reading", "a school year"),
        ("restored an old bicycle", "it became his daily ride to work", "a few weekends"),
        ("learned the violin", "she played in the school concert", "two years"),
        ("organised a beach clean-up", "volunteers filled forty bags with rubbish", "one Saturday morning"),
        ("kept a weather diary", "he spotted a pattern in the autumn rainfall", "six months"),
        ("painted a mural on the community centre wall", "the youth group proudly unveiled it in June", "a fortnight"),
    )
    for i, name in enumerate(names[:10]):
        activity, outcome, duration = activities[i % len(activities)]
        add("summary", f'Summarize this passage in one sentence: "{name} {activity} over {duration}. By the end, {outcome}."', "summarize-one")
        add("summary", f'Summarize this passage in two sentences: "{name} {activity} over {duration}. By the end, {outcome}."', "summarize-two")
    pairs = (
        ("Regular hand washing with soap reduces the spread of infections in schools.", "Health workers recommend washing hands before meals and after playing outside."),
        ("The town library will open a new reading room in April.", "The room will seat forty readers and stay open until eight in the evening."),
        ("Bees pollinate flowers as they collect nectar.", "Without bees, many fruit trees and crops would produce far fewer seeds."),
        ("The river path floods whenever heavy rain lasts for more than a day.", "Council crews have installed a new drain to carry water away faster."),
        ("Ana practised the piano for twenty minutes every morning.", "By the spring concert she could play the whole piece from memory."),
        ("The bakery uses leftover bread to make a popular pudding.", "Customers say the pudding tastes fresh and sweet for two days."),
        ("Young owls leave the nest before they can fly well.", "Their parents still bring them food until their wings are strong."),
        ("The school garden club planted beans in long rows.", "By July the class had harvested enough beans for a harvest lunch."),
        ("A good map shows roads, rivers and landmarks clearly.", "Walkers use maps to plan safe routes before a long hike."),
        ("The ferry crosses the bay twice each morning.", "On windy days the crossing takes longer and passengers hold tight."),
        ("Maya recorded bird songs on her phone each dawn.", "She later matched the recordings to pictures in her field guide."),
        ("The museum now offers free entry on the first Sunday monthly.", "Families say the quieter galleries make visits more relaxing."),
    )
    for first, second in pairs:
        add("summary", f'Condense this paragraph in one sentence: "{first} {second}"', "condense")
        add("summary", f'Summarize this paragraph in one sentence: "{first} {second}"', "condense")

    return tasks


def select_prompts(
    tasks: Sequence[Mapping[str, Any]], num_prompts: int, offset: int = 0
) -> List[Dict[str, Any]]:
    """Select ``num_prompts`` tasks deterministically, round-robin by domain.

    Within a domain prompts are ordered by their text; domains are visited in
    :data:`DOMAINS` order first, then any extra domains alphabetically. This
    keeps small batches domain-balanced instead of hash-order accidents.
    ``offset`` skips that many leading selections from the full round-robin
    order, so a second run can generate the *remaining* prompts (WP70)
    without duplicating an earlier batch.
    """
    if isinstance(num_prompts, bool) or not isinstance(num_prompts, int) or num_prompts < 1:
        raise ValueError("num-prompts must be a positive integer")
    if isinstance(offset, bool) or not isinstance(offset, int) or offset < 0:
        raise ValueError("prompt-offset must be a non-negative integer")
    if num_prompts > HARD_NUM_PROMPTS_CAP:
        raise ValueError(
            f"num-prompts must be at most {HARD_NUM_PROMPTS_CAP} for bounded CPU generation"
        )
    if offset + num_prompts > len(tasks):
        raise ValueError(
            f"offset {offset} + num-prompts {num_prompts} exceeds the {len(tasks)} available prompts; "
            "pass --prompts-file with more prompts or lower --num-prompts/--prompt-offset"
        )
    by_domain: Dict[str, List[Dict[str, Any]]] = {}
    for task in tasks:
        domain = str(task.get("domain") or "general").strip() or "general"
        by_domain.setdefault(domain, []).append(dict(task))
    for group in by_domain.values():
        group.sort(key=lambda task: str(task.get("prompt") or ""))
    order = [name for name in DOMAINS if name in by_domain]
    order += sorted(name for name in by_domain if name not in DOMAINS)
    full_order: List[Dict[str, Any]] = []
    cursor = {name: 0 for name in order}
    while True:
        progressed = False
        for name in order:
            index = cursor[name]
            if index < len(by_domain[name]):
                full_order.append(by_domain[name][index])
                cursor[name] += 1
                progressed = True
        if not progressed:
            break
    return full_order[int(offset) : int(offset) + int(num_prompts)]


def load_prompts_file(path: str | Path) -> List[Dict[str, Any]]:
    """Load extra prompt tasks from a JSONL file.

    Each non-blank line is either a prompt string or an object with a
    ``prompt`` field. Minimal objects are completed with provenance defaults
    (``domain``/``source_uri``/``source_license``/``split``/``rights_status``);
    full task objects keep their declared fields, so a sealed/test task in the
    file is still refused downstream by :func:`build_prompt_pool`.
    """
    source = Path(path)
    if not source.is_file():
        raise ValueError(f"prompts file not found: {source}")
    tasks: List[Dict[str, Any]] = []
    for line_number, line in enumerate(source.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        try:
            item = json.loads(line)
        except json.JSONDecodeError as exc:
            raise ValueError(f"{source}:{line_number} is not valid JSON: {exc}") from exc
        if isinstance(item, str):
            item = {"prompt": item}
        if not isinstance(item, Mapping):
            raise ValueError(f"{source}:{line_number} must be a string or an object with a 'prompt'")
        task = dict(item)
        prompt = task.get("prompt")
        if not isinstance(prompt, str) or not prompt.strip():
            raise ValueError(f"{source}:{line_number} is missing a non-empty 'prompt'")
        task.setdefault("domain", "general")
        task.setdefault("source_uri", f"prompts-file:{source.name}")
        task.setdefault("source_license", "operator-supplied prompts file")
        task.setdefault("split", "train")
        task.setdefault("sealed", False)
        task.setdefault("rights_status", "approved")
        task.setdefault("tags", [])
        tasks.append(task)
    return tasks


def build_pool(
    num_prompts: int,
    extra_tasks: Iterable[Mapping[str, Any]] = (),
    prompt_set: str = "seed",
    prompt_offset: int = 0,
) -> PromptPool:
    """Build the selected, deduplicated, sealed-free prompt pool for a run.

    ``prompt_set="seed"`` keeps the original 120-prompt pool (default, so
    historical runs stay reproducible); ``"expanded"`` (WP62) adds the
    templated :func:`expanded_prompt_tasks` on top of the seed pool.
    ``prompt_offset`` skips leading selections (WP70 remaining-prompts runs).
    """
    if prompt_set not in PROMPT_SETS:
        raise ValueError(f"unknown prompt set {prompt_set!r}; expected one of {PROMPT_SETS}")
    candidates = seed_prompt_tasks()
    if prompt_set == "expanded":
        candidates += expanded_prompt_tasks()
    candidates += [dict(task) for task in extra_tasks]
    return build_prompt_pool(select_prompts(candidates, num_prompts, offset=prompt_offset))


def resolve_teacher(teacher_id: str, confirm_ref: str) -> TeacherEntry:
    """Resolve a catalog-pinned, CPU-feasible teacher for one generation run.

    Refuses (``ValueError``/``KeyError``) when the review reference is missing,
    the teacher is absent or unpinned in the catalog, or its hardware class is
    not CPU-feasible. This never mutates the catalog: ``license_verified``
    stays ``False`` until a human records a review there; ``confirm_ref`` is a
    per-run confirmation recorded in every record.
    """
    if not isinstance(confirm_ref, str) or not confirm_ref.strip():
        raise ValueError(
            "--i-confirm-review <REF> is required: pass the reference of your recorded "
            "human license review for this teacher before any generation"
        )
    entry = get_teacher(teacher_id)
    if not entry.revision:
        raise ValueError(f"teacher {teacher_id!r} has no pinned catalog revision; refusing to generate")
    if not str(entry.hardware_class).startswith("cpu-feasible"):
        raise ValueError(
            f"teacher {teacher_id!r} hardware_class={entry.hardware_class!r} is not "
            "CPU-feasible for bounded free-runner generation; refusing to load it here "
            "(use Qwen/Qwen3-0.6B or Qwen/Qwen3-1.7B)"
        )
    return entry


def _normalized(text: str) -> str:
    return " ".join(text.casefold().split())


def is_echo(prompt: str, output: str) -> bool:
    """True when the teacher merely echoed the prompt back."""
    return bool(output.strip()) and _normalized(output) == _normalized(prompt)


def evaluate_output(
    prompt: str, output: str, output_filter: DeterministicFilter
) -> FilterResult:
    """Apply the echo filter, then the shared deterministic filters.

    Echoes are rejected before ``DeterministicFilter.evaluate`` so they never
    enter its duplicate state. All other decisions (empty, too short,
    corrupted, refusal, repetition, duplicates, contamination) come from the
    existing :class:`DeterministicFilter`.
    """
    if is_echo(prompt, output):
        return FilterResult(decision="rejected", reasons=(REASON_ECHO,))
    return output_filter.evaluate(output)


def run_generation(
    pool: PromptPool,
    generator: Any,
    *,
    entry: TeacherEntry,
    license_review_ref: str,
    generation_params: Mapping[str, Any],
    created_utc: str,
    output_filter: Optional[DeterministicFilter] = None,
) -> List[Dict[str, Any]]:
    """Generate one validated provenance record per prompt in ``pool``.

    ``generator`` is any object with ``generate(prompt, params) -> str``
    (the :class:`TeacherGenerator` protocol); tests inject a mock. Every
    record is validated before it is returned.
    """
    if not isinstance(entry.revision, str) or not entry.revision:
        raise ValueError(f"teacher {entry.model_id!r} has no pinned revision")
    params = normalize_generation_params(generation_params)
    active_filter = output_filter or DeterministicFilter()
    records: List[Dict[str, Any]] = []
    for prompt_entry in pool:
        output = generator.generate(prompt_entry.prompt, params)
        if not isinstance(output, str):
            raise TypeError(
                f"generator returned {type(output).__name__} for prompt "
                f"{prompt_entry.prompt_id}, expected text"
            )
        result = evaluate_output(prompt_entry.prompt, output, active_filter)
        record = build_generation_record(
            teacher_model_id=entry.model_id,
            teacher_revision=entry.revision,
            prompt_entry=prompt_entry,
            generation_params=params,
            output=output,
            created_utc=created_utc,
            license_review_ref=license_review_ref,
            filter_result=result,
        )
        problems = validate_generation_record(record)
        if problems:
            raise ValueError(f"invalid generation record for {prompt_entry.prompt_id}: " + "; ".join(problems))
        records.append(record)
    return records


class CpuTeacherGenerator:
    """Load a pinned teacher snapshot on CPU and generate chat completions.

    Construction downloads the pinned snapshot into the Hub cache (free egress
    on the CI runner; ``cache_dir``/``HF_HOME`` should point at runner temp,
    never the checkout), then loads it with ``local_files_only=True`` and
    remote code disabled. Nothing here writes weights into the repository.
    """

    def __init__(
        self,
        model_id: str,
        revision: str,
        *,
        cache_dir: Optional[str | Path] = None,
    ) -> None:
        import re

        if not isinstance(revision, str) or not re.fullmatch(r"[0-9a-f]{40}", revision):
            raise ValueError("revision must be the pinned full 40-character catalog commit sha")
        from huggingface_hub import snapshot_download

        snapshot = snapshot_download(
            repo_id=model_id,
            revision=revision,
            cache_dir=str(cache_dir) if cache_dir else None,
            local_files_only=False,
        )
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self._torch = torch
        self.model_id = model_id
        self.revision = revision
        self.snapshot_path = str(snapshot)
        self._tokenizer = AutoTokenizer.from_pretrained(
            self.snapshot_path, trust_remote_code=False, local_files_only=True
        )
        self._model = AutoModelForCausalLM.from_pretrained(
            self.snapshot_path,
            trust_remote_code=False,
            local_files_only=True,
            torch_dtype=torch.float32,
        )
        self._model.eval()

    def generate(self, prompt: str, params: Mapping[str, Any]) -> str:
        normalized = normalize_generation_params(params)
        max_new_tokens = int(normalized.get("max_new_tokens", DEFAULT_MAX_NEW_TOKENS))
        temperature = float(normalized.get("temperature", 0.0))
        seed = normalized.get("seed")
        torch = self._torch
        if getattr(self._tokenizer, "chat_template", None):
            # Disable Qwen3 thinking mode for SFT data: thinking blocks burn
            # the token budget and mostly truncate before the final answer.
            # The template accepts enable_thinking=False (documented kwargs).
            try:
                text = self._tokenizer.apply_chat_template(
                    [{"role": "user", "content": prompt}],
                    tokenize=False,
                    add_generation_prompt=True,
                    enable_thinking=False,
                )
            except TypeError:
                text = self._tokenizer.apply_chat_template(
                    [{"role": "user", "content": prompt}],
                    tokenize=False,
                    add_generation_prompt=True,
                )
                if "<think>" in text:
                    text = text.replace("<think>\n\n</think>\n\n", "")
            inputs = self._tokenizer(text, return_tensors="pt", add_special_tokens=False)
        else:
            inputs = self._tokenizer(prompt, return_tensors="pt", add_special_tokens=True)
        generate_kwargs: Dict[str, Any] = {
            "max_new_tokens": max_new_tokens,
            "do_sample": temperature > 0,
            "pad_token_id": self._tokenizer.eos_token_id,
        }
        if temperature > 0:
            generate_kwargs["temperature"] = temperature
        with torch.no_grad():
            if seed is not None:
                torch.manual_seed(int(seed))
            generated = self._model.generate(**inputs, **generate_kwargs)
        new_tokens = generated[0][inputs["input_ids"].shape[1]:]
        return self._tokenizer.decode(new_tokens, skip_special_tokens=True).strip()


def load_cpu_teacher(
    entry: TeacherEntry, *, cache_dir: Optional[str | Path] = None
) -> CpuTeacherGenerator:
    """Construct the real CPU teacher for a resolved catalog entry."""
    if not entry.revision:
        raise ValueError(f"teacher {entry.model_id!r} has no pinned revision")
    return CpuTeacherGenerator(entry.model_id, entry.revision, cache_dir=cache_dir)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Generate teacher SFT demonstrations on CPU (WP52). Dry run by default: "
            "validates everything and writes nothing. The teacher is used during "
            "training-data generation only; the final Soren student is native."
        ),
    )
    parser.add_argument("--teacher", required=True, help="Catalog-pinned CPU-feasible teacher model id")
    parser.add_argument(
        "--i-confirm-review",
        default="",
        help="Reference of your recorded human license review (required, recorded in every record)",
    )
    parser.add_argument("--num-prompts", type=int, default=60, help="Number of prompts to select (bounded)")
    parser.add_argument("--prompt-offset", type=int, default=0, help="Skip this many leading selections (remaining-pool runs)")
    parser.add_argument("--prompts-file", type=Path, default=None, help="Optional extra prompts JSONL")
    parser.add_argument(
        "--prompt-set",
        choices=list(PROMPT_SETS),
        default="seed",
        help="seed = original 120 prompts; expanded = seed + WP62 templated prompts",
    )
    parser.add_argument(
        "--output",
        required=True,
        type=Path,
        help="Demonstrations JSONL path (manifest and records are written alongside it)",
    )
    parser.add_argument("--max-new-tokens", type=int, default=DEFAULT_MAX_NEW_TOKENS)
    parser.add_argument("--temperature", type=float, default=0.0, help="0.0 = greedy (default)")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--cache-dir", type=Path, default=None, help="Hub cache dir (default: HF_HOME)")
    parser.add_argument("--dataset-id", default=None, help="Dataset id recorded in the manifest")
    parser.add_argument(
        "--created-utc",
        default=None,
        help="Fixed RFC3339 UTC timestamp for reproducible records (default: now)",
    )
    parser.add_argument("--execute", action="store_true", help="Generate for real (default: dry run)")
    return parser


def _summarize_pool(pool: PromptPool) -> str:
    counts: Counter[str] = Counter()
    for entry in pool:
        for domain in entry.domain_tags:
            counts[domain] += 1
    return ", ".join(f"{name}={counts[name]}" for name in sorted(counts)) or "none"


def main(argv: Optional[List[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        entry = resolve_teacher(args.teacher, args.i_confirm_review)
        confirm_ref = args.i_confirm_review.strip()
        if (
            isinstance(args.max_new_tokens, bool)
            or not isinstance(args.max_new_tokens, int)
            or not 1 <= args.max_new_tokens <= MAX_NEW_TOKENS_CAP
        ):
            raise ValueError(f"--max-new-tokens must be an integer in [1, {MAX_NEW_TOKENS_CAP}]")
        extra_tasks = load_prompts_file(args.prompts_file) if args.prompts_file else []
        pool = build_pool(args.num_prompts, extra_tasks, prompt_set=args.prompt_set, prompt_offset=args.prompt_offset)
        if len(pool) == 0:
            raise ValueError("prompt pool is empty; nothing to generate")
        params = normalize_generation_params(
            {
                "max_new_tokens": args.max_new_tokens,
                "temperature": args.temperature,
                "seed": args.seed,
            }
        )
        created_utc = args.created_utc or datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        datetime.strptime(created_utc, "%Y-%m-%dT%H:%M:%SZ")

        print(f"teacher: {entry.model_id} @ {entry.revision}")
        print(f"catalog license_verified: {entry.license_verified} (run confirmation does not change the catalog)")
        print(f"license review ref (recorded in every record): {confirm_ref}")
        print(f"hardware_class: {entry.hardware_class}")
        print(f"prompts: {len(pool)} selected from prompt_set={args.prompt_set} (domains: {_summarize_pool(pool)})")
        print(f"generation params: {json.dumps(params, sort_keys=True)}")
        print(f"created_utc: {created_utc}")
        print(f"output: {args.output}")

        if not args.execute:
            print("mode: dry-run - plan only, no model loaded, no files written; pass --execute to generate")
            return 0

        generator = load_cpu_teacher(entry, cache_dir=args.cache_dir)
        records = run_generation(
            pool,
            generator,
            entry=entry,
            license_review_ref=confirm_ref,
            generation_params=params,
            created_utc=created_utc,
        )
        dataset_id = args.dataset_id or "soren-teacher-sft-" + entry.model_id.replace("/", "-").lower()
        summary = write_distillation_artifacts(
            args.output.parent,
            prompt_pool=pool,
            records=records,
            teacher_model_id=entry.model_id,
            teacher_revision=entry.revision,
            license_review_ref=confirm_ref,
            dataset_id=dataset_id,
        )
        demonstrations = args.output.parent / "demonstrations.jsonl"
        if demonstrations.resolve() != args.output.resolve():
            args.output.parent.mkdir(parents=True, exist_ok=True)
            args.output.write_bytes(demonstrations.read_bytes())
        print(
            "result: "
            f"kept={summary['kept']} rejected={summary['rejected']} "
            f"reasons={json.dumps(summary['rejection_reasons'], sort_keys=True)}"
        )
        print(f"demonstrations sha256: {summary['demonstrations_sha256']}")
        print(f"dataset manifest sha256: {summary['dataset_manifest_sha256']}")
        print(f"manifest: {summary['paths']['dataset_manifest']}")
        return 0
    except (ValueError, KeyError, TypeError, OSError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())


__all__ = [
    "DOMAINS",
    "MAX_NEW_TOKENS_CAP",
    "REASON_ECHO",
    "SEED_PROMPTS",
    "CpuTeacherGenerator",
    "build_parser",
    "build_pool",
    "evaluate_output",
    "is_echo",
    "load_cpu_teacher",
    "load_prompts_file",
    "main",
    "resolve_teacher",
    "run_generation",
    "seed_prompt_tasks",
    "select_prompts",
]
