from datasets import load_dataset, disable_caching

disable_caching()


def load_localstories():
    return [
        "Once upon a time there was a small cat.",
        "The cat loved to play in the garden.",
        "One day it met a friendly dog.",
        "They became best friends.",
        "The dog was very kind and playful.",
        "The cat and dog explored the world together.",
        "They played every day in the sunshine.",
        "At night they slept under the stars.",
        "They were happy and never lonely."
    ]


def load_tinystories():
    ds = load_dataset("roneneldan/TinyStories", split="train[:1%]")
    return [item["text"] for item in ds]
