from transformers import pipeline


def load_model(*args):
    return pipeline(*args)
