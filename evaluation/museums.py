import features
import fetch


def shards(numbers, each):
    for n in numbers:
        path = f"data/art/{n:05d}.tar"
        try:
            for k, (data, meta) in enumerate(fetch.tar_samples(fetch.TESSERA, path)):
                yield data, f"{path} {meta.get('source')}"
                if k + 1 >= each:
                    break
        except Exception as e:
            print(path, repr(e)[:120], flush=True)


ALL = {
    "h-museum-a": (0, 750, lambda: shards(range(8, 168, 32), 160)),
    "h-museum-b": (0, 750, lambda: shards(range(24, 184, 32), 160)),
}


def named(key, source):
    return lambda: ((data, key) for data in source())


for key, (label, source) in features.TRAIN.items():
    ALL[f"{key}-v1"] = (label, 400, named(key, source))


def game_art():
    import re

    import digital_art

    digital_art.PER_AUTHOR, digital_art.SUBJECT = 60, re.compile(".")
    for data, row in digital_art.images(digital_art.part("train"), 1500):
        yield data, row["author"]


ALL["h-opengameart"] = (0, 1500, game_art)
