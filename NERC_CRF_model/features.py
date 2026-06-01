def word2features(sentence, i):

    word = sentence[i]

    features = {
        "bias": 1.0,
        "word.lower": word.lower(),
        "word[-3:]": word[-3:],
        "word[-2:]": word[-2:],
        "word.isupper": word.isupper(),
        "word.istitle": word.istitle(),
        "word.isdigit": word.isdigit(),
    }

    if i > 0:
        previous_word = sentence[i - 1]
        features.update({
            "-1:word.lower": previous_word.lower(),
            "-1:word.istitle": previous_word.istitle(),
            "-1:word.isupper": previous_word.isupper(),
        })
    else:
        features["BOS"] = True

    if i < len(sentence) - 1:
        next_word = sentence[i + 1]
        features.update({
            "+1:word.lower": next_word.lower(),
            "+1:word.istitle": next_word.istitle(),
            "+1:word.isupper": next_word.isupper(),
        })
    else:
        features["EOS"] = True

    return features


def sent2features(sentence):

    return [word2features(sentence, i) for i in range(len(sentence))]