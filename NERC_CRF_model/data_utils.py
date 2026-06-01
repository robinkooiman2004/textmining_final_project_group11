import pandas as pd


def load_ner_tsv(path):

    df = pd.read_csv(path, sep="\t", keep_default_na=False)
    df = df.rename(columns={"sentence id": "sentence_id","token id": "token_id"})
    df["token"] = df["token"].astype(str)
    df["BIO NER tag"] = df["BIO NER tag"].astype(str)

    sentences = []
    labels = []

    for _, sentence_df in df.groupby("sentence_id"):
        sentence_df = sentence_df.sort_values("token_id")
        tokens = sentence_df["token"].tolist()
        tags = sentence_df["BIO NER tag"].tolist()
        sentences.append(tokens)
        labels.append(tags)

    return sentences, labels


def save_predictions(sentences, gold_labels, predicted_labels, output_path):

    rows = []

    for sentence_id, (tokens, golds, preds) in enumerate(zip(sentences, gold_labels, predicted_labels)):
        for token_id, (token, gold, pred) in enumerate(zip(tokens, golds, preds)):
            rows.append({
                "sentence_id": sentence_id,
                "token_id": token_id,
                "token": token,
                "gold": gold,
                "prediction": pred,
                "correct": gold == pred
            })

    df = pd.DataFrame(rows)
    df.to_csv(output_path, index=False)

    print(f"\nSaved predictions to {output_path}")