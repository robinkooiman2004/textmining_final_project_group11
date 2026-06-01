import os
import sklearn_crfsuite
from seqeval.metrics import classification_report, precision_score, recall_score, f1_score
from data_utils import load_ner_tsv, save_predictions
from features import sent2features


def collect_error_examples(sentences, gold_labels, predicted_labels, max_examples=10):

    error_examples = []

    for tokens, golds, preds in zip(sentences, gold_labels, predicted_labels):
        if golds != preds:
            mistakes = []
            for token, gold, pred in zip(tokens, golds, preds):
                if gold != pred:
                    mistakes.append({"token": token,"gold": gold,"prediction": pred})
            error_examples.append({"sentence": " ".join(tokens),"mistakes": mistakes})
        if len(error_examples) >= max_examples:
            break
    return error_examples


def main():
    os.makedirs("Results", exist_ok=True)

    # Load training and test data
    train_sentences, train_labels = load_ner_tsv("Data/conll2003_train.tsv")
    test_sentences, test_labels = load_ner_tsv("Data/NER-test.tsv")
    print("Training sentences:", len(train_sentences))
    print("Test sentences:", len(test_sentences))

    # Convert words to CRF features
    X_train = [sent2features(sentence) for sentence in train_sentences]
    y_train = train_labels
    X_test = [sent2features(sentence) for sentence in test_sentences]
    y_test = test_labels

    # Train CRF
    crf = sklearn_crfsuite.CRF(algorithm="lbfgs",c1=0.1,c2=0.1,max_iterations=100,all_possible_transitions=True)

    print("\nTraining CRF...")
    crf.fit(X_train, y_train)

    # Predict
    print("Predicting...")
    y_pred = crf.predict(X_test)

    # Evaluate CRF
    print("\nCRF model:")
    print(classification_report(y_test, y_pred, zero_division=0))

    print("Precision:", precision_score(y_test, y_pred, zero_division=0))
    print("Recall:", recall_score(y_test, y_pred, zero_division=0))
    print("F1:", f1_score(y_test, y_pred, zero_division=0))

    # Error analysis
    error_examples = collect_error_examples(test_sentences, y_test, y_pred)

    print("\nCRF error analysis examples:")
    for example in error_examples:
        print("\nSentence:", example["sentence"])
        print("Mistakes:")
        for mistake in example["mistakes"]:
            print(f"{mistake['token']:20}"f"gold={mistake['gold']:8}"f"pred={mistake['prediction']:8}")

    # Save predictions
    save_predictions(test_sentences,y_test,y_pred,"Results/crf_ner_predictions.csv")


if __name__ == "__main__":
    main()