from backend.model import MODEL_PATH, train_and_save


if __name__ == "__main__":
    metadata = train_and_save()
    print(f"Saved trained models to {MODEL_PATH}")
    print(f"Dataset rows used: {metadata['dataset_rows_used']}; train: {metadata['train_rows']}; test: {metadata['test_rows']}")
    for name, values in metadata["metrics"].items():
        print(f"{name}: accuracy={values['accuracy']:.4f} precision={values['precision']:.4f} "
              f"recall={values['recall']:.4f} f1={values['f1']:.4f} ROC-AUC={values['roc_auc']:.4f}")
