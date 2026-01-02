"""
Train selected model/augmentation combinations per dataset.

Each dataset entry can specify its own model list and augmentation flags so you don't
run every combination everywhere.
"""

import argparse
from train_dataset import main, DEFAULT_TRAIN_DATASET, DEFAULT_VALIDATION_DATASET


def run_all_experiments():
    """Run selected training combinations sequentially per dataset."""
    # Configure per-dataset runs here. Each entry can limit which models and aug flags to run.
    datasets = [
        {
            'name': 'test2',
            'train': "datasets_train/final/full_light_move_reclassified",
            'val': "datasets_test/final_test/full_light_test_reclassified",
            'models': ['shufflenet'], 
            'augmentations': [True],            
        },
        {
            'name': 'test2',
            'train': "datasets_train/final/full_light_move_reclassified_corrected",
            'val': "datasets_test/final_test/full_light_test_reclassified",
            'models': ['shufflenet'], 
            'augmentations': [True],            
        },
    ]

    total_runs = sum(len(d['models']) * len(d['augmentations']) for d in datasets)
    run_count = 0

    for dataset_idx, dataset in enumerate(datasets, 1):
        models = dataset.get('models', [])
        augmentations = dataset.get('augmentations', [])
        for model in models:
            for use_aug in augmentations:
                run_count += 1

                aug_str = "WITH augmentation" if use_aug else "WITHOUT augmentation"
                print(f"\n{'='*80}")
                print(f"RUN {run_count}/{total_runs}")
                print(f"Dataset {dataset_idx}: {dataset['name']}")
                print(f"Model: {model.upper()}")
                print(f"Augmentation: {aug_str}")
                print(f"{'='*80}\n")

                hp_override = {
                    'model_type': model,
                    'use_augmentation': use_aug,
                }

                try:
                    main(
                        hp_override=hp_override,
                        train_dataset_path=dataset['train'],
                        val_dataset_path=dataset['val']
                    )
                    print(f"\n✓ Run {run_count}/{total_runs} completed successfully\n")
                except Exception as e:
                    print(f"\n✗ Run {run_count}/{total_runs} FAILED with error:")
                    print(f"  {type(e).__name__}: {e}\n")
                    # Continue to next run instead of stopping
                    continue

    print("\n" + "=" * 80)
    print(f"ALL {total_runs} RUNS COMPLETED")
    print("=" * 80)


if __name__ == '__main__':
    
    
    # Windows multiprocessing safety
    try:
        import multiprocessing as mp
        mp.freeze_support()
    except Exception:
        pass
    
    run_all_experiments()


