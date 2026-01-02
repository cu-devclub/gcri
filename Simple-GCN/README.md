## Code Structure

The codebase is organized into two main components:

### 1. Single-Task Model (`src/single_RI/`)
- `model.py`: Implements the single-task Simple-GCN model for predicting single retention index
- `datamodule.py,data_module_kfold_single`: Handles data loading and preprocessing
- `main_kfold_single.py`: Contains utility functions for model loading and prediction
- `kfold_utils.py`: Implements the utilities needed for K-folds



### 2. Multi-Task Model (`src/multi_RI/`)
- `model.py`: Implements the multi-task Simple-GCN model for predicting multiple retention indices
- `datamodule.py,datamodule_kfold.py`: Handles multi-task data loading and preprocessing
- `main_kfold.py`: Contains utility functions for multi-task model operations
- `kfold_utils.py`: Implements the utilities needed for K-folds

## Requirements
See `requirements.txt` for the required Python packages and their versions. 