## Code Structure

The codebase is organized into two main components:

### 1. Single-Task Model (`src/single_task/`)
- `model.py`: Implements the single-task PAGTN model using PyTorch Lightning
- `datamodule.py`: Handles data loading and preprocessing
- `main.py`: Contains utility functions for model loading and prediction
- `splits_single_task.py`: Generates the json file for K-folds for single-tasks


### 2. Multi-Task Model (`src/multi_task/`)
- `model.py`: Implements the multi-task PAGTN model for predicting multiple retention indices
- `datamodule.py`: Handles multi-task data loading and preprocessing
- `main.py`: Contains utility functions for multi-task model operations
- `final_train_90_10.py`: Retrain the model using 90/10 splits for the purpose of evaluation on new datasets
- `predict_val_from_trained_model.py`: Outputs the prediction results of vals sets as csv file
- `predict_ext_from_trained_model.py`: Outputs the prediction results of external data as csv file
- `analyze_group_metrics_with_R2.py`: Outputs the evaluation metrics for chemical groups
- `splits.py`: Generates the json file for K-folds for multi-tasks

## Data Structure

The data is organized into several categories based on polarity and retention index type:

### Main Categories
- **NP**: Non-Polar compounds
- **P**: Polar compounds

### Retention Index Types
- **KV**: Kovats retention index
- **VAN**: Van den Dool and Kratz retention index

### Data Directories
- `NP-KV/`: Contains featurized SMILES for non-polar compounds with Kovats retention indices
- `NP-VAN/`: Contains featurized SMILES for non-polar compounds with Van den Dool retention indices
- `P-KV/`: Contains featurized SMILES for polar compounds with Kovats retention indices
- `P-VAN/`: Contains featurized SMILES for polar compounds with Van den Dool retention indices
- `Multi/`: Contains multi-task model data

### File Naming Convention
The `.pt` files in each directory correspond to the row indices in their respective CSV files. For example:
- `NP-KV/0.pt` contains the featurized SMILES corresponding to the first row (index 0) in `NP-KV-ISO-G-C-P-TRAIN.csv`
- `P-VAN/42.pt` contains the featurized SMILES corresponding to the 43rd row (index 42) in `P-VAN-RAMP-G-C-P-TRAIN.csv`

### .pt File Structure
The `.pt` files contain PyTorch-serialized dictionaries with the following structure:

#### Single-Task Files (NP-KV, NP-VAN, P-KV, P-VAN directories)
```python
{
    "graph": dgl.DGLGraph,  # Molecular graph with node and edge features
    "ri": float,           # Retention index value
    "stratify_group": str  # Compound group (e.g. 'unbrch_alkane')
}
```

#### Multi-Task Files (Multi directory)
```python
{
    "graph": dgl.DGLGraph,  # Molecular graph with node and edge features
    "labels": torch.Tensor, # Shape [4] containing [NP-KV_value, P-KV_value, NP-VAN_value, P-VAN_value]
    "masks": torch.Tensor,  # Shape [4] containing binary masks [NP-KV, P-KV, NP-VAN, P-VAN]
    "smiles": str,         # SMILES string representation
    "stratify_group": str  # Compound group (e.g. 'unbrch_alkane')
}
```

To load a `.pt` file:
```python
import torch

# Load single-task data
data = torch.load("path/to/single_task.pt")
graph = data["graph"]
ri_value = data["ri"]
group = data["stratify_group"]

# Load multi-task data
data = torch.load("path/to/multi_task.pt")
graph = data["graph"]
labels = data["labels"]  # [NP-KV_value, P-KV_value, NP-VAN_value, P-VAN_value]
masks = data["masks"]    # [NP-KV, P-KV, NP-VAN, P-VAN]
smiles = data["smiles"]
group = data["stratify_group"]
```

### Training Data Files
- `NP-KV-ISO-G-C-P-TRAIN.csv`: Non-polar compounds with Kovats retention indices
- `NP-VAN-RAMP-G-C-P-TRAIN.csv`: Non-polar compounds with Van den Dool retention indices
- `P-KV-ISO-G-C-P-TRAIN.csv`: Polar compounds with Kovats retention indices
- `P-VAN-RAMP-G-C-P-TRAIN.csv`: Polar compounds with Van den Dool retention indices
- `ALL-KVVAN-ISORAMP-G-C-P-TRAIN.csv`: Combined dataset for multi-task learning
- `ExternalDataGroupIncluded.csv, ExternalDataUniqueSmiles.csv, SimilarCompoundsListUnique.csv`: External datasets

## Implementation Details

### PyTorch Lightning Integration
- The model is implemented as a PyTorch Lightning module for efficient training and inference

### Data Processing
- Uses DGL-LifeSci's molecular graph featurization
- Supports both on-the-fly featurization and pre-featurized data loading
- Implements custom data modules for single and multi-task scenarios
- Includes data stratification for balanced training/validation splits

## Usage
1. The `.pt` files contain the featurized SMILES representations used for model training and analysis
2. Each `.pt` file corresponds to a specific compound in the training data
3. The file names (0.pt, 1.pt, etc.) match the row indices in the corresponding CSV files

## Requirements
See `requirements.txt` for the required Python packages and their versions. 