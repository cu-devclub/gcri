#hparam.py

import os

class Hyperparameters:
    check_mode = False
    
    task_weights = [3.25, 10.5, 1, 10.5] # [w_NP-KV, w_P-KV, w_NP-VAN, w_P-VAN] 
    max_epoch = 500
    min_epoch = 350
    batch_size = 64
    num_workers = 8
    val_size = 0.1
    random_state = 42
    patience = 10
    hidden_channels = [1024, 1024, 1024, 2048, 2048, 2048]
    learning_rate = 0.001
    weight_decay = 0.001 
    lr_patience = 200
    lr_factor = 0.8
    dropout = 0.1