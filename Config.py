# -*- coding: utf-8 -*-
import os
import torch
import time
import ml_collections

## PARAMETERS OF THE MODEL
save_model = True
# resume_training = 'D:/Labs/LViT/Covid19/ReferSAM/Test_session_10.08_15h24/models/best_model-ReferSAM.pth.tar'
resume_training = None
tensorboard = True
os.environ["CUDA_VISIBLE_DEVICES"] = "0"
use_cuda = torch.cuda.is_available()
seed = 3407
os.environ['PYTHONHASHSEED'] = str(seed)

cosineLR = True  # Use cosineLR or not
n_channels = 3
n_labels = 1  # MoNuSeg & Covid19
epochs = 300  #2000
img_size = 256  #224
print_frequency = 10
save_frequency = 5000
vis_frequency = 10
early_stopping_patience = 50

pretrain = False
# task_name = 'MoNuSeg'
# task_name = 'Covid19'
# task_name = 'MosMedDataPlus'
task_name = 'AbdomenMRI'
learning_rate = 5e-5  # MoNuSeg: 1e-3, Covid19: 3e-4
batch_size = 8  # For LViT-T, 2 is better than 4

# Prototype memory bank. AbdomenMRI uses class-wise organ positive memory;
# Covid19 uses one lesion positive memory and one background negative memory.
use_prototype_memory_bank = True
prototype_memory_bank_tasks = ['AbdomenMRI', 'Covid19']
prototype_num_classes = 1 if task_name == 'Covid19' else 13
prototype_per_class = 10
prototype_negative_per_class = 10
prototype_feature_dim = 1024
prototype_momentum = 0.99
prototype_warm_start = True
# Negative prototype selection for memory prompt initialization:
# - 'all': use every prototype from all non-target classes, e.g. 12 * 10 = 120.
# - 'centroid': use one averaged prototype for each non-target class, e.g. 12.
# - 'hard': use only top hard negatives selected by current positive memory.
# - 'balanced_hard': use class centroids plus hard negatives, e.g. 12 + 12 = 24.
# - 'centroid_hard': alias of 'balanced_hard'.
# - 'negative_memory': use class-wise negative memory, intended for single-class Covid19.
prototype_negative_strategy = 'negative_memory' if task_name == 'Covid19' else 'balanced_hard'
prototype_negative_hard_count = 12
prototype_negative_per_pos_topk = 1
prototype_negative_mean_topk = 2

# Prototypes used by the Semantic Guidance loss:
# - 'pkl': original per-sample pos/neg prototypes from Train_features.pkl
# - 'memory': class-wise pos/neg prototypes from the memory bank
# - 'hybrid': concatenate pkl and memory prototypes for both pos and neg
semantic_guidance_source = 'hybrid'

# Optional dataset loader for multi-granularity text pairs.
# When False, train_model.py uses Load_Dataset.py.
# When True, it uses Load_Dataset_multigranularity.py and still keeps
# the backward-compatible text/l_mask branch for the current training loop.
use_multigranularity_dataset = False
# Multi-granularity text pair selection:
# - 'random_distinct': randomly pick two different texts from all granularity options.
# - 'coarse_fine': AbdomenMRI uses base-vs-combined texts; Covid19 uses coarse/mid-vs-fine texts.
# - 'fixed': first option as text_a, last option as text_b.
multigranularity_pair_strategy = 'random_distinct'
# Used only when use_multigranularity_dataset=True during training.
multigranularity_consistency_weight = 0.1

# Used to infer zero-based class ids from AbdomenMRI file names or text.
# Adjust this list if your dataset uses a different 13-organ definition.
prototype_class_names = [
    'spleen',
    'right_kidney',
    'left_kidney',
    'gallbladder',
    'esophagus',
    'liver',
    'stomach',
    'aorta',
    'inferior_vena_cava',
    'duodenum',
    'pancreas',
    'right_adrenal_gland',
    'left_adrenal_gland',
]

model_name = 'ReferdinoSAM'
# model_name = 'ReferSAM'
# model_name = 'UNet'
# model_name = 'LViT'
# model_name = 'LViT_pretrain'

train_dataset = './datasets/' + task_name + '/Train_Folder/'
val_dataset = './datasets/' + task_name + '/Val_Folder/'
test_dataset = './datasets/' + task_name + '/Test_Folder/'
task_dataset = './datasets/' + task_name + '/Train_Folder/'
session_name = 'Test_session' + '_' + time.strftime('%m.%d_%Hh%M')
save_path = '/hy-tmp/' + task_name + '/' + model_name + '/' + session_name + '/'
model_path = save_path + 'models/'
tensorboard_folder = save_path + 'tensorboard_logs/'
logger_path = save_path + session_name + ".log"
visualize_path = save_path + 'visualize_val/'


##########################################################################
# CTrans configs
##########################################################################
def get_CTranS_config():
    config = ml_collections.ConfigDict()
    config.transformer = ml_collections.ConfigDict()
    config.KV_size = 960  # KV_size = Q1 + Q2 + Q3 + Q4
    config.transformer.num_heads = 4
    config.transformer.num_layers = 4
    config.expand_ratio = 4  # MLP channel dimension expand ratio
    config.transformer.embeddings_dropout_rate = 0.1
    config.transformer.attention_dropout_rate = 0.1
    config.transformer.dropout_rate = 0
    config.patch_sizes = [16, 8, 4, 2]
    config.base_channel = 64  # base channel of U-Net
    config.n_classes = 1
    return config


# used in testing phase, copy the session name in training phase
test_session = "Test_session_10.12_23h42_sammed_256"  # dice=79.98, IoU=66.83
