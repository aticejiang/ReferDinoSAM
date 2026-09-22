# -*- coding: utf-8 -*-
import torch.optim
import torch.nn as nn
import time
from tensorboardX import SummaryWriter
import os
import numpy as np
import random
from torch.backends import cudnn
import Config as config
if getattr(config, 'use_multigranularity_dataset', False):
    from Load_Dataset_multigranularity import RandomGenerator, ValGenerator, ImageToImage2D
else:
    from Load_Dataset import RandomGenerator, ValGenerator, ImageToImage2D # LV2D
from nets.LViT import LViT
from nets.UNet import UNet
from nets.Referdino_SAM_Trainer_new import ReferdinoSAM_builder
from nets.ReferSAM_Trainer import ReferSAM_builder
from torch.utils.data import DataLoader
import logging
from Train_one_epoch import train_one_epoch, print_summary
from torchvision import transforms
from utils import CosineAnnealingWarmRestarts, WeightedDiceBCE, WeightedDiceCE, read_text, read_text_mix, read_text_LV, save_on_batch
from utils import read_text_covid_multigranularity
from utils import read_n_features, WeightedDiceBCESim_coarse
from prototype_memory_bank import PositivePrototypeMemoryBank
from thop import profile
from transformers import AutoTokenizer, AutoModel
from dinov3.hub.dinotxt import dinov3_vitl16_dinotxt_tet1280d20h24l
from dinov3.eval.text.tokenizer import get_tokenizer
import timm
import timm.scheduler

def logger_config(log_path):
    loggerr = logging.getLogger()
    loggerr.setLevel(level=logging.INFO)
    handler = logging.FileHandler(log_path, encoding='UTF-8')
    handler.setLevel(logging.INFO)
    formatter = logging.Formatter('%(message)s')
    handler.setFormatter(formatter)
    console = logging.StreamHandler()
    console.setLevel(logging.INFO)
    loggerr.addHandler(handler)
    loggerr.addHandler(console)
    return loggerr


def save_checkpoint(state, save_path):
    '''
        Save the current model.
        If the model is the best model since beginning of the training
        it will be copy
    '''
    logger.info('\t Saving to {}'.format(save_path))
    if not os.path.isdir(save_path):
        os.makedirs(save_path)

    epoch = state['epoch']  # epoch no
    best_model = state['best_model']  # bool
    latest_model = state['latest_model']    # bool
    model = state['model']  # model type

    if best_model:
        filename = save_path + '/' + \
                   'best_model-{}.pth.tar'.format(model)
    elif latest_model:
        filename = save_path + '/' + \
                   'latest_model-{}.pth.tar'.format(model)
    else:
        filename = save_path + '/' + \
                   'model-{}-{:02d}.pth.tar'.format(model, epoch)
    torch.save(state, filename)


def worker_init_fn(worker_id):
    random.seed(config.seed + worker_id)


def warm_start_prototype_memory_bank(prototype_bank, dataset, logger):
    if prototype_bank is None or not getattr(config, 'prototype_warm_start', True):
        return
    if not hasattr(dataset, 'n_features') or not dataset.n_features:
        logger.info('Prototype memory warm-start skipped: dataset has no offline features.')
        return
    if not hasattr(dataset, 'mask_list'):
        logger.info('Prototype memory warm-start skipped: dataset does not expose mask_list.')
        return

    device = prototype_bank.memory.device
    use_negative_memory = getattr(prototype_bank, 'negative_strategy', '') in ['negative_memory', 'neg_memory']
    updated = 0
    negative_updated = 0
    negative_skipped = 0
    skipped = 0
    for mask_filename in dataset.mask_list:
        image_filename = mask_filename.replace('mask_', '')
        feature_entry = dataset._get_feature_entry(image_filename, mask_filename)
        pos_feature_entry = dataset._get_positive_features(feature_entry)
        if pos_feature_entry is None:
            skipped += 1
            continue
        text_value = dataset.rowtext.get(mask_filename, None)
        try:
            class_id = dataset.infer_class_id(mask_filename, image_filename, text_value, feature_entry)
        except ValueError:
            skipped += 1
            continue

        pos_features = torch.as_tensor(pos_feature_entry, dtype=torch.float32, device=device)
        if pos_features.dim() == 2:
            pos_features = pos_features.unsqueeze(0)
        elif pos_features.dim() == 3:
            if pos_features.shape[0] != 1:
                pos_features = pos_features[:1]
        else:
            skipped += 1
            continue

        class_ids = torch.tensor([class_id], dtype=torch.long, device=device)
        prototype_bank.update(pos_features, class_ids)
        if use_negative_memory:
            neg_feature_entry = dataset._get_negative_features(feature_entry)
            if neg_feature_entry is None:
                neg_features = None
            else:
                neg_features = torch.as_tensor(neg_feature_entry, dtype=torch.float32, device=device)
                if neg_features.dim() == 2:
                    neg_features = neg_features.unsqueeze(0)
                elif neg_features.dim() == 3:
                    if neg_features.shape[0] != 1:
                        neg_features = neg_features[:1]
                else:
                    neg_features = None

            if neg_features is not None and neg_features.numel() > 0:
                prototype_bank.update_negatives(neg_features, class_ids)
                negative_updated += 1
            else:
                negative_skipped += 1
        updated += 1

    logger.info(
        'Prototype memory warm-start: {} samples updated, {} skipped, {}/{} slots initialized.'.format(
            updated,
            skipped,
            prototype_bank.initialized_slots(),
            prototype_bank.total_slots(),
        )
    )
    if use_negative_memory:
        logger.info(
            'Negative prototype memory warm-start: {} samples updated, {} skipped, {}/{} slots initialized.'.format(
                negative_updated,
                negative_skipped,
                prototype_bank.negative_initialized_slots(),
                prototype_bank.total_negative_slots(),
            )
        )


##################################################################################
# =================================================================================
#          Main Loop: load model,
# =================================================================================
##################################################################################
def main_loop(batch_size=config.batch_size, model_type='', tensorboard=True):
    text_model_name = 'bert-base-uncased'
    tokenizer = AutoTokenizer.from_pretrained(text_model_name)
    # text_model = AutoModel.from_pretrained(text_model_name)
    # text_model.eval()
    # dinotxt_model, dinotxt_tokenizer = dinov3_vitl16_dinotxt_tet1280d20h24l(
    #     backbone_weights='D:/Labs/dinov3/pretrain_model/dinov3_vitl16_pretrain_lvd1689m-8aa4cbdd.pth')
    bpe_path_or_url: str = "https://dl.fbaipublicfiles.com/dinov3/thirdparty/bpe_simple_vocab_16e6.txt.gz"
    dinotxt_tokenizer = get_tokenizer(bpe_path_or_url=bpe_path_or_url)

    # Load train and val data
    train_tf = transforms.Compose([RandomGenerator(output_size=[config.img_size, config.img_size])])
    val_tf = ValGenerator(output_size=[config.img_size, config.img_size])
    if config.task_name == 'MoNuSeg':
        train_text = read_text(config.train_dataset + 'Train_text.xlsx')
        val_text = read_text(config.val_dataset + 'Val_text.xlsx')
        train_dataset = ImageToImage2D(config.train_dataset, config.task_name, train_text, train_tf,
                                       image_size=config.img_size)
        val_dataset = ImageToImage2D(config.val_dataset, config.task_name, val_text, val_tf, image_size=config.img_size)
    elif config.task_name == 'Covid19':
        # text = read_text(config.task_dataset + 'Train_Val_text.xlsx')
        # train_dataset = ImageToImage2D(config.train_dataset, config.task_name, text, train_tf,
        #                                image_size=config.img_size)
        # val_dataset = ImageToImage2D(config.val_dataset, config.task_name, text, val_tf, image_size=config.img_size)
        covid_dataset_kwargs = dict(image_size=config.img_size)
        if getattr(config, 'use_multigranularity_dataset', False):
            train_text = read_text_covid_multigranularity(config.train_dataset + 'Train_text_multigranularity.xlsx')
            val_multigranularity_text_path = config.val_dataset + 'Val_text_multigranularity.xlsx'
            if os.path.isfile(val_multigranularity_text_path):
                val_text = read_text_covid_multigranularity(val_multigranularity_text_path)
            else:
                val_text = read_text(config.val_dataset + 'Val_text.xlsx')
            covid_dataset_kwargs['pair_strategy'] = getattr(
                config,
                'multigranularity_pair_strategy',
                'random_distinct',
            )
        else:
            train_text = read_text(config.train_dataset + 'Train_text.xlsx')
            val_text = read_text(config.val_dataset + 'Val_text.xlsx')
        train_n_features = read_n_features(config.train_dataset + 'Train_features.pkl')
        val_features_path = config.val_dataset + 'Val_features.pkl'
        val_n_features = read_n_features(val_features_path) if os.path.isfile(val_features_path) else None
        train_dataset = ImageToImage2D(config.train_dataset, config.task_name, train_text, train_n_features, tokenizer, dinotxt_tokenizer, train_tf,
                                       **covid_dataset_kwargs)
        val_dataset = ImageToImage2D(config.val_dataset, config.task_name, val_text, val_n_features, tokenizer, dinotxt_tokenizer, val_tf,
                                     **covid_dataset_kwargs)
    elif config.task_name == 'MosMedDataPlus':
        train_text = read_text(config.train_dataset + 'Train_text.xlsx')
        train_n_features = read_n_features(config.train_dataset + 'Train_features.pkl')
        val_text = read_text(config.val_dataset + 'Val_text.xlsx')
        val_n_features = read_n_features(config.val_dataset + 'Val_features.pkl')
        train_dataset = ImageToImage2D(config.train_dataset, config.task_name, train_text, tokenizer, dinotxt_tokenizer, train_tf,
                                       image_size=config.img_size)
        val_dataset = ImageToImage2D(config.val_dataset, config.task_name, val_text, tokenizer, dinotxt_tokenizer, val_tf, image_size=config.img_size)
    elif config.task_name == 'AbdomenMRI':
        train_text = read_text_mix(config.train_dataset + 'Train_text.xlsx')
        train_n_features = read_n_features(config.train_dataset + 'Train_features.pkl')
        val_text = read_text_mix(config.val_dataset + 'Val_text.xlsx')
        # val_n_features = read_n_features(config.val_dataset + 'Val_features.pkl')
        abdomen_dataset_kwargs = dict(
            image_size=config.img_size,
            class_names=getattr(config, 'prototype_class_names', None),
            sample_prototype_count=getattr(config, 'prototype_per_class', 10),
        )
        if getattr(config, 'use_multigranularity_dataset', False):
            abdomen_dataset_kwargs['pair_strategy'] = getattr(
                config,
                'multigranularity_pair_strategy',
                'random_distinct',
            )
        train_dataset = ImageToImage2D(config.train_dataset, config.task_name, train_text, train_n_features, tokenizer, dinotxt_tokenizer,
                                       train_tf,
                                       **abdomen_dataset_kwargs)
        val_dataset = ImageToImage2D(config.val_dataset, config.task_name, val_text, None, tokenizer, dinotxt_tokenizer, val_tf,
                                     **abdomen_dataset_kwargs)


    train_loader = DataLoader(train_dataset,
                              batch_size=config.batch_size,
                              shuffle=True,
                              worker_init_fn=worker_init_fn,
                              num_workers=8,
                              pin_memory=True)

    val_loader = DataLoader(val_dataset,
                            batch_size=config.batch_size,
                            shuffle=True,
                            worker_init_fn=worker_init_fn,
                            num_workers=8,
                            pin_memory=True)
                             
    lr = config.learning_rate
    logger.info(model_type)

    if model_type == 'LViT':
        config_vit = config.get_CTranS_config()
        logger.info('transformer head num: {}'.format(config_vit.transformer.num_heads))
        logger.info('transformer layers num: {}'.format(config_vit.transformer.num_layers))
        logger.info('transformer expand ratio: {}'.format(config_vit.expand_ratio))
        model = LViT(config_vit, n_channels=config.n_channels, n_classes=config.n_labels)

    elif model_type == 'LViT_pretrain':
        config_vit = config.get_CTranS_config()
        logger.info('transformer head num: {}'.format(config_vit.transformer.num_heads))
        logger.info('transformer layers num: {}'.format(config_vit.transformer.num_layers))
        logger.info('transformer expand ratio: {}'.format(config_vit.expand_ratio))
        model = LViT(config_vit, n_channels=config.n_channels, n_classes=config.n_labels)
        pretrained_UNet_model_path = "MoNuSeg/LViT/Test_session_05.23_10h55/models/best_model-LViT.pth.tar"
        pretrained_UNet = torch.load(pretrained_UNet_model_path, map_location='cuda')
        pretrained_UNet = pretrained_UNet['state_dict']
        model2_dict = model.state_dict()
        state_dict = {k: v for k, v in pretrained_UNet.items() if k in model2_dict.keys()}
        print(state_dict.keys())
        model2_dict.update(state_dict)
        model.load_state_dict(model2_dict)
        logger.info('Load successful!')

    elif model_type == 'UNet':
        model = UNet(n_channels=config.n_channels, n_classes=config.n_labels)

    elif model_type == 'ReferSAM':
        model = ReferSAM_builder()

    elif model_type == 'ReferdinoSAM':
        model = ReferdinoSAM_builder()

    else:
        raise TypeError('Please enter a valid name for the model type')
    # input = torch.randn(2, 3, 256, 256)
    # text = torch.randn(2, 77, 1024)
    # l_mask = torch.randn(2, 77)
    # flops, params = profile(model, inputs=(input, text, l_mask))
    # print('flops:{}'.format(flops))
    # print('params:{}'.format(params))
    model = model.cuda()
    if torch.cuda.device_count() > 1:
        print("Let's use {0} GPUs!".format(torch.cuda.device_count()))
        model = nn.DataParallel(model)
    criterion_val = WeightedDiceBCE(dice_weight=0.5, BCE_weight=0.5)
    criterion = WeightedDiceBCESim_coarse(dice_weight=0.4, BCE_weight=0.4, Sim_weight=0.2)
    prototype_bank = None
    prototype_memory_bank_tasks = getattr(config, 'prototype_memory_bank_tasks', ['AbdomenMRI', 'Covid19'])
    if getattr(config, 'use_prototype_memory_bank', False) and config.task_name in prototype_memory_bank_tasks:
        prototype_bank = PositivePrototypeMemoryBank(
            num_classes=getattr(config, 'prototype_num_classes', 13),
            prototypes_per_class=getattr(config, 'prototype_per_class', 10),
            feature_dim=getattr(config, 'prototype_feature_dim', 1024),
            momentum=getattr(config, 'prototype_momentum', 0.99),
            negative_strategy=getattr(config, 'prototype_negative_strategy', 'balanced_hard'),
            negative_prototypes_per_class=getattr(
                config,
                'prototype_negative_per_class',
                getattr(config, 'prototype_per_class', 10),
            ),
            negative_hard_count=getattr(config, 'prototype_negative_hard_count', 12),
            negative_per_pos_topk=getattr(config, 'prototype_negative_per_pos_topk', 1),
            negative_mean_topk=getattr(config, 'prototype_negative_mean_topk', 2),
        ).cuda()
        warm_start_prototype_memory_bank(prototype_bank, train_dataset, logger)
        logger.info('Using {}'.format(prototype_bank))
    # optimizer = torch.optim.Adam(filter(lambda p: p.requires_grad, model.parameters()), lr=lr)  # Choose optimize
    optimizer = torch.optim.AdamW(filter(lambda p: p.requires_grad, model.parameters()), lr, weight_decay=3e-5, eps=1e-6)  # 1e-8 might cause nans in fp16

    if config.cosineLR is True:
        # lr_scheduler = CosineAnnealingWarmRestarts(optimizer, T_0=10, T_mult=1, eta_min=1e-4)
        lr_scheduler = timm.scheduler.CosineLRScheduler(optimizer=optimizer, t_initial=config.epochs, lr_min=1e-6,
                                                        warmup_t=5, warmup_lr_init=1e-5)
    else:
        lr_scheduler = None
    if tensorboard:
        log_dir = config.tensorboard_folder
        logger.info('log dir: '.format(log_dir))
        if not os.path.isdir(log_dir):
            os.makedirs(log_dir)
        writer = SummaryWriter(log_dir)
    else:
        writer = None

    if config.resume_training:
        if not os.path.isfile(config.resume_training):
            raise FileNotFoundError(f"检查点文件不存在: {config.resume_training}")
        logger.info(f'\t 从 {config.resume_training} 加载检查点')
        checkpoint = torch.load(config.resume_training)
        model.load_state_dict(checkpoint['state_dict'])
        optimizer.load_state_dict(checkpoint['optimizer'])
        lr_scheduler.load_state_dict(checkpoint['lr_scheduler'])
        if prototype_bank is not None and checkpoint.get('prototype_bank') is not None:
            prototype_bank.load_state_dict(checkpoint['prototype_bank'])
            logger.info('\t 加载 prototype memory bank 完成')
        resume_epoch = checkpoint.get('epoch')
        max_dice = checkpoint.get('max_dice')
        best_epoch = checkpoint.get('best_epoch')
        logger.info(f'\t 加载检查点完成')
    else:
        resume_epoch = -1
        max_dice = 0.0
        best_epoch = 1

    for epoch in range(resume_epoch + 1, config.epochs):  # loop over the dataset multiple times
        logger.info('\n========= Epoch [{}/{}] ========='.format(epoch + 1, config.epochs + 1))
        logger.info(config.session_name)
        # train for one epoch
        model.train(True)
        logger.info('Training with batch size : {}'.format(batch_size))
        train_one_epoch(train_loader, model, criterion, optimizer, writer, epoch, lr_scheduler, model_type, logger,
                        prototype_bank=prototype_bank)  # sup

        # evaluate on validation set
        logger.info('Validation')
        with torch.no_grad():
            model.eval()
            val_loss, val_dice = train_one_epoch(val_loader, model, criterion_val,
                                                 optimizer, writer, epoch, lr_scheduler, model_type, logger,
                                                 prototype_bank=prototype_bank)
        # =============================================================
        #       Save best model
        # =============================================================
        if val_dice > max_dice:
            # if epoch + 1 > 5:
            logger.info(
                '\t Saving best model, mean dice increased from: {:.4f} to {:.4f}'.format(max_dice, val_dice))
            max_dice = val_dice
            best_epoch = epoch + 1
            save_checkpoint({'epoch': epoch,
                             'best_model': True,
                             'latest_model': False,
                             'model': model_type,
                             'state_dict': model.state_dict(),
                             'val_loss': val_loss,
                             'val_dice': val_dice,
                             'max_dice': max_dice,
                             'best_epoch': best_epoch,
                             'optimizer': optimizer.state_dict(),
                             'lr_scheduler': lr_scheduler.state_dict(),
                             'prototype_bank': prototype_bank.state_dict() if prototype_bank is not None else None}, config.model_path)
        else:
            logger.info('\t Mean dice:{:.4f} does not increase, '
                        'the best is still: {:.4f} in epoch {}'.format(val_dice, max_dice, best_epoch))
            if epoch % 10 == 0:
                save_checkpoint(
                    {'epoch': epoch, 'best_model': False, 'latest_model': True, 'model': model_type,
                     'state_dict': model.state_dict(), 'val_loss': val_loss, 'val_dice': val_dice, 'max_dice': max_dice, 'best_epoch': best_epoch,
                     'optimizer': optimizer.state_dict(), 'lr_scheduler': lr_scheduler.state_dict(),
                     'prototype_bank': prototype_bank.state_dict() if prototype_bank is not None else None},
                    config.model_path
                )
        early_stopping_count = epoch - best_epoch + 1
        logger.info('\t early_stopping_count: {}/{}'.format(early_stopping_count, config.early_stopping_patience))

        if early_stopping_count > config.early_stopping_patience:
            logger.info('\t early_stopping!')
            break

    return model


if __name__ == '__main__':
    deterministic = True
    if not deterministic:
        cudnn.benchmark = True
        cudnn.deterministic = False
    else:
        cudnn.benchmark = False
        cudnn.deterministic = True
    random.seed(config.seed)
    np.random.seed(config.seed)
    torch.manual_seed(config.seed)
    torch.cuda.manual_seed(config.seed)
    torch.cuda.manual_seed_all(config.seed)
    if not os.path.isdir(config.save_path):
        os.makedirs(config.save_path)

    logger = logger_config(log_path=config.logger_path)
    model = main_loop(model_type=config.model_name, tensorboard=True)
