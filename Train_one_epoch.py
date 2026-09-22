# -*- coding: utf-8 -*-
import torch.optim
import os
import time
import torch.nn.functional as F
from utils import *
import Config as config
import warnings
from torchinfo import summary
from sklearn.metrics.pairwise import cosine_similarity
warnings.filterwarnings("ignore")


def _has_features(features):
    return features is not None and features.numel() > 0


def _concat_available_features(*feature_tensors):
    feature_tensors = [features for features in feature_tensors if _has_features(features)]
    if len(feature_tensors) == 0:
        return None
    if len(feature_tensors) == 1:
        return feature_tensors[0]
    return torch.cat(feature_tensors, dim=1)


def _repeat_batch(features):
    if not _has_features(features):
        return features
    return torch.cat([features, features], dim=0)


def _has_multigranularity_pair(sampled_batch):
    required_keys = ['text_a', 'l_mask_a', 'text_b', 'l_mask_b']
    return (
        getattr(config, 'use_multigranularity_dataset', False)
        and all(key in sampled_batch for key in required_keys)
    )


def select_semantic_guidance_references(memory_pos_features, memory_neg_features,
                                        pkl_pos_features, pkl_neg_features):
    guidance_source = getattr(config, 'semantic_guidance_source', 'pkl').lower()
    if guidance_source == 'memory':
        pos_features = memory_pos_features if _has_features(memory_pos_features) else pkl_pos_features
        neg_features = memory_neg_features if _has_features(memory_neg_features) else pkl_neg_features
        return pos_features, neg_features
    if guidance_source == 'pkl':
        pos_features = pkl_pos_features if _has_features(pkl_pos_features) else memory_pos_features
        neg_features = pkl_neg_features if _has_features(pkl_neg_features) else memory_neg_features
        return pos_features, neg_features
    if guidance_source == 'hybrid':
        pos_features = _concat_available_features(pkl_pos_features, memory_pos_features)
        neg_features = _concat_available_features(pkl_neg_features, memory_neg_features)
        return pos_features, neg_features
    raise ValueError(
        "Unsupported semantic_guidance_source '{}'. "
        "Use 'memory', 'pkl', or 'hybrid'.".format(guidance_source)
    )


def print_summary(epoch, i, nb_batch, loss, loss_name, batch_time,
                  average_loss, average_time, iou, average_iou,
                  dice, average_dice, acc, average_acc, mode, lr, logger):
    '''
        mode = Train or Test
    '''
    summary = '   [' + str(mode) + '] Epoch: [{0}][{1}/{2}]  '.format(
        epoch, i, nb_batch)
    string = ''
    string += 'Loss:{:.3f} '.format(loss)
    string += '(Avg {:.4f}) '.format(average_loss)
    string += 'IoU:{:.3f} '.format(iou)
    string += '(Avg {:.4f}) '.format(average_iou)
    string += 'Dice:{:.4f} '.format(dice)
    string += '(Avg {:.4f}) '.format(average_dice)
    # string += 'Acc:{:.3f} '.format(acc)
    # string += '(Avg {:.4f}) '.format(average_acc)
    if mode == 'Train':
        string += 'LR {:.2e}   '.format(lr)
    # string += 'Time {:.1f} '.format(batch_time)
    string += '(AvgTime {:.1f})   '.format(average_time)
    summary += string
    logger.info(summary)
    # print summary


##################################################################################
#=================================================================================
#          Train One Epoch
#=================================================================================
##################################################################################
def train_one_epoch(loader, model, criterion, optimizer, writer, epoch, lr_scheduler, model_type, logger,
                    prototype_bank=None):
    logging_mode = 'Train' if model.training else 'Val'
    end = time.time()
    time_sum, loss_sum = 0, 0
    dice_sum, iou_sum, acc_sum = 0.0, 0.0, 0.0
    dices = []

    if lr_scheduler is not None:
        lr_scheduler.step(epoch)

    for i, (sampled_batch, names) in enumerate(loader, 1):

        try:
            loss_name = criterion._get_name()
        except AttributeError:
            loss_name = criterion.__name__

        # Take variable and put them to GPU
        images, masks = sampled_batch['image'], sampled_batch['label']
        n_features, neg_features = sampled_batch['n_features'], sampled_batch['neg_features']
        class_ids = sampled_batch.get('class_id')

        # if text.shape[1] > 10:
        #     text = text[ :, :10, :]

        images, masks = images.cuda(), masks.cuda()
        n_features, neg_features = n_features.cuda(), neg_features.cuda()
        if class_ids is not None:
            class_ids = class_ids.cuda()

        use_multigranularity_consistency = model.training and _has_multigranularity_pair(sampled_batch)
        if use_multigranularity_consistency:
            text_a = sampled_batch['text_a'].squeeze(1).cuda()
            l_mask_a = sampled_batch['l_mask_a'].squeeze(1).cuda()
            text_b = sampled_batch['text_b'].squeeze(1).cuda()
            l_mask_b = sampled_batch['l_mask_b'].squeeze(1).cuda()
            text = torch.cat([text_a, text_b], dim=0)
            l_mask = torch.cat([l_mask_a, l_mask_b], dim=0)
            forward_images = torch.cat([images, images], dim=0)
            forward_masks = torch.cat([masks, masks], dim=0)
        else:
            text = sampled_batch['text'].squeeze(1).cuda()
            l_mask = sampled_batch['l_mask'].squeeze(1).cuda()
            forward_images = images
            forward_masks = masks


        # ====================================================
        #             Compute loss
        # ====================================================

        pkl_pos_features = n_features
        pkl_neg_features = neg_features
        memory_pos_features = None
        memory_neg_features = None
        if prototype_bank is not None and class_ids is not None:
            memory_pos_features, memory_neg_features = prototype_bank.get_references(
                class_ids,
                fallback_pos=n_features,
                fallback_neg=neg_features,
            )

        forward_memory_pos = _repeat_batch(memory_pos_features) if use_multigranularity_consistency else memory_pos_features
        forward_memory_neg = _repeat_batch(memory_neg_features) if use_multigranularity_consistency else memory_neg_features

        preds, coarse_preds, output_features = model(
            forward_images,
            text,
            l_mask,
            memory_pos=forward_memory_pos,
            memory_neg=forward_memory_neg,
        )
        if model.training:
            n_features, neg_features = select_semantic_guidance_references(
                memory_pos_features,
                memory_neg_features,
                pkl_pos_features,
                pkl_neg_features,
            )
            if use_multigranularity_consistency:
                n_features = _repeat_batch(n_features)
                neg_features = _repeat_batch(neg_features)
            if prototype_bank is not None and class_ids is not None:
                prototype_bank.update(pkl_pos_features, class_ids)
                if (
                    getattr(prototype_bank, 'negative_strategy', '') in ['negative_memory', 'neg_memory']
                    and _has_features(pkl_neg_features)
                ):
                    prototype_bank.update_negatives(pkl_neg_features, class_ids)

        if model.training:
            out_loss = criterion(preds, forward_masks.float(), output_features, n_features, neg_features, coarse_preds=coarse_preds)  # Loss
            if use_multigranularity_consistency:
                preds_a, preds_b = torch.chunk(preds, 2, dim=0)
                consistency_loss = F.mse_loss(preds_a, preds_b)
                if coarse_preds is not None:
                    coarse_a, coarse_b = torch.chunk(coarse_preds, 2, dim=0)
                    consistency_loss = consistency_loss + F.mse_loss(coarse_a, coarse_b)
                consistency_weight = getattr(config, 'multigranularity_consistency_weight', 0.1)
                out_loss = out_loss + consistency_weight * consistency_loss
        else:
            out_loss = criterion(preds, masks.float())
        # print(model.training)


        if model.training:
            optimizer.zero_grad()
            out_loss.backward()
            optimizer.step()

        if use_multigranularity_consistency:
            metric_preds = 0.5 * (preds_a + preds_b)
        else:
            metric_preds = preds
        metric_masks = masks.float()
        train_dice = criterion._show_dice(metric_preds.detach().clone(), metric_masks.detach().clone())
        train_iou = iou_on_batch(masks.detach().clone(), metric_preds.detach().clone())

        batch_time = time.time() - end
        if epoch % config.vis_frequency == 0 and logging_mode == 'Val':
            vis_path = config.visualize_path+str(epoch)+'/'
            if not os.path.isdir(vis_path):
                os.makedirs(vis_path)
            save_on_batch(images,masks,preds,names,vis_path)
        dices.append(train_dice)

        time_sum += len(images) * batch_time
        loss_sum += len(images) * out_loss
        iou_sum += len(images) * train_iou
        # acc_sum += len(images) * train_acc
        dice_sum += len(images) * train_dice

        if i == len(loader):
            average_loss = loss_sum / (config.batch_size*(i-1) + len(images))
            average_time = time_sum / (config.batch_size*(i-1) + len(images))
            train_iou_average = iou_sum / (config.batch_size*(i-1) + len(images))
            # train_acc_average = acc_sum / (config.batch_size*(i-1) + len(images))
            train_dice_avg = dice_sum / (config.batch_size*(i-1) + len(images))
        else:
            average_loss = loss_sum / (i * config.batch_size)
            average_time = time_sum / (i * config.batch_size)
            train_iou_average = iou_sum / (i * config.batch_size)
            # train_acc_average = acc_sum / (i * config.batch_size)
            train_dice_avg = dice_sum / (i * config.batch_size)

        end = time.time()
        torch.cuda.empty_cache()

        if i % config.print_frequency == 0:
            print_summary(epoch + 1, i, len(loader), out_loss, loss_name, batch_time,
                          average_loss, average_time, train_iou, train_iou_average,
                          train_dice, train_dice_avg, 0, 0,  logging_mode,
                          lr=min(g["lr"] for g in optimizer.param_groups),logger=logger)

        if config.tensorboard:
            step = epoch * len(loader) + i
            writer.add_scalar(logging_mode + '_' + loss_name, out_loss.item(), step)

            # plot metrics in tensorboard
            writer.add_scalar(logging_mode + '_iou', train_iou, step)
            # writer.add_scalar(logging_mode + '_acc', train_acc, step)
            writer.add_scalar(logging_mode + '_dice', train_dice, step)

        torch.cuda.empty_cache()

    # if lr_scheduler is not None:
    #     lr_scheduler.step()

    return average_loss, train_dice_avg
