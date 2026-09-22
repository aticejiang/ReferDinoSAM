# -*- coding: utf-8 -*-
import json
import os
import warnings

import cv2
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import jaccard_score
from torch.utils.data import DataLoader
from tqdm import tqdm
from transformers import AutoTokenizer

import Config as config
from Load_Dataset import ValGenerator, ImageToImage2D
from dinov3.eval.text.tokenizer import get_tokenizer
from nets.Referdino_SAM_Trainer_new import ReferdinoSAM_builder
from prototype_memory_bank import PositivePrototypeMemoryBank
from utils import dice_coef, read_text


warnings.filterwarnings("ignore")


TASK_NAME = "Covid19"


def show_image_with_dice(predict_save, labs, save_path):
    tmp_lbl = labs.astype(np.float32)
    tmp_pred = predict_save.astype(np.float32)
    dice_pred = round(dice_coef(tmp_lbl, tmp_pred), 5)
    iou_pred = round(jaccard_score(tmp_lbl.reshape(-1), tmp_pred.reshape(-1)), 5)
    cv2.imwrite(save_path, predict_save * 255)
    return dice_pred, iou_pred


def build_prototype_memory_bank(checkpoint):
    bank_state = checkpoint.get('prototype_bank', None)
    if bank_state is None:
        print('Prototype memory bank not found in checkpoint; testing without memory prompts.')
        return None

    prototype_bank = PositivePrototypeMemoryBank(
        num_classes=1,
        prototypes_per_class=getattr(config, 'prototype_per_class', 10),
        feature_dim=getattr(config, 'prototype_feature_dim', 1024),
        momentum=getattr(config, 'prototype_momentum', 0.99),
        negative_strategy='negative_memory',
        negative_prototypes_per_class=getattr(
            config,
            'prototype_negative_per_class',
            getattr(config, 'prototype_per_class', 10),
        ),
        negative_hard_count=getattr(config, 'prototype_negative_hard_count', 12),
        negative_per_pos_topk=getattr(config, 'prototype_negative_per_pos_topk', 1),
        negative_mean_topk=getattr(config, 'prototype_negative_mean_topk', 2),
    ).cuda()
    prototype_bank.load_state_dict(bank_state)
    prototype_bank.eval()
    print('Prototype memory bank loaded !')
    return prototype_bank


def vis_and_save_heatmap(model, input_img, text, l_mask, labs, vis_save_path, model_type,
                         memory_pos=None, memory_neg=None):
    model.eval()
    text = text.squeeze(1)
    l_mask = l_mask.squeeze(1)

    with torch.no_grad():
        output, _, _ = model(
            input_img.cuda(),
            text.cuda(),
            l_mask.cuda(),
            memory_pos=memory_pos,
            memory_neg=memory_neg,
        )
    pred_class = torch.where(output > 0.5, torch.ones_like(output), torch.zeros_like(output))
    predict_save = pred_class[0].cpu().data.numpy()
    predict_save = np.reshape(predict_save, (config.img_size, config.img_size))
    return show_image_with_dice(
        predict_save,
        labs,
        save_path=vis_save_path + '_predict' + model_type + '.jpg',
    )


if __name__ == '__main__':
    os.environ["CUDA_VISIBLE_DEVICES"] = "0"
    test_session = config.test_session
    model_type = config.model_name
    if model_type != 'ReferdinoSAM':
        raise TypeError('test_model_referdinosam_covid19.py only supports ReferdinoSAM.')

    model_path = "./Covid19/" + model_type + "/" + test_session + "/models/best_model-" + model_type + ".pth.tar"
    dataset_path = "./datasets/Covid19/Test_Folder/"
    vis_path = "./Covid19_visualize_test_referdinosam_new/"
    if not os.path.exists(vis_path):
        os.makedirs(vis_path)

    checkpoint = torch.load(model_path, map_location='cuda')
    model = ReferdinoSAM_builder()

    text_model_name = 'bert-base-uncased'
    tokenizer = AutoTokenizer.from_pretrained(text_model_name)
    bpe_path_or_url = './pretrain_model/bpe_simple_vocab_16e6.txt.gz'
    dinotxt_tokenizer = get_tokenizer(bpe_path_or_url=bpe_path_or_url)

    model = model.cuda()
    if torch.cuda.device_count() > 1:
        print("Let's use {0} GPUs!".format(torch.cuda.device_count()))
        model = nn.DataParallel(model)
    model.load_state_dict(checkpoint['state_dict'], strict=False)
    print('Model loaded !')
    prototype_bank = build_prototype_memory_bank(checkpoint)

    tf_test = ValGenerator(output_size=[config.img_size, config.img_size])
    test_text = read_text(dataset_path + 'Test_text.xlsx')
    test_dataset = ImageToImage2D(
        dataset_path,
        TASK_NAME,
        test_text,
        None,
        tokenizer,
        dinotxt_tokenizer,
        tf_test,
        image_size=config.img_size,
    )
    test_loader = DataLoader(test_dataset, batch_size=1, shuffle=False)
    test_num = len(test_dataset)

    dice_pred = 0.0
    iou_pred = 0.0

    with tqdm(total=test_num, desc='Covid19 test visualize', unit='img', ncols=80, leave=True) as pbar:
        for sampled_batch, names in test_loader:
            test_data = sampled_batch['image']
            test_label = sampled_batch['label']
            test_text = sampled_batch['text']
            test_l_mask = sampled_batch['l_mask']

            arr = test_data.numpy().astype(np.float32)
            lab = test_label.data.numpy()
            img_lab = np.reshape(lab, (lab.shape[1], lab.shape[2])) * 255
            fig, ax = plt.subplots()
            plt.imshow(img_lab, cmap='gray')
            plt.axis("off")
            height, width = config.img_size, config.img_size
            fig.set_size_inches(width / 100.0 / 3.0, height / 100.0 / 3.0)
            plt.gca().xaxis.set_major_locator(plt.NullLocator())
            plt.gca().yaxis.set_major_locator(plt.NullLocator())
            plt.subplots_adjust(top=1, bottom=0, left=0, right=1, hspace=0, wspace=0)
            plt.margins(0, 0)
            plt.savefig(vis_path + names[0] + "_lab.jpg", dpi=300)
            plt.close()

            input_img = torch.from_numpy(arr)
            memory_pos, memory_neg = None, None
            if prototype_bank is not None:
                class_ids = sampled_batch.get('class_id', torch.zeros(test_data.shape[0], dtype=torch.long)).cuda()
                memory_pos, memory_neg = prototype_bank.get_references(class_ids)

            dice_pred_t, iou_pred_t = vis_and_save_heatmap(
                model,
                input_img,
                test_text,
                test_l_mask,
                lab,
                vis_path + names[0],
                model_type,
                memory_pos=memory_pos,
                memory_neg=memory_neg,
            )

            dice_pred += dice_pred_t
            iou_pred += iou_pred_t
            torch.cuda.empty_cache()
            pbar.update()

    result = {
        'num': test_num,
        'dice_pred': dice_pred / test_num,
        'iou_pred': iou_pred / test_num,
    }
    print("dice_pred", result['dice_pred'])
    print("iou_pred", result['iou_pred'])
    with open(vis_path + "dice_iou_dict.json", "w", encoding="utf-8") as f:
        json.dump(result, f, indent=4, ensure_ascii=False)
