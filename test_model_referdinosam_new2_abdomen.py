import torch.optim
# from Load_Dataset_Referdinosam_msbert import ValGenerator, ImageToImage2D
from torch.utils.data import DataLoader
from torch.utils.data import Dataset
from torchvision import transforms as T
import warnings
from typing import Callable
from scipy.ndimage.interpolation import zoom
from torchvision.transforms import functional as FF

warnings.filterwarnings("ignore")
import Config as config
import matplotlib.pyplot as plt
from tqdm import tqdm
import os
from nets.LViT import LViT
from nets.ReferSAM_Trainer import ReferSAM_builder
from nets.Referdino_SAM_Trainer_new import ReferdinoSAM_builder
from nets.UNet import UNet
from transformers import AutoTokenizer, AutoModel
from utils import *
import cv2
# from Load_Dataset_referdinosam_new import ValGenerator, ImageToImage2D
from dinov3.hub.dinotxt import dinov3_vitl16_dinotxt_tet1280d20h24l
from dinov3.eval.text.tokenizer import get_tokenizer
import json
from Load_Dataset import DEFAULT_CLASS_NAMES, CLASS_ALIASES, _normalize_class_text
from prototype_memory_bank import PositivePrototypeMemoryBank


def show_image_with_dice(predict_save, labs, save_path):
    tmp_lbl = (labs).astype(np.float32)
    tmp_3dunet = (predict_save).astype(np.float32)
    # dice_pred = 2 * np.sum(tmp_lbl * tmp_3dunet) / (np.sum(tmp_lbl) + np.sum(tmp_3dunet) + 1e-5)
    # # dice_show = "%.3f" % (dice_pred)
    # iou_pred = jaccard_score(tmp_lbl.reshape(-1), tmp_3dunet.reshape(-1))
    dice_pred = round(dice_coef(tmp_lbl, tmp_3dunet), 5)
    # dice_show = "%.3f" % (dice_pred)
    iou_pred = round(jaccard_score(tmp_lbl.reshape(-1), tmp_3dunet.reshape(-1)), 5)
    # fig, ax = plt.subplots()
    # plt.gca().add_patch(patches.Rectangle(xy=(4, 4),width=120,height=20,color="white",linewidth=1))
    if config.task_name == "MoNuSeg":
        predict_save = cv2.pyrUp(predict_save, (448, 448))
        predict_save = cv2.resize(predict_save, (2000, 2000))
        # kernel = np.array([[0, -1, 0], [-1, 5, -1], [0, -1, 0]], np.float32) #定义一个核
        # predict_save = cv2.filter2D(predict_save, -1, kernel=kernel)
        cv2.imwrite(save_path, predict_save * 255)
    else:
        cv2.imwrite(save_path, predict_save * 255)
    # plt.imshow(predict_save * 255,cmap='gray')
    # plt.text(x=10, y=24, s="Dice:" + str(dice_show), fontsize=5)
    # plt.axis("off")
    # remove the white borders
    # height, width = predict_save.shape
    # fig.set_size_inches(width / 100.0 / 3.0, height / 100.0 / 3.0)
    # plt.gca().xaxis.set_major_locator(plt.NullLocator())
    # plt.gca().yaxis.set_major_locator(plt.NullLocator())
    # plt.subplots_adjust(top=1, bottom=0, left=0, right=1, hspace=0, wspace=0)
    # plt.margins(0, 0)
    # plt.savefig(save_path, dpi=2000)
    # plt.close()
    return dice_pred, iou_pred


def build_prototype_memory_bank(checkpoint):
    bank_state = checkpoint.get('prototype_bank', None)
    if bank_state is None:
        print('Prototype memory bank not found in checkpoint; testing without memory prompts.')
        return None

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
    prototype_bank.load_state_dict(bank_state)
    prototype_bank.eval()
    print('Prototype memory bank loaded !')
    return prototype_bank


def vis_and_save_heatmap(model, input_img, text, l_mask, img_RGB, labs, vis_save_path, dice_pred, dice_ens,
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
    dice_pred_tmp, iou_tmp = show_image_with_dice(predict_save, labs,
                                                  save_path=vis_save_path + '_predict' + model_type + '.jpg')
    return dice_pred_tmp, iou_tmp


class ValGenerator(object):
    def __init__(self, output_size, normalize=True):
        self.output_size = output_size
        self.normalize = normalize
        self.normalize_mean = [0.485, 0.456, 0.406]
        self.normalize_std = [0.229, 0.224, 0.225]

    def __call__(self, sample):
        image, label, text, l_mask, n_features, negative_features = sample['image'], sample['label'], sample['text'], sample['l_mask'], sample['n_features'], sample['neg_features']
        image, label = image.astype(np.uint8), label.astype(np.uint8)  # OSIC
        image, label = FF.to_pil_image(image), FF.to_pil_image(label)
        x, y = image.size
        if x != self.output_size[0] or y != self.output_size[1]:
            image = zoom(image, (self.output_size[0] / x, self.output_size[1] / y), order=3)  # why not 3?
            label = zoom(label, (self.output_size[0] / x, self.output_size[1] / y), order=0)
        image = FF.to_tensor(image)
        if self.normalize:
            normalize_transform = T.Normalize(mean=self.normalize_mean, std=self.normalize_std)
            image = normalize_transform(image)
        label = to_long_tensor(label)
        text = torch.Tensor(text)
        l_mask = torch.Tensor(l_mask)
        n_features = torch.Tensor(n_features)
        negative_features = torch.Tensor(negative_features)
        class_id = sample.get('class_id', -1)
        sample = {
            'image': image,
            'label': label,
            'text': text,
            'l_mask': l_mask,
            'n_features': n_features,
            'neg_features': negative_features,
            'class_id': class_id,
        }
        return sample


def to_long_tensor(pic):
    # handle numpy array
    img = torch.from_numpy(np.array(pic, np.uint8))
    # backward compatibility
    return img.long()


def correct_dims(*images):
    corr_images = []
    for img in images:
        if len(img.shape) == 2:
            corr_images.append(np.expand_dims(img, axis=2))
        else:
            corr_images.append(img)

    if len(corr_images) == 1:
        return corr_images[0]
    else:
        return corr_images


class ImageToImage2D(Dataset):

    def __init__(self, dataset_path: str, task_name: str, row_text: str, n_features, tokenizer, dinotxt_tokenizer, joint_transform: Callable = None,
                 one_hot_mask: int = False,
                 image_size: int = 224,
                 class_names=None) -> None:
        self.dataset_path = dataset_path
        self.image_size = image_size
        self.input_path = os.path.join(dataset_path, 'img')
        self.output_path = os.path.join(dataset_path, 'labelcol')
        self.images_list = os.listdir(self.input_path)
        self.mask_list = os.listdir(self.output_path)
        self.one_hot_mask = one_hot_mask
        self.rowtext = row_text
        self.n_features = n_features
        self.task_name = task_name
        # text_model_name = 'bert-base-uncased'
        # self.tokenizer = AutoTokenizer.from_pretrained(text_model_name)
        # self.text_model = AutoModel.from_pretrained(text_model_name)
        # self.text_model.eval()
        self.tokenizer = tokenizer
        # self.text_model = text_model
        self.dinotxt_tokenizer = dinotxt_tokenizer
        self.class_names = class_names or DEFAULT_CLASS_NAMES
        self.class_to_id = {name: i for i, name in enumerate(self.class_names)}
        # self.text_model = dinotxt_model.text_model.backbone

        if joint_transform:
            self.joint_transform = joint_transform
        else:
            to_tensor = T.ToTensor()
            self.joint_transform = lambda x, y: (to_tensor(x), to_tensor(y))

    def __len__(self):
        return len(os.listdir(self.input_path))

    def _get_feature_entry(self, image_filename, mask_filename):
        if not self.n_features:
            return None
        if image_filename in self.n_features:
            return self.n_features[image_filename]
        if mask_filename in self.n_features:
            return self.n_features[mask_filename]
        return None

    def _get_positive_features(self, feature_entry):
        if feature_entry is None:
            return None
        if isinstance(feature_entry, dict):
            return feature_entry.get('pos', None)
        return feature_entry

    def _get_negative_features(self, feature_entry):
        if isinstance(feature_entry, dict):
            return feature_entry.get('neg', [])
        return []

    def infer_class_id(self, mask_filename, image_filename=None, text_value=None, feature_entry=None):
        if self.task_name == 'Covid19':
            return 0

        if isinstance(feature_entry, dict):
            for key in ['class_name', 'category', 'organ', 'label']:
                if key in feature_entry:
                    class_id = self._match_class_name(feature_entry[key])
                    if class_id >= 0:
                        return class_id

        candidates = [mask_filename, image_filename]
        if isinstance(text_value, (list, tuple)):
            candidates.extend(text_value)
        elif text_value is not None:
            candidates.append(text_value)

        for candidate in candidates:
            class_id = self._match_class_name(candidate)
            if class_id >= 0:
                return class_id

        if isinstance(feature_entry, dict):
            for key in ['class_id', 'category_id', 'label_id', 'organ_id']:
                if key in feature_entry:
                    class_id = int(feature_entry[key])
                    if 0 <= class_id < len(self.class_names):
                        return class_id
                    if 1 <= class_id <= len(self.class_names):
                        return class_id - 1

        raise ValueError(
            "Unable to infer AbdomenMRI class id from filename/text. "
            f"mask={mask_filename}, image={image_filename}, text={text_value}."
        )

    def _match_class_name(self, value):
        if value is None:
            return -1
        text = _normalize_class_text(value)
        for class_name in self.class_names:
            aliases = CLASS_ALIASES.get(class_name, [class_name])
            for alias in aliases:
                alias = _normalize_class_text(alias)
                if alias and alias in text:
                    return self.class_to_id[class_name]
        return -1

    def __getitem__(self, idx):

        # image_filename = self.images_list[idx]  # MoNuSeg
        # mask_filename = image_filename[: -3] + "png"  # MoNuSeg
        mask_filename = self.mask_list[idx]  # Covid19
        image_filename = mask_filename.replace('mask_', '')  # Covid19
        image = cv2.imread(os.path.join(self.input_path, image_filename))
        image = cv2.resize(image, (self.image_size, self.image_size))

        # read mask image
        mask = cv2.imread(os.path.join(self.output_path, mask_filename), 0)
        mask = cv2.resize(mask, (self.image_size, self.image_size))
        mask[mask <= 0] = 0
        mask[mask > 0] = 1

        # correct dimensions if needed
        image, mask = correct_dims(image, mask)
        text = self.rowtext[mask_filename]
        feature_entry = self._get_feature_entry(image_filename, mask_filename)
        class_id = self.infer_class_id(mask_filename, image_filename, text, feature_entry)
        # nearest_features = self.n_features[image_filename]
        positive_features = self._get_positive_features(feature_entry)
        if positive_features is not None:
            nearest_features = positive_features[:5]
            negative_features = self._get_negative_features(feature_entry)
        else:
            nearest_features = []
            negative_features = []
        # text = text.split('\n')
        # text_token = self.bert_embedding(text)
        # text = np.array(text_token[0][1])
        # if text.shape[0] > 10:
        #     text = text[:10, :]
        text_token = self.tokenizer(text, padding='max_length', max_length=77, return_tensors="pt")
        tokenized_texts_tensor = self.dinotxt_tokenizer.tokenize(text)
        # with torch.no_grad():
        #     # text = self.text_model(**text_token).last_hidden_state
        #     text = self.text_model(tokenized_texts_tensor)

        if self.one_hot_mask:
            assert self.one_hot_mask > 0, 'one_hot_mask must be nonnegative'
            mask = torch.zeros((self.one_hot_mask, mask.shape[1], mask.shape[2])).scatter_(0, mask.long(), 1)

        sample = {
            'image': image,
            'label': mask,
            'text': tokenized_texts_tensor,
            'l_mask': text_token['attention_mask'],
            'n_features': nearest_features,
            'neg_features': negative_features,
            'class_id': class_id,
        }

        if self.joint_transform:
            sample = self.joint_transform(sample)

        return sample, image_filename


if __name__ == '__main__':
    os.environ["CUDA_VISIBLE_DEVICES"] = "0"
    if config.task_name != "AbdomenMRI":
        raise ValueError("test_model_referdinosam_new2.py is AbdomenMRI-only. Use the Covid19 test script for Covid19.")
    test_session = config.test_session

    if config.task_name == "MoNuSeg":
        test_num = 14
        model_type = config.model_name
        model_path = "./MoNuSeg/" + model_type + "/" + test_session + "/models/best_model-" + model_type + ".pth.tar"

    elif config.task_name == "Covid19":
        test_num = 2113
        model_type = config.model_name
        model_path = "./Covid19/" + model_type + "/" + test_session + "/models/best_model-" + model_type + ".pth.tar"

    elif config.task_name == "MosMedDataPlus":
        test_num = 273
        model_type = config.model_name
        # model_path = "./MosMedDataPlus/" + model_type + "/" + test_session + "/models/latest_model-" + model_type + ".pth.tar"
        model_path = "./MosMedDataPlus/" + model_type + "/" + test_session + "/models/best_model-" + model_type + ".pth.tar"

    elif config.task_name == "AbdomenMRI":
        test_num = 4520
        model_type = config.model_name
        # model_path = "./AbdomenMRI/" + model_type + "/" + test_session + "/models/latest_model-" + model_type + ".pth.tar"
        model_path = "./AbdomenMRI/" + model_type + "/" + test_session + "/models/best_model-" + model_type + ".pth.tar"
    
    save_path = config.task_name + '/' + model_type + '/' + test_session + '/'
    vis_path = "./" + config.task_name + '_visualize_test_referdinosam_new/'
    if not os.path.exists(vis_path):
        os.makedirs(vis_path)

    checkpoint = torch.load(model_path, map_location='cuda')

    if model_type == 'ReferdinoSAM':
        model = ReferdinoSAM_builder()
    else:
        raise TypeError('Please enter a valid name for the model type')

    text_model_name = 'bert-base-uncased'
    tokenizer = AutoTokenizer.from_pretrained(text_model_name)
    # bpe_path_or_url: str = "https://dl.fbaipublicfiles.com/dinov3/thirdparty/bpe_simple_vocab_16e6.txt.gz"
    bpe_path_or_url: str = './pretrain_model/bpe_simple_vocab_16e6.txt.gz'
    dinotxt_tokenizer = get_tokenizer(bpe_path_or_url=bpe_path_or_url)

    model = model.cuda()
    if torch.cuda.device_count() > 1:
       print("Let's use {0} GPUs!".format(torch.cuda.device_count()))
       model = nn.DataParallel(model)
    model.load_state_dict(checkpoint['state_dict'], strict=False)
    print('Model loaded !')
    prototype_bank = build_prototype_memory_bank(checkpoint)
    tf_test = ValGenerator(output_size=[config.img_size, config.img_size])
    test_text = read_text(config.test_dataset + 'Test_text.xlsx')
    test_dataset = ImageToImage2D(
        config.val_dataset,
        config.task_name,
        test_text,
        None,
        tokenizer,
        dinotxt_tokenizer,
        tf_test,
        image_size=config.img_size,
        class_names=getattr(config, 'prototype_class_names', None),
    )
    test_loader = DataLoader(test_dataset, batch_size=1, shuffle=False)
    test_num = len(test_dataset)

    dice_pred = 0.0
    iou_pred = 0.0
    dice_ens = 0.0

    labels = {
        0: "background",
        1: "liver",
        2: "right kidney",
        3: "spleen",
        4: "pancreas",
        5: "aorta",
        6: "inferior vena cava",
        7: "right adrenal gland",
        8: "left adrenal gland",
        9: "gallbladder",
        10: "esophagus",
        11: "stomach",
        12: "duodenum",
        13: "left kidney"
    }

    # 创建统计字典，跳过背景类
    dice_iou_dict = {
        organ_name: {'num': 0, 'dice_pred': 0.0, 'iou_pred': 0.0}
        for label_id, organ_name in labels.items()
        if label_id != 0
    }

    with tqdm(total=test_num, desc='Test visualize', unit='img', ncols=70, leave=True) as pbar:
        for i, (sampled_batch, names) in enumerate(test_loader, 1):
            # print(names)
            # test_data, test_label, test_text = sampled_batch['image'], sampled_batch['label'], sampled_batch['text']
            test_data, test_label, test_text, test_l_mask = sampled_batch['image'], sampled_batch['label'], sampled_batch['text'], sampled_batch['l_mask']
            arr = test_data.numpy()
            arr = arr.astype(np.float32)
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
                class_ids = sampled_batch['class_id'].cuda()
                memory_pos, memory_neg = prototype_bank.get_references(class_ids)
            dice_pred_t, iou_pred_t = vis_and_save_heatmap(model, input_img, test_text, test_l_mask, None, lab,
                                                           vis_path + names[0],
                                                           dice_pred=dice_pred, dice_ens=dice_ens,
                                                           memory_pos=memory_pos, memory_neg=memory_neg)
            org_name = os.path.splitext(names[0])[0]
            # 按下划线分割
            org_name = org_name.split('_')
            # 最后一个部分就是器官名称
            dice_iou_dict[org_name[-1]]['num'] += 1
            dice_iou_dict[org_name[-1]]['dice_pred'] += dice_pred_t
            dice_iou_dict[org_name[-1]]['iou_pred'] += iou_pred_t

            dice_pred += dice_pred_t
            iou_pred += iou_pred_t
            torch.cuda.empty_cache()
            pbar.update()
    print("dice_pred", dice_pred / test_num)
    print("iou_pred", iou_pred / test_num)
    for organ_name_t in dice_iou_dict.keys():
        if dice_iou_dict[organ_name_t]['num'] != 0:
            dice_iou_dict[organ_name_t]['dice_pred'] = dice_iou_dict[organ_name_t]['dice_pred'] / dice_iou_dict[organ_name_t]['num']
            dice_iou_dict[organ_name_t]['iou_pred'] = dice_iou_dict[organ_name_t]['iou_pred'] / dice_iou_dict[organ_name_t]['num']

    print(dice_iou_dict)

    dice_iou_dict['dice_pred'] = dice_pred / test_num
    dice_iou_dict['iou_pred'] = iou_pred / test_num

    with open(vis_path + "dice_iou_dict.json", "w", encoding="utf-8") as f:
        json.dump(dice_iou_dict, f, indent=4, ensure_ascii=False)
