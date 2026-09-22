# -*- coding: utf-8 -*-
import os
import random
from typing import Callable

import cv2
import numpy as np
import torch
from scipy import ndimage
from scipy.ndimage.interpolation import zoom
from torch.utils.data import Dataset
from torchvision import transforms as T
from torchvision.transforms import functional as F


DEFAULT_CLASS_NAMES = [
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

CLASS_ALIASES = {
    'spleen': ['spleen'],
    'right_kidney': ['right kidney', 'right_kidney', 'rkidney'],
    'left_kidney': ['left kidney', 'left_kidney', 'lkidney'],
    'gallbladder': ['gallbladder', 'gall bladder'],
    'esophagus': ['esophagus', 'oesophagus'],
    'liver': ['liver'],
    'stomach': ['stomach'],
    'aorta': ['aorta'],
    'inferior_vena_cava': ['inferior vena cava', 'inferior_vena_cava', 'ivc', 'postcava', 'vena cava'],
    'duodenum': ['duodenum'],
    'pancreas': ['pancreas'],
    'right_adrenal_gland': ['right adrenal gland', 'right_adrenal_gland', 'right adrenal'],
    'left_adrenal_gland': ['left adrenal gland', 'left_adrenal_gland', 'left adrenal'],
}


def _normalize_class_text(value):
    value = str(value).lower()
    for ch in ['_', '-', '.', ',', ';', ':', '/', '\\', '(', ')', '[', ']']:
        value = value.replace(ch, ' ')
    return ' '.join(value.split())


def random_rot_flip(image, label):
    k = np.random.randint(0, 4)
    image = np.rot90(image, k)
    label = np.rot90(label, k)
    axis = np.random.randint(0, 2)
    image = np.flip(image, axis=axis).copy()
    label = np.flip(label, axis=axis).copy()
    return image, label


def random_rotate(image, label):
    angle = np.random.randint(-20, 20)
    image = ndimage.rotate(image, angle, order=0, reshape=False)
    label = ndimage.rotate(label, angle, order=0, reshape=False)
    return image, label


def to_long_tensor(pic):
    img = torch.from_numpy(np.array(pic, np.uint8))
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
    return corr_images


def _as_tensor(value):
    if isinstance(value, torch.Tensor):
        return value
    return torch.Tensor(value)


def _resize_if_needed(image, label, output_size):
    image = np.asarray(image)
    label = np.asarray(label)
    if label.ndim == 3 and label.shape[-1] == 1:
        label = label[..., 0]

    out_h, out_w = output_size
    if image.shape[0] == out_h and image.shape[1] == out_w:
        return image, label

    image_scale = (out_h / image.shape[0], out_w / image.shape[1])
    if image.ndim == 3:
        image_scale = image_scale + (1,)
    image = zoom(image, image_scale, order=3)
    label = zoom(label, (out_h / label.shape[0], out_w / label.shape[1]), order=0)
    return image, label


class RandomGenerator(object):
    def __init__(self, output_size, normalize=True):
        self.output_size = output_size
        self.normalize = normalize
        self.normalize_mean = [0.485, 0.456, 0.406]
        self.normalize_std = [0.229, 0.224, 0.225]

    def __call__(self, sample):
        image = sample['image']
        label = sample['label']
        n_features = sample['n_features']
        negative_features = sample['neg_features']

        image, label = image.astype(np.uint8), label.astype(np.uint8)
        image, label = F.to_pil_image(image), F.to_pil_image(label)
        if random.random() > 0.5:
            image, label = random_rot_flip(image, label)
        elif random.random() > 0.5:
            image, label = random_rotate(image, label)

        image, label = _resize_if_needed(image, label, self.output_size)
        image = F.to_tensor(image)

        if self.normalize:
            normalize_transform = T.Normalize(mean=self.normalize_mean, std=self.normalize_std)
            image = normalize_transform(image)
        label = to_long_tensor(label)

        sample['image'] = image
        sample['label'] = label
        sample['text'] = _as_tensor(sample['text'])
        sample['l_mask'] = _as_tensor(sample['l_mask'])
        sample['text_a'] = _as_tensor(sample['text_a'])
        sample['l_mask_a'] = _as_tensor(sample['l_mask_a'])
        sample['text_b'] = _as_tensor(sample['text_b'])
        sample['l_mask_b'] = _as_tensor(sample['l_mask_b'])
        sample['n_features'] = _as_tensor(n_features)
        sample['neg_features'] = _as_tensor(negative_features)
        sample['class_id'] = sample.get('class_id', -1)
        return sample


class ValGenerator(object):
    def __init__(self, output_size, normalize=True):
        self.output_size = output_size
        self.normalize = normalize
        self.normalize_mean = [0.485, 0.456, 0.406]
        self.normalize_std = [0.229, 0.224, 0.225]

    def __call__(self, sample):
        image = sample['image']
        label = sample['label']
        n_features = sample['n_features']
        negative_features = sample['neg_features']

        image, label = image.astype(np.uint8), label.astype(np.uint8)
        image, label = F.to_pil_image(image), F.to_pil_image(label)
        image, label = _resize_if_needed(image, label, self.output_size)
        image = F.to_tensor(image)
        if self.normalize:
            normalize_transform = T.Normalize(mean=self.normalize_mean, std=self.normalize_std)
            image = normalize_transform(image)
        label = to_long_tensor(label)

        sample['image'] = image
        sample['label'] = label
        sample['text'] = _as_tensor(sample['text'])
        sample['l_mask'] = _as_tensor(sample['l_mask'])
        sample['text_a'] = _as_tensor(sample['text_a'])
        sample['l_mask_a'] = _as_tensor(sample['l_mask_a'])
        sample['text_b'] = _as_tensor(sample['text_b'])
        sample['l_mask_b'] = _as_tensor(sample['l_mask_b'])
        sample['n_features'] = _as_tensor(n_features)
        sample['neg_features'] = _as_tensor(negative_features)
        sample['class_id'] = sample.get('class_id', -1)
        return sample


class ImageToImage2D(Dataset):
    def __init__(
        self,
        dataset_path: str,
        task_name: str,
        row_text,
        n_features,
        tokenizer,
        dinotxt_tokenizer,
        joint_transform: Callable = None,
        one_hot_mask: int = False,
        image_size: int = 224,
        class_names=None,
        sample_prototype_count: int = 10,
        pair_strategy: str = 'random_distinct',
    ) -> None:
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
        self.tokenizer = tokenizer
        self.dinotxt_tokenizer = dinotxt_tokenizer
        self.class_names = class_names or DEFAULT_CLASS_NAMES
        self.class_to_id = {name: i for i, name in enumerate(self.class_names)}
        self.sample_prototype_count = int(sample_prototype_count)
        self.pair_strategy = pair_strategy

        self.joint_transform = joint_transform or ValGenerator([image_size, image_size])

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

    def _fit_feature_count(self, features):
        features = np.asarray(features, dtype=np.float32)
        if features.ndim == 1:
            features = features.reshape(1, -1)
        return features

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
            f"mask={mask_filename}, image={image_filename}, text={text_value}. "
            "Add class metadata to Train_features.pkl or update Config.prototype_class_names / CLASS_ALIASES."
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

    def _build_granularity_options(self, text_value):
        def to_text(value):
            if value is None:
                return ''
            text = str(value).strip()
            if text.lower() == 'nan':
                return ''
            return text

        if self.task_name == 'Covid19' and isinstance(text_value, (list, tuple)) and len(text_value) >= 5:
            names = ['disease', 'laterality', 'extent', 'location', 'detailed']
            options = []
            for name, value in zip(names, text_value[:5]):
                value = to_text(value)
                if value:
                    options.append((name, value))
            if options:
                return options

        if isinstance(text_value, (list, tuple)) and len(text_value) >= 3:
            semantic = to_text(text_value[0])
            anatomical = to_text(text_value[1])
            compositional = to_text(text_value[2])
            return [
                ('semantic', semantic),
                ('anatomical', anatomical),
                ('compositional', compositional),
                ('semantic_anatomical', semantic + ', ' + anatomical),
                ('semantic_compositional', semantic + ', ' + compositional),
            ]

        text = to_text(text_value)
        return [('default', text)]

    def _select_text_pair(self, options):
        if len(options) == 1:
            return options[0], options[0]

        if self.pair_strategy == 'random_distinct':
            return tuple(random.sample(options, 2))

        if self.pair_strategy == 'coarse_fine' and len(options) >= 5:
            first = random.choice(options[:3])
            second = random.choice(options[3:5])
            return first, second

        if self.pair_strategy == 'fixed':
            return options[0], options[-1]

        return tuple(random.sample(options, 2))

    def _tokenize(self, text):
        text_token = self.tokenizer(text, padding='max_length', max_length=77, return_tensors='pt')
        tokenized_texts_tensor = self.dinotxt_tokenizer.tokenize(text)
        return tokenized_texts_tensor, text_token['attention_mask']

    def __getitem__(self, idx):
        mask_filename = self.mask_list[idx]
        image_filename = mask_filename.replace('mask_', '')
        image = cv2.imread(os.path.join(self.input_path, image_filename))
        image = cv2.resize(image, (self.image_size, self.image_size))

        mask = cv2.imread(os.path.join(self.output_path, mask_filename), 0)
        mask = cv2.resize(mask, (self.image_size, self.image_size))
        mask[mask <= 0] = 0
        mask[mask > 0] = 1

        image, mask = correct_dims(image, mask)
        text_value = self.rowtext[mask_filename]
        feature_entry = self._get_feature_entry(image_filename, mask_filename)
        class_id = 0 if self.task_name == 'Covid19' else -1
        if self.task_name in ['AbdomenMRI', 'Covid19'] or feature_entry is not None:
            try:
                class_id = self.infer_class_id(mask_filename, image_filename, text_value, feature_entry)
            except ValueError:
                if self.task_name == 'AbdomenMRI':
                    raise
        options = self._build_granularity_options(text_value)
        (gran_a, text_a), (gran_b, text_b) = self._select_text_pair(options)

        text_a_tensor, l_mask_a = self._tokenize(text_a)
        text_b_tensor, l_mask_b = self._tokenize(text_b)

        positive_features = self._get_positive_features(feature_entry)
        if positive_features is not None:
            nearest_features = self._fit_feature_count(positive_features)
            negative_features = self._get_negative_features(feature_entry)
        else:
            nearest_features = []
            negative_features = []

        if self.one_hot_mask:
            assert self.one_hot_mask > 0, 'one_hot_mask must be nonnegative'
            mask = torch.zeros((self.one_hot_mask, mask.shape[1], mask.shape[2])).scatter_(0, mask.long(), 1)

        sample = {
            'image': image,
            'label': mask,
            # Backward-compatible default branch.
            'text': text_a_tensor,
            'l_mask': l_mask_a,
            # Multi-granularity consistency branches.
            'text_a': text_a_tensor,
            'l_mask_a': l_mask_a,
            'text_b': text_b_tensor,
            'l_mask_b': l_mask_b,
            'n_features': nearest_features,
            'neg_features': negative_features,
            'class_id': class_id,
            'granularity_a': gran_a,
            'granularity_b': gran_b,
        }

        if self.joint_transform:
            sample = self.joint_transform(sample)

        return sample, image_filename
